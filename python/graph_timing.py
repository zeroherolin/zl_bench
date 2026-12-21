"""pytest plugin: time benchmarks with the backend's graph capture when it has one.

Replaces `triton.testing.do_bench` at session configure, after Triton is
loaded but before any benchmark calls it. The device backend comes from
`backends`:

- backends whose torch device API exposes graph capture (`torch.cuda.CUDAGraph`
  on NVIDIA, MetaX, PPU and Hygon) are timed in a captured graph: synchronize,
  warm fn up for the caller's warmup budget (_warmup_before_capture), reject
  calls that synchronize with the host (_find_host_sync), then replay a graph
  of n back-to-back calls 10 times and take the median (_graph_bench). At most
  GRAPH_MAX_CALLS calls go into one graph; larger counts replay the graph
  several times per sample; an out-of-memory capture is retried with one call
  per graph.
- backends without graph capture, and vendors whose capture is unusable on the
  installed stack (MTT's `torch.musa.MUSAGraph`), keep the backend-aware
  `triton.testing.do_bench`, wrapped only so its launches are marked as the
  measured region (timing_scope).

A call that cannot be captured falls back to plain do_bench and prints a
BENCHMARK_DIRECT_NO_GRAPH marker into the log; a call that fails by itself,
during warmup and before any capture, raises as it would under do_bench.
Captures run under a scratch RNG state when the device API supports it
(_capture_with_scratch_rng); an aborted capture is released
(_release_memory) and followed by one untimed call (_absorb_aborted_capture)
before the fallback.
"""

from __future__ import annotations

import contextlib
import gc
import math
import os
import statistics
import sys

import timing_scope

_ORIGINAL_DO_BENCH = None  # triton.testing.do_bench, saved in pytest_configure
_BACKEND = None            # backends.Backend, set in pytest_configure
_MAX_CALLS_ENV = "GRAPH_MAX_CALLS"
DEFAULT_MAX_CALLS = 1000
MIN_SAFE_CALLS = 250  # smaller graphs read 1 us kernels too fast (graph_plan)
N_SAMPLES = 10  # graph replays per measurement, as in do_bench_cudagraph
# Operators whose captured graph replay crashes the process (or is otherwise
# unusable) under the installed runtime; time them with plain do_bench.
_NO_GRAPH_OPS = {
    "cudnn_ctc_loss": "cuDNN CTC graph replay segfaults on CUDA 13/torch 2.11",
}
# Platform-specific additions: on MetaX the CUDAGraph destructor aborts the whole
# process when capture fails ("The graph should be registered to the state"),
# and some kernels return stream-capture-unsupported or invalid-launch errors.
_NO_GRAPH_OPS_BY_VENDOR = {
    # On PPU, ACDNN RNN/GRU capture invalidates or aborts the stream
    # (HGGC_ERROR_STREAM_CAPTURE_INVALIDATED), so time them with plain do_bench.
    "thead": {
        "cudnn_rnn_backward": "ACDNN RNN capture unsupported on PPU",
        "cudnn_rnn_benchmark": "ACDNN RNN capture unsupported on PPU",
        "cudnn_rnn_flatten_weight": "ACDNN RNN capture unsupported on PPU",
        "cudnn_rnn_flatten_weight_out": "ACDNN RNN capture unsupported on PPU",
        "gru": "ACDNN GRU capture invalidates the stream on PPU",
        "gru_data": "ACDNN GRU capture invalidates the stream on PPU",
        "lstm": "ACDNN LSTM capture invalidates the stream on PPU",
        "quantized_gru": "ACDNN GRU capture invalidates the stream on PPU",
        "nested_from_padded_and_nested_example": (
            "CUDAGraph replay of the nested-tensor op hangs on PPU"
        ),
    },
    "metax": {
        "chunk_cat": "capture failure aborts in CUDAGraph destructor on MetaX",
        "cudnn_grid_sampler": "capture fails (Memobj map already has an entry)",
        "cudnn_grid_sampler_backward": "capture fails (Memobj map already has an entry)",
        "cudnn_grid_sampler_backward_out": "capture fails (Memobj map already has an entry)",
        "cudnn_grid_sampler_out": "capture fails (Memobj map already has an entry)",
        "cudnn_rnn_flatten_weight": "capture unsupported/aborts on MetaX",
        "cudnn_rnn_flatten_weight_out": "capture unsupported/aborts on MetaX",
        "gru": "stream capture unsupported on MetaX",
        "lstm": "stream capture unsupported on MetaX",
        "nested_tensor_from_tensor_list": "capture failure aborts in CUDAGraph destructor on MetaX",
        "quantized_max_pool2d": "capture fails (Memobj map already has an entry)",
        "quantized_max_pool2d_out": "capture fails (Memobj map already has an entry)",
    },
}


# Vendors whose torch device API exposes a graph class but whose capture cannot
# be used for timing on the installed stack.
_NO_GRAPH_VENDORS = {
    "mthreads": (
        "MUSA capture fails on autograd and host-syncing ops and leaves the "
        "allocator/stream capture state stuck, so the fallback cannot run"
    ),
}


def _no_graph_reason(op: str):
    reason = _NO_GRAPH_OPS_BY_VENDOR.get(_backend().vendor, {}).get(op)
    return reason if reason is not None else _NO_GRAPH_OPS.get(op)


def _backend():
    global _BACKEND
    if _BACKEND is None:
        import backends
        _BACKEND = backends.current()
    return _BACKEND


def _api():
    api = _backend().device_module()
    if api is None:
        raise RuntimeError(f"no torch device API for backend {_backend()}")
    return api


def max_calls_per_graph() -> int:
    """Cap on the calls unrolled into one graph; 0 = no cap."""
    value = os.environ.get(_MAX_CALLS_ENV, "").strip()
    if not value:
        return DEFAULT_MAX_CALLS
    try:
        cap = int(value)
    except ValueError:
        cap = -1
    if cap < 0:
        raise ValueError(f"{_MAX_CALLS_ENV}={value!r}: expected a call count, or 0 for no cap")
    return cap


def graph_plan(estimate_ms: float, rep_ms: float, cap: int):
    """(calls per graph, replays per sample) for a call taking estimate_ms.

    The uncapped plan is do_bench_cudagraph's: rep_ms worth of calls in one
    graph, one replay per sample. Capture time grows linearly with the calls
    in the graph (about 12 ms per call for conv1d with padding), so with a cap
    the graph holds fewer calls and each sample replays it back to back until
    it covers the same number of calls. From 250 calls per graph up the
    replays add nothing measurable, even for 1 us kernels; smaller graphs read
    such kernels too fast. The plan is the same on both sides of an A/B."""
    n_total = 1000 if estimate_ms <= 0 else max(1, int(rep_ms / estimate_ms))
    n_calls = min(n_total, cap) if cap > 0 else n_total
    return n_calls, math.ceil(n_total / n_calls)


def summarize(times, quantiles, return_mode):
    """The same summaries as triton.testing.do_bench."""
    if quantiles is not None:
        ordered = sorted(times)
        out = []
        for q in quantiles:
            pos = q * (len(ordered) - 1)
            lo, hi = math.floor(pos), math.ceil(pos)
            out.append(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))
        return out[0] if len(out) == 1 else out
    if return_mode == "all":
        return list(times)
    return {"min": min, "max": max, "mean": statistics.fmean,
            "median": statistics.median}[return_mode](times)


def _run_once(fn, grad_to_none):
    """One call of fn, with the gradients the caller wants reset cleared first."""
    if grad_to_none is not None:
        for x in grad_to_none:
            x.grad = None
    fn()


def _is_fatal_device_error(exc: Exception) -> bool:
    """True for device context errors (illegal address, OOM, device-side assert):
    the context is poisoned, so re-raise rather than fall back and record a bogus
    latency as success.

    Markers must match the error text itself, not torch's generic footer: torch
    appends "Compile with `TORCH_USE_CUDA_DSA` to enable device-side
    assertions." to EVERY AcceleratorError, so a loose "device-side assert"
    marker would make every capture failure fatal and disable the do_bench
    fallback."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "illegal memory access",
        "cudaerrorillegaladdress",
        "out of memory",
        "device-side assert triggered",
        "an illegal instruction",
        "misaligned address",
        "uncorrectable ecc",
    )
    return any(m in msg for m in markers)


def _warmup_before_capture(fn, warmup_ms, grad_to_none):
    """Warm fn up before graph capture.

    do_bench_cudagraph only warms up 5 iterations internally — too few for the
    MoE kernels, where the first calls trigger Triton autotune config
    compilation, libtuner selection and lazy JIT/init. If that work leaks into
    the captured graph or the first timed iteration the latency is unstable
    run-to-run (most visibly on the small-M multi-kernel path). Absorb the
    one-off compile with a throwaway run, then loop for the caller's warmup time
    budget so the graph is captured at steady state.

    The loop is clamped to 5..200 iterations: the cap keeps sub-ms kernels from
    spinning through a large budget (FlagGems' Config.warm_up defaults to
    1000 ms) — 200 iterations settles them fine in practice — and the floor
    covers kernels whose single run exceeds the budget. If first-run jitter
    reappears on a new op, raising the cap is the first knob to try.
    """
    import time

    api = _api()
    # First call absorbs autotune/JIT compilation (can take seconds); discard it.
    _run_once(fn, grad_to_none)
    api.synchronize()
    # Size the warmup loop from one timed steady-state run. dt_ms includes
    # launch overhead, so n errs low for tiny kernels; warmup needn't be exact.
    t0 = time.perf_counter()
    _run_once(fn, grad_to_none)
    api.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    budget = warmup_ms if (warmup_ms and warmup_ms > 0) else 25.0
    n = int(budget / dt_ms) if dt_ms > 0 else 25
    n = max(5, min(n, 200))
    for _ in range(n):
        _run_once(fn, grad_to_none)
    api.synchronize()


def _capture_with_scratch_rng(call):
    """Run a graph capture under a throwaway RNG state where the device API
    supports it.

    torch.cuda.graph's capture_begin unconditionally registers the default CUDA
    RNG generator and sets its capturing flag; when a capture aborts midway the
    epilogue may never run, the flag sticks, and every later CUDA RNG call in
    the process (the next shape's torch.randn included) raises "Offset
    increment outside graph capture". Repairing after the fact is unreliable —
    when the poisoning surfaces depends on which stage the capture died in —
    so prevent it instead: swap in a scratch state via graphsafe_set_state
    before capturing and restore the original state object afterwards, success
    or failure. The real generator never takes part in a capture, so poisoning
    can only land on the discarded scratch state, and seed determinism
    is left untouched. Device APIs without default_generators capture as is."""
    api = _api()
    gen = saved = None
    try:
        if hasattr(api, "default_generators") and hasattr(api, "current_device"):
            import torch
            dev = api.current_device()
            gen = api.default_generators[dev]
            saved = gen.graphsafe_get_state()
            scratch = torch.Generator(device=_backend().device_type)
            scratch.manual_seed(gen.initial_seed())
            gen.graphsafe_set_state(scratch)
    except Exception:
        gen = saved = None
    try:
        return call()
    finally:
        if gen is not None:
            gen.graphsafe_set_state(saved)


def _release_memory():
    """Free what an aborted or failed capture left behind. The graph and its
    private memory pool stay alive in reference cycles until the collector
    runs; for inputs of tens of GiB a few of them leave too little memory for
    the next measurement. Call outside any except block: a live exception's
    traceback still references the graph."""
    gc.collect()
    backend = _backend()
    backend.synchronize()
    backend.empty_cache()


def _find_host_sync(run):
    """Error text if one call of run synchronizes with the host, else None.

    A host sync (tensor.item(), nonzero, a device-to-host copy) is illegal
    during capture, so such a call can only be timed with plain do_bench.
    Detecting it up front with torch's sync debug mode avoids an aborted
    capture and the memory it would strand. Device APIs without sync debug
    mode skip this check and fall back on capture failure."""
    api = _api()
    get_mode = getattr(api, "get_sync_debug_mode", None)
    set_mode = getattr(api, "set_sync_debug_mode", None)
    if get_mode is None or set_mode is None:
        return None
    mode = get_mode()
    set_mode("error")
    try:
        run()
    except RuntimeError as exc:
        if "synchroniz" not in str(exc).lower():
            raise
        return " ".join(str(exc).split())
    finally:
        set_mode(mode)
    api.synchronize()
    return None


class _HostSync(RuntimeError):
    pass


def _is_oom(exc: Exception) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(exc).lower()


def _graph_bench(fn, rep, grad_to_none, quantiles, return_mode):
    """Graph timing, following triton.testing.do_bench_cudagraph, with at
    most max_calls_per_graph() calls per graph (graph_plan)."""
    api = _api()
    graph_cls = _backend().graph_class()
    if graph_cls is None:
        raise RuntimeError(f"backend {_backend()} has no graph capture API")

    def capture(n_calls):
        g = graph_cls()
        with api.graph(g):
            for _ in range(n_calls):
                _run_once(fn, grad_to_none)
        api.synchronize()
        return g

    stream = None
    if all(hasattr(api, name) for name in ("Stream", "current_stream", "stream")):
        caller = api.current_stream()
        stream = api.Stream()
        if hasattr(stream, "wait_stream"):
            stream.wait_stream(caller)
    ctx = api.stream(stream) if stream is not None else contextlib.nullcontext()
    with ctx:
        fn()
        if grad_to_none is not None:
            for x in grad_to_none:
                x.detach_()
                x.requires_grad_(True)
                x.grad = None
        start, end = api.Event(enable_timing=True), api.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        api.synchronize()
        n_calls, replays = graph_plan(start.elapsed_time(end) / 5, rep, max_calls_per_graph())
        graph = None
        try:
            graph = capture(n_calls)
        except Exception as exc:
            if not _is_oom(exc):
                raise
        if graph is None:
            _release_memory()
            op = os.environ.get("FLAGGEMS_PERF_CURRENT_OP", "<unknown>")
            print(f"GRAPH_OOM_RETRY op={op} calls_per_graph=1", flush=True)
            n_total = n_calls * replays
            n_calls, replays = 1, n_total
            graph = capture(1)  # a second OOM is real: the caller treats it as fatal
        times = []
        for _ in range(N_SAMPLES):
            start, end = api.Event(enable_timing=True), api.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            api.synchronize()
            times.append(start.elapsed_time(end) / (n_calls * replays))
    return summarize(times, quantiles, return_mode)


def _absorb_aborted_capture(fn):
    """Run fn once, discarding a non-fatal error, after a capture aborted.

    Some libraries keep per-handle state that the aborted capture leaves
    broken, and report it on their next call only: after a failed capture of
    linalg_matrix_rank(hermitian=True), the next cusolverDnXsyevd returns
    CUSOLVER_STATUS_EXECUTION_FAILED once and then works again, on any stream.
    Clearing the CUDA runtime's last error does not help, it is cusolver's own
    state. Without this throwaway call the plain do_bench fallback would fail
    the op although nothing is wrong with it.
    """
    try:
        fn()
        _api().synchronize()
    except Exception as exc:
        if _is_fatal_device_error(exc):
            raise


def _plain_do_bench(fn, warmup=25, rep=100, grad_to_none=None,
                    quantiles=None, return_mode="mean", **kwargs):
    """Backend-aware triton.testing.do_bench, with timing_scope marking."""
    fn = timing_scope.timed(fn)
    return _ORIGINAL_DO_BENCH(fn, warmup=warmup, rep=rep, grad_to_none=grad_to_none,
                              quantiles=quantiles, return_mode=return_mode, **kwargs)


def _patched_do_bench(fn, warmup=25, rep=100, grad_to_none=None,
                      quantiles=None, return_mode="mean", **kwargs):
    """Drop-in replacement for triton.testing.do_bench using graph timing."""
    op = os.environ.get("FLAGGEMS_PERF_CURRENT_OP", "<unknown>")
    fn = timing_scope.timed(fn)  # its launches are the measurement's (ir_dump)
    if kwargs:
        # An extra argument (e.g. FlagTree's device_type): let the backend's
        # do_bench interpret it instead of guessing what it selects.
        return _ORIGINAL_DO_BENCH(fn, warmup=warmup, rep=rep, grad_to_none=grad_to_none,
                                  quantiles=quantiles, return_mode=return_mode, **kwargs)
    api = _api()
    # The graph runs on a fresh side stream; input tensors produced just
    # before (quantize/topk in the input iter) may still be in flight, and
    # racing on them intermittently kills the context (illegal instruction
    # from a device trap on garbage indices). Sync before switching streams.
    api.synchronize()
    # Settle autotune/JIT before capture (rationale: _warmup_before_capture). Outside
    # the fallback: fn runs here as it would under plain do_bench, so an error is fn's
    # own and plain do_bench would only raise it again. The autotuner times every
    # config of a sweep through do_bench and drops the ones that raise (too much
    # shared memory for the GPU, a failed compile); falling back would run each of
    # them once more for the same error, and mark it as a measurement that could not
    # be captured.
    reason = _no_graph_reason(op)
    if reason is not None:
        from term_style import YELLOW, paint
        print(
            paint(f"BENCHMARK_DIRECT_NO_GRAPH op={op} phase=unsupported "
                  f"reason={reason}", YELLOW),
            flush=True,
        )
        return _ORIGINAL_DO_BENCH(fn, warmup=warmup, rep=rep, grad_to_none=grad_to_none,
                                  quantiles=quantiles, return_mode=return_mode)
    _warmup_before_capture(fn, warmup, grad_to_none)
    phase = "host_sync"  # which step rejected the graph, for the fallback marker
    failure = None
    try:
        sync = _find_host_sync(lambda: _run_once(fn, grad_to_none))
        if sync:
            raise _HostSync(sync)
        phase = "capture"
        return _capture_with_scratch_rng(
            lambda: _graph_bench(fn, rep, grad_to_none, quantiles, return_mode))
    except Exception as exc:
        # Re-raise genuine device failures; anything else falls back to plain
        # do_bench, with the failing phase in the marker.
        if _is_fatal_device_error(exc):
            raise
        failure = (type(exc).__name__, " ".join(str(exc).split())[:160])
    # Out of the except block, so the failed graph is unreferenced and can be freed.
    from term_style import YELLOW, paint
    print(
        paint(f"BENCHMARK_DIRECT_NO_GRAPH op={op} phase={phase} "
              f"reason={failure[0]} detail={failure[1]!r}", YELLOW),
        flush=True,
    )
    if phase == "capture":
        _release_memory()
        _absorb_aborted_capture(fn)
    return _ORIGINAL_DO_BENCH(fn, warmup=warmup, rep=rep, grad_to_none=grad_to_none,
                              quantiles=quantiles, return_mode=return_mode)


def _wrap_cudagraph_timing(testing):
    """Mark launches inside upstream's own do_bench_cudagraph as measured.

    Only benchmarks explicitly run with --mode cudagraph call it (zl_bench's
    default mode is kernel); marking keeps their launches attributed to the
    result row and its IR files.
    """
    original = getattr(testing, "do_bench_cudagraph", None)
    if original is None or getattr(original, "_zl_timing_wrapped", False):
        return

    def wrapped(fn, *args, **kwargs):
        return original(timing_scope.timed(fn), *args, **kwargs)

    wrapped._zl_timing_wrapped = True
    testing.do_bench_cudagraph = wrapped


def pytest_configure(config):
    global _ORIGINAL_DO_BENCH, _BACKEND
    import pytest
    import triton.testing

    import backends
    from term_style import tag
    try:
        cap = max_calls_per_graph()
    except ValueError as exc:
        # a usage error: pytest prints the one line, not an internal-error traceback
        raise pytest.UsageError(str(exc)) from None
    _BACKEND = backends.current()
    _ORIGINAL_DO_BENCH = triton.testing.do_bench
    _wrap_cudagraph_timing(triton.testing)
    disabled = _NO_GRAPH_VENDORS.get(_BACKEND.vendor)
    if _BACKEND.graphs_supported() and disabled is None:
        triton.testing.do_bench = _patched_do_bench
        print(f"{tag('[graph-timing-plugin]')} triton.testing.do_bench → graph timing "
              f"on {_BACKEND} "
              f"({f'at most {cap} calls per graph' if cap > 0 else 'no cap on calls per graph'})",
              file=sys.stderr, flush=True)
        if 0 < cap < MIN_SAFE_CALLS:
            print(f"{tag('[graph-timing-plugin]')} warning: {_MAX_CALLS_ENV}={cap} is below "
                  f"{MIN_SAFE_CALLS}; graphs that small read sub-microsecond kernels too fast",
                  file=sys.stderr, flush=True)
        return
    triton.testing.do_bench = _plain_do_bench
    if disabled is not None:
        print(f"{tag('[graph-timing-plugin]')} {_BACKEND} graph capture disabled: "
              f"{disabled}; triton.testing.do_bench kept (measurements still tracked)",
              file=sys.stderr, flush=True)
    else:
        print(f"{tag('[graph-timing-plugin]')} {_BACKEND} has no graph capture API; "
              "triton.testing.do_bench kept (measurements still tracked)", file=sys.stderr, flush=True)
