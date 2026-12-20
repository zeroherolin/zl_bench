import types

import pytest

import backends
import graph_timing as gt


def test_graph_plan_uncapped_is_do_bench_cudagraph():
    assert gt.graph_plan(0.01, 100, 0) == (10000, 1)
    assert gt.graph_plan(0.0, 100, 0) == (1000, 1)
    assert gt.graph_plan(500.0, 100, 0) == (1, 1)


def test_graph_plan_cap_keeps_the_total_call_count():
    calls, replays = gt.graph_plan(0.01, 100, 1000)
    assert calls == 1000 and replays == 10
    calls, replays = gt.graph_plan(0.03, 100, 1000)  # 3333 calls -> 1000 x 4
    assert calls == 1000 and replays == 4
    assert gt.graph_plan(1.0, 100, 1000) == (100, 1)


def test_max_calls_per_graph(monkeypatch):
    monkeypatch.delenv("GRAPH_MAX_CALLS", raising=False)
    assert gt.max_calls_per_graph() == gt.DEFAULT_MAX_CALLS
    monkeypatch.setenv("GRAPH_MAX_CALLS", "0")
    assert gt.max_calls_per_graph() == 0
    for bad in ("many", "-5", "1e3"):
        monkeypatch.setenv("GRAPH_MAX_CALLS", bad)
        with pytest.raises(ValueError, match="GRAPH_MAX_CALLS"):
            gt.max_calls_per_graph()


def test_summarize_matches_do_bench_modes():
    times = [3.0, 1.0, 2.0, 4.0]
    assert gt.summarize(times, None, "median") == 2.5
    assert gt.summarize(times, None, "mean") == 2.5
    assert gt.summarize(times, None, "min") == 1.0
    assert gt.summarize(times, None, "all") == times
    assert gt.summarize(times, [0.5], "mean") == 2.5
    assert gt.summarize(times, [0.0, 1.0], "mean") == [1.0, 4.0]


def test_cudagraph_mode_launches_are_marked_as_measured():
    import timing_scope

    class Testing:
        def do_bench_cudagraph(self, fn, rep=100):
            fn()

    seen = []
    testing = Testing()
    gt._wrap_cudagraph_timing(testing)
    testing.do_bench_cudagraph(lambda: seen.append(timing_scope.in_measurement()))
    assert seen == [True]
    wrapped = testing.do_bench_cudagraph
    gt._wrap_cudagraph_timing(testing)
    assert testing.do_bench_cudagraph is wrapped  # not wrapped twice


@pytest.mark.parametrize("text, fatal", [
    ("CUDA error: an illegal memory access was encountered", True),
    ("operation not permitted when stream is capturing. Compile with `TORCH_USE_CUDA_DSA` to "
     "enable device-side assertions.", False),
])
def test_fatal_errors(text, fatal):
    assert gt._is_fatal_device_error(RuntimeError(text)) is fatal


def test_timing_scope():
    import timing_scope as ts
    seen = []
    wrapped = ts.timed(lambda: seen.append(ts.in_measurement()))
    assert not ts.in_measurement()
    wrapped()
    assert seen == [True] and not ts.in_measurement()


def test_parallel_warmup_gpu_count(monkeypatch, capsys):
    import parallel_warmup as warmup

    monkeypatch.delenv("FLAGGEMS_PERF_WARMUP_WORKER", raising=False)
    for off in ("", "0", "1"):  # unset, or the documented ways to turn it off: silent
        monkeypatch.setenv("PARALLEL_WARMUP_GPUS", off)
        assert warmup._requested_gpus() == 0 and capsys.readouterr().out == ""
    for bad in ("all", "-2", "2.5"):  # asked for and not given: said so
        monkeypatch.setenv("PARALLEL_WARMUP_GPUS", bad)
        assert warmup._requested_gpus() == 0
        assert "is not a device count" in capsys.readouterr().out


def test_parallel_warmup_splits_every_entry_of_the_shape_set():
    import parallel_warmup as warmup

    # The test is fused_marlin_moe_w4a16_mxfp4; the benchmark reads the entry named
    # after its op_name. Every entry is split, so the shards hold the one it reads.
    entries = {
        "fused_marlin_moe_w4a16": {"shape_desc": "M, E, K", "shapes": [[1], [2], [3], [4], [5]]},
        "Benchmark": {"shapes": [[9, 9]]}}
    shards = warmup._shard_entries(entries, 3)
    assert [s["fused_marlin_moe_w4a16"]["shapes"] for s in shards] == [[[1], [4]], [[2], [5]], [[3]]]
    assert all(s["fused_marlin_moe_w4a16"]["shape_desc"] == "M, E, K" for s in shards)
    # no shard is left without an entry: upstream would fall back to other shapes
    assert [s["Benchmark"]["shapes"] for s in shards] == [[[9, 9]]] * 3
    together = [shape for s in shards for shape in s["fused_marlin_moe_w4a16"]["shapes"]]
    assert sorted(together) == [[1], [2], [3], [4], [5]]


def test_parallel_warmup_reads_only_entries_with_shapes(tmp_path):
    import parallel_warmup as warmup

    path = tmp_path / "set.yaml"
    path.write_text("mm:\n  shapes:\n  - [1, 2]\n  - [3, 4]\nempty:\n  shape_desc: M\nodd: 3\n")
    assert warmup._read_shape_yaml(str(path)) == {"mm": {"shapes": [[1, 2], [3, 4]]}}


def test_a_call_that_fails_by_itself_is_not_a_capture_fallback(monkeypatch, capsys):
    # The autotuner times every config of a sweep through do_bench and drops those
    # that raise (too much shared memory, a failed compile). Such a call is no
    # measurement that could not be captured: no marker, and no second attempt
    # through plain do_bench, which would only raise the same error again.
    import types

    api = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("nvidia", "cuda", api=api))
    second_attempts = []
    monkeypatch.setattr(gt, "_ORIGINAL_DO_BENCH", lambda fn, **kw: second_attempts.append(fn))
    calls = []

    def rejected_config():
        calls.append(1)
        raise RuntimeError("out of resource: shared memory, Required: 262200, Hardware limit: 232448")

    with pytest.raises(RuntimeError, match="out of resource"):
        gt._patched_do_bench(rejected_config, warmup=25, rep=100)
    assert len(calls) == 1 and second_attempts == []
    assert "BENCHMARK_DIRECT_NO_GRAPH" not in capsys.readouterr().out


def test_a_call_that_cannot_be_captured_falls_back_with_a_marker(monkeypatch, capsys):
    import types

    api = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("nvidia", "cuda", api=api))
    monkeypatch.setenv("FLAGGEMS_PERF_CURRENT_OP", "nonzero")
    monkeypatch.setattr(gt, "_ORIGINAL_DO_BENCH", lambda fn, **kw: 0.25)
    monkeypatch.setattr(gt, "_find_host_sync", lambda run: "called a synchronizing operation")
    assert gt._patched_do_bench(lambda: None, warmup=0, rep=100) == 0.25
    out = capsys.readouterr().out
    assert "BENCHMARK_DIRECT_NO_GRAPH op=nonzero phase=host_sync reason=_HostSync" in out


def test_plain_do_bench_keeps_backend_kwargs_and_marks_the_measurement(monkeypatch):
    seen = []
    monkeypatch.setattr(gt, "_ORIGINAL_DO_BENCH",
                        lambda fn, **kw: (fn(), kw))

    def fn():
        seen.append(gt.timing_scope.in_measurement())

    _, kwargs = gt._plain_do_bench(fn, warmup=1, rep=2, device_type="npu")
    assert seen == [True] and kwargs["device_type"] == "npu"


def test_graph_bench_uses_the_generic_device_api(monkeypatch):
    import contextlib

    class Event:
        def __init__(self, enable_timing=False):
            self.enable_timing = enable_timing
            self.t = 0.0

        def record(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    class Stream:
        def wait_stream(self, other):
            pass

    class Graph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    @contextlib.contextmanager
    def graph(g):
        yield g

    @contextlib.contextmanager
    def stream(s):
        yield

    api = types.SimpleNamespace(
        CUDAGraph=Graph, Event=Event, Stream=Stream, graph=graph, stream=stream,
        current_stream=lambda: object(), synchronize=lambda: None)
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("nvidia", "cuda", api=api))
    # estimate = 1.0 / 5 ms, rep 100 ms -> 500 calls in one graph, 1 replay
    assert gt._graph_bench(lambda: None, 100, None, None, "median") == 1.0 / 500


def test_unusable_capture_ops_use_plain_do_bench(monkeypatch, capsys):
    import types

    api = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("nvidia", "cuda", api=api))
    monkeypatch.setenv("FLAGGEMS_PERF_CURRENT_OP", "cudnn_ctc_loss")
    monkeypatch.setattr(gt, "_ORIGINAL_DO_BENCH", lambda fn, **kw: 0.25)
    assert gt._patched_do_bench(lambda: None, warmup=0, rep=100) == 0.25
    out = capsys.readouterr().out
    assert "BENCHMARK_DIRECT_NO_GRAPH op=cudnn_ctc_loss phase=unsupported" in out


def test_metax_no_graph_ops_use_plain_do_bench(monkeypatch, capsys):
    import types

    api = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("metax", "cuda", api=api))
    monkeypatch.setenv("FLAGGEMS_PERF_CURRENT_OP", "chunk_cat")
    monkeypatch.setattr(gt, "_ORIGINAL_DO_BENCH", lambda fn, **kw: 0.25)
    assert gt._patched_do_bench(lambda: None, warmup=0, rep=100) == 0.25
    out = capsys.readouterr().out
    assert "BENCHMARK_DIRECT_NO_GRAPH op=chunk_cat phase=unsupported" in out
    # MetaX exceptions do not disable a working op on NVIDIA
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("nvidia", "cuda", api=api))
    assert gt._no_graph_reason("chunk_cat") is None
    assert gt._no_graph_reason("cudnn_ctc_loss")


def test_thead_no_graph_ops_use_plain_do_bench(monkeypatch, capsys):
    import types

    api = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("thead", "cuda", api=api))
    monkeypatch.setenv("FLAGGEMS_PERF_CURRENT_OP", "gru_data")
    monkeypatch.setattr(gt, "_ORIGINAL_DO_BENCH", lambda fn, **kw: 0.25)
    assert gt._patched_do_bench(lambda: None, warmup=0, rep=100) == 0.25
    out = capsys.readouterr().out
    assert "BENCHMARK_DIRECT_NO_GRAPH op=gru_data phase=unsupported" in out
    assert gt._no_graph_reason("nested_from_padded_and_nested_example")
    monkeypatch.setattr(gt, "_BACKEND", backends.Backend("nvidia", "cuda", api=api))
    assert gt._no_graph_reason("gru_data") is None
    assert gt._no_graph_reason("nested_from_padded_and_nested_example") is None
