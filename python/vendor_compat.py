"""pytest plugin: runtime and operator compatibility fixes for target platforms.

PPU (thead) stack gaps that zl_bench bridges instead of dropping benchmarks:

- torch's ``nn.RNN``/``LSTM``/``GRU`` flatten parameters through
  ``torch._cudnn_rnn_flatten_weight``, which PPU's ACDNN rejects
  (``ACDNN_STATUS_NOT_SUPPORTED`` / "unsupported rnn mode").  Disable
  ``torch._use_cudnn_rnn_flatten_weight`` so modules keep their ordinary
  parameter list, and let FlagGems' out-variant benchmark retry its layout
  probe under ``flag_gems.use_gems()`` like its existing enflame fallback.
- Several PPU vendor overrides (``mv``, ``renorm``, ``bmm``, ``repeat``,
  ``index_copy``, ``nanmedian``, ``nanmedian_dim`` and
  ``_unsafe_masked_index_put_accumulate``) call Triton kernels directly and
  return tensors without an autograd node, while the generic FlagGems
  implementation keeps a ``torch.autograd.Function``.  Route grad-enabled
  calls to the generic op and keep the PPU specialization for forward-only
  calls.
- PPU's ``linalg_cholesky`` specialization delegates large N to
  ``torch.linalg.cholesky_ex``, which inside ``flag_gems.use_gems()`` would
  re-enter the generic ``linalg_cholesky_ex`` kernel (N > 64 unsupported).
  Exclude ``linalg_cholesky_ex`` from the candidate's ``use_gems()`` scope so
  the native cuSOLVER path is used as intended.
"""

from __future__ import annotations

import importlib
import sys

# PPU vendor overrides whose generic FlagGems module keeps the autograd wrapper.
_PPU_AUTOGRAD_FALLBACKS = (
    ("mv", "flag_gems.ops.mv", "mv"),
    ("renorm", "flag_gems.ops.renorm", "renorm"),
    ("bmm", "flag_gems.ops.bmm", "bmm"),
    ("repeat", "flag_gems.ops.repeat", "repeat"),
    ("index_copy", "flag_gems.ops.index_copy_", "index_copy"),
    ("nanmedian", "flag_gems.ops.nanmedian", "nanmedian"),
    ("nanmedian_dim", "flag_gems.ops.nanmedian", "nanmedian_dim"),
    (
        "_unsafe_masked_index_put_accumulate",
        "flag_gems.ops._unsafe_masked_index_put_accumulate",
        "_unsafe_masked_index_put_accumulate",
    ),
)

_patched_ops = set()
_patched_base = False
_reported = set()


def _log(message: str) -> None:
    from term_style import tag

    print(f"{tag('[vendor-compat-plugin]')} {message}", file=sys.stderr, flush=True)


def _is_acdnn_rnn_error(exc: BaseException) -> bool:
    text = str(exc)
    return "ACDNN_STATUS_NOT_SUPPORTED" in text or "unsupported rnn mode" in text


def apply_torch_compat(torch, vendor: str) -> bool:
    """Apply PPU torch runtime workarounds; True when something changed."""
    if vendor != "thead":
        return False
    fn = getattr(torch, "_use_cudnn_rnn_flatten_weight", None)
    if fn is None or getattr(fn, "_zl_disabled", False):
        return False
    def disabled():
        return False
    disabled._zl_disabled = True
    torch._use_cudnn_rnn_flatten_weight = disabled
    return True


def _has_requires_grad(args, kwargs, torch) -> bool:
    def check(value):
        if isinstance(value, torch.Tensor):
            return bool(value.requires_grad)
        if isinstance(value, (list, tuple)):
            return any(check(item) for item in value)
        return False

    return any(check(value) for value in (*args, *kwargs.values()))


def _replace_config_entry(flag_gems, name: str, func) -> None:
    config = getattr(flag_gems, "_FULL_CONFIG", None)
    if not isinstance(config, (list, tuple)):
        return
    changed = False
    updated = []
    for entry in config:
        if isinstance(entry, (list, tuple)) and entry and (
            entry[0] == name
            or (isinstance(entry[0], str) and entry[0].replace(".", "_") == name)
        ):
            entry = (entry[0], func, *entry[2:])
            changed = True
        updated.append(entry)
    if changed:
        flag_gems._FULL_CONFIG = tuple(updated)


def _wrap_with_generic(flag_gems, name: str, generic_fn) -> bool:
    vendor_fn = getattr(flag_gems, name, None)
    if vendor_fn is None or vendor_fn is generic_fn:
        return False
    def wrapper(*args, **kwargs):
        import torch

        if torch.is_grad_enabled() and _has_requires_grad(args, kwargs, torch):
            return generic_fn(*args, **kwargs)
        return vendor_fn(*args, **kwargs)

    wrapper.__name__ = name
    wrapper.__doc__ = getattr(vendor_fn, "__doc__", None)
    wrapper._zl_vendor_fn = vendor_fn
    setattr(flag_gems, name, wrapper)
    _replace_config_entry(flag_gems, name, wrapper)
    return True


def apply_autograd_compat(flag_gems) -> list:
    """Wrap PPU vendor ops that lose autograd with the generic FlagGems entry."""
    applied = []
    for name, module_name, attr in _PPU_AUTOGRAD_FALLBACKS:
        if name in _patched_ops:
            continue
        module = importlib.import_module(module_name)
        generic_fn = getattr(module, attr)
        if _wrap_with_generic(flag_gems, name, generic_fn):
            applied.append(name)
        _patched_ops.add(name)
    return applied


def patch_rnn_out_probe(module) -> bool:
    """Let the RNN flatten out benchmark probe fall back to FlagGems on PPU."""
    cls = getattr(module, "CudnnRnnFlattenWeightOutBenchmark", None)
    parent = getattr(module, "CudnnRnnFlattenWeightBenchmark", None)
    if cls is None or parent is None or getattr(cls, "_zl_ppu_probe_patched", False):
        return False

    def get_input_iter(self, cur_dtype):
        import torch
        import flag_gems

        for args in parent.get_input_iter(self, cur_dtype):
            weights = args[0]
            try:
                size = torch.ops.aten._cudnn_rnn_flatten_weight(
                    [w.clone() for w in weights], *args[1:]
                ).numel()
            except (NotImplementedError, RuntimeError) as exc:
                if not _is_acdnn_rnn_error(exc):
                    raise
                with flag_gems.use_gems():
                    size = torch.ops.aten._cudnn_rnn_flatten_weight(
                        [w.clone() for w in weights], *args[1:]
                    ).numel()
            out = torch.empty(size, dtype=weights[0].dtype, device=self.device)
            yield args + ({"out": out},)

    cls.get_input_iter = get_input_iter
    cls._zl_ppu_probe_patched = True
    return True


def patch_linalg_cholesky_exclusion() -> bool:
    """Keep PPU linalg_cholesky's native cholesky_ex delegation out of use_gems."""
    try:
        from benchmark import base
    except Exception:
        return False
    cls = base.Benchmark
    original = getattr(cls, "_cache_flush_exclusions", None)
    if original is None or getattr(original, "_zl_ppu_patched", False):
        return False

    def exclusions(self):
        values = list(original(self))
        if "linalg_cholesky_ex" not in values:
            values.append("linalg_cholesky_ex")
        return values

    exclusions._zl_ppu_patched = True
    cls._cache_flush_exclusions = exclusions
    return True


def pytest_configure(config):
    import backends

    backend = backends.current()
    if backend.vendor != "thead":
        return
    try:
        import torch
    except Exception as exc:
        _log(f"warning: torch unavailable for PPU compatibility: {exc}")
        return
    if apply_torch_compat(torch, backend.vendor):
        _log("PPU: disabled torch cuDNN RNN flatten (ACDNN rejects it)")


def pytest_runtest_setup(item):
    import backends

    if backends.current().vendor != "thead":
        return
    global _patched_base
    if not _patched_base:
        _patched_base = True
        if patch_linalg_cholesky_exclusion():
            _log("PPU: excluded linalg_cholesky_ex from use_gems()")
    try:
        import flag_gems
    except Exception:
        flag_gems = None
    if flag_gems is not None and "autograd" not in _reported:
        applied = apply_autograd_compat(flag_gems)
        _reported.add("autograd")
        if applied:
            _log("PPU: generic autograd fallback for " + ", ".join(applied))
    module = getattr(item, "module", None)
    if module is not None and patch_rnn_out_probe(module):
        _log("PPU: enabled FlagGems fallback for the RNN flatten out probe")
