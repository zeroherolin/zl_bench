import sys
import types

import vendor_compat as vc


def test_apply_torch_compat_only_affects_ppu(monkeypatch):
    fake = types.SimpleNamespace(_use_cudnn_rnn_flatten_weight=lambda: True)
    assert vc.apply_torch_compat(fake, "nvidia") is False
    assert fake._use_cudnn_rnn_flatten_weight() is True
    assert vc.apply_torch_compat(fake, "thead") is True
    assert fake._use_cudnn_rnn_flatten_weight() is False
    # idempotent
    assert vc.apply_torch_compat(fake, "thead") is False


def test_is_acdnn_rnn_error():
    assert vc._is_acdnn_rnn_error(RuntimeError(
        "cuDNN error: ACDNN_STATUS_NOT_SUPPORTED. This error may appear if ..."))
    assert vc._is_acdnn_rnn_error(RuntimeError("unsupported rnn mode: 0"))
    assert not vc._is_acdnn_rnn_error(RuntimeError("some other error"))


def test_patch_rnn_out_probe_is_idempotent(monkeypatch):
    class Parent:
        def get_input_iter(self, dtype):
            yield ()

    class Out(Parent):
        pass

    module = types.SimpleNamespace(
        CudnnRnnFlattenWeightBenchmark=Parent,
        CudnnRnnFlattenWeightOutBenchmark=Out,
    )
    assert vc.patch_rnn_out_probe(module) is True
    patched = Out.get_input_iter
    assert vc.patch_rnn_out_probe(module) is False
    assert Out.get_input_iter is patched


def test_replace_config_entry_updates_matching_op():
    def old(*a, **k):
        return "old"

    def new(*a, **k):
        return "new"

    fake = types.SimpleNamespace(_FULL_CONFIG=(
        ("index_copy", old),
        ("other", old, None, (("key", "val"),)),
    ))
    vc._replace_config_entry(fake, "index_copy", new)
    assert fake._FULL_CONFIG[0] == ("index_copy", new)
    assert fake._FULL_CONFIG[1] == ("other", old, None, (("key", "val"),))

    fake2 = types.SimpleNamespace(_FULL_CONFIG=(
        ("index_copy", old, None, (("meta", "kept"),)),
    ))
    vc._replace_config_entry(fake2, "index_copy", new)
    assert fake2._FULL_CONFIG[0] == ("index_copy", new, None, (("meta", "kept"),))


def test_wrap_with_generic_delegates_without_torch_grad(monkeypatch):
    calls = []

    def vendor(*a, **k):
        calls.append(("vendor", a, k))
        return "vendor"

    def generic(*a, **k):
        calls.append(("generic", a, k))
        return "generic"

    fake_torch = types.SimpleNamespace(
        is_grad_enabled=lambda: False,
        Tensor=type("Tensor", (), {}),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake = types.SimpleNamespace(
        op=vendor,
        _FULL_CONFIG=(("op", vendor),),
    )
    assert vc._wrap_with_generic(fake, "op", generic) is True
    assert fake.op(1) == "vendor"
    fake_torch.is_grad_enabled = lambda: True

    class T:
        requires_grad = True

    fake_torch.Tensor = T
    assert fake.op(T()) == "generic"
    assert calls[-1][0] == "generic"
    assert fake._FULL_CONFIG[0][1] is fake.op


def test_patch_linalg_cholesky_exclusion_requires_method(monkeypatch):
    class Base:
        pass

    fake = types.SimpleNamespace(Benchmark=Base)
    monkeypatch.setitem(sys.modules, "benchmark", types.SimpleNamespace(base=fake))
    assert vc.patch_linalg_cholesky_exclusion() is False
    assert not hasattr(Base, "_cache_flush_exclusions")


def test_patch_linalg_cholesky_exclusion_adds_op(monkeypatch):
    class Base:
        def _cache_flush_exclusions(self):
            return ["other"]

    fake = types.SimpleNamespace(Benchmark=Base)
    monkeypatch.setitem(sys.modules, "benchmark", types.SimpleNamespace(base=fake))
    assert vc.patch_linalg_cholesky_exclusion() is True
    assert Base()._cache_flush_exclusions() == ["other", "linalg_cholesky_ex"]
    assert vc.patch_linalg_cholesky_exclusion() is False
    assert Base()._cache_flush_exclusions() == ["other", "linalg_cholesky_ex"]


def test_apply_mthreads_compat_routes_internal_sort_imports(monkeypatch):
    def generic(*a, **k):
        return "generic"

    def vendor(*a, **k):
        return "vendor"

    mod = types.SimpleNamespace(sort=generic)
    fake = types.SimpleNamespace(sort=vendor, sort_stable=vendor)

    def fake_import(name):
        if name == "flag_gems.ops._sparse_log_softmax":
            return mod
        raise ImportError(name)

    monkeypatch.setattr(vc.importlib, "import_module", fake_import)
    monkeypatch.setattr(vc, "_patch_mthreads_libdevice", lambda: [])
    for name in (
        "_patch_mthreads_sparse",
        "_patch_mthreads_histogram",
        "_patch_mthreads_quantize",
        "_patch_mthreads_coalesce",
        "_patch_mthreads_flash_attention",
        "_patch_mthreads_embedding_bag",
        "_patch_mthreads_missing_forward",
        "_patch_mthreads_missing_native",
        "_patch_mthreads_triton_gaps",
        "_patch_mthreads_triton_launch_options",
        "_patch_mthreads_bincount",
        "_patch_mthreads_nested",
        "_patch_mthreads_lcm",
        "_patch_mthreads_mhc",
        "_patch_mthreads_fp64",
        "_patch_mthreads_ctc_fp64",
        "_patch_mthreads_sparse_constructors",
        "_patch_mthreads_sparse_out",
        "_patch_mthreads_deep_gemm",
    ):
        monkeypatch.setattr(vc, name, lambda *a, **k: [])
    applied = vc.apply_mthreads_compat(fake)
    assert applied == ["flag_gems.ops._sparse_log_softmax.sort"]
    assert mod.sort() == "vendor"
    assert mod.sort._zl_vendor_fn is vendor
    assert mod.sort.__name__ == "generic"
    # already bound to the vendor implementation: no second wrapper
    assert vc.apply_mthreads_compat(fake) == []


def test_mthreads_paged_mqa_schedule_matches_mate_layout():
    # 8192 -> 32 tiles, 1024 -> 4 tiles; 72 work units over 2 SMs (36 each).
    rows = vc._mthreads_paged_mqa_schedule([8192, 1024, 8192, 1024], 64, 2)
    assert rows == [[0, 0], [2, 0], [4, 0]]
    # Fewer work units than SMs: idle SMs share the end sentinel.
    rows = vc._mthreads_paged_mqa_schedule([64, 128, 256], 64, 5)
    assert rows == [[0, 0], [1, 0], [2, 0], [3, 0], [3, 0], [3, 0]]
    # 256 batches of 8192 -> 8192 tiles; 2 SMs get 4096 tiles each.
    rows = vc._mthreads_paged_mqa_schedule([8192] * 256, 64, 2)
    assert rows == [[0, 0], [128, 0], [256, 0]]
