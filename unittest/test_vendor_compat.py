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
