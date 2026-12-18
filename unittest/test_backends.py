import argparse
import sys
import types

import pytest

import backends
import parallel_warmup
import run_batch


def test_vendor_specs_map_device_apis_and_visibility():
    assert set(backends.SPECS) == {"nvidia", "thead", "mthreads", "metax", "hygon"}
    nvidia = backends.detect("nvidia")
    assert (nvidia.vendor, nvidia.device_type, nvidia.platform) == (
        "nvidia", "cuda", "NVIDIA Hopper")
    assert nvidia.visible_envs == ("CUDA_VISIBLE_DEVICES",)
    assert nvidia.triton_targets == ("cuda",)
    thead = backends.detect("thead")
    assert (thead.device_type, thead.triton_targets, thead.platform) == (
        "cuda", ("ppu",), "PPU ZW810E")
    assert thead.query_cmd == "ppu-smi"
    mthreads = backends.detect("mthreads")
    assert (mthreads.device_type, mthreads.triton_targets, mthreads.platform) == (
        "musa", ("musa",), "MTT S5000")
    assert mthreads.visible_envs == ("MUSA_VISIBLE_DEVICES",)
    metax = backends.detect("metax")
    assert (metax.device_type, metax.triton_targets, metax.platform) == (
        "cuda", ("maca",), "MetaX C550")
    assert metax.pin_env("3") == {"MACA_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}
    hygon = backends.detect("hygon")
    assert (hygon.device_type, hygon.triton_targets, hygon.platform) == (
        "cuda", ("hip",), "HCU BW1000")
    # backend aliases resolve to the FlagGems vendor names
    assert backends.detect("cuda").vendor == "nvidia"
    assert backends.detect("ppu").vendor == "thead"
    assert backends.detect("musa").vendor == "mthreads"
    assert backends.detect("maca").vendor == "metax"
    assert backends.detect("hip").vendor == "hygon"
    assert backends.detect("hcu").vendor == "hygon"
    with pytest.raises(ValueError, match="not a supported vendor"):
        backends.detect("not-a-vendor")


def test_environment_overrides_and_unknown_vendor():
    assert backends.detect(environ={"GEMS_VENDOR": "Hygon"}).vendor == "hygon"
    assert backends.detect(environ={"PPU_SDK": "/opt/ppu"}).vendor == "thead"
    assert backends.detect(environ={"FLAGTREE_BACKEND": "metax"}).vendor == "metax"
    assert backends._vendor_from_env({"FLAGTREE_BACKEND": "maca"}) == ("metax", "env:FLAGTREE_BACKEND")
    # an unknown FlagTree backend is not a FlagGems vendor override: ignored
    assert backends._vendor_from_env({"FLAGTREE_BACKEND": "not-a-backend"}) == (None, "")
    with pytest.raises(ValueError, match="not a known vendor"):
        backends.detect(environ={"GEMS_VENDOR": "not-a-vendor"})


def test_torch_maca_version_identifies_metax(monkeypatch):
    fake = types.ModuleType("torch")
    fake.version = types.SimpleNamespace(maca="3.7.0.7")
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert backends._vendor_from_torch() == ("metax", "torch.version.maca")


def test_visible_tokens_and_pinning_per_vendor():
    metax = backends.detect("metax")
    assert metax.visible_tokens({"CUDA_VISIBLE_DEVICES": "0"}) == ["0"]
    assert metax.visible_tokens({"MACA_VISIBLE_DEVICES": "3"}) == ["3"]
    assert metax.visible_tokens({"MACA_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "4"}) == ["3"]
    assert metax.pin_env("2") == {
        "MACA_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}
    hygon = backends.detect("hygon")
    assert hygon.visible_tokens({"HIP_VISIBLE_DEVICES": " 5, 7 "}) == ["5", "7"]
    assert hygon.pin_env("2") == {
        "HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}
    mthreads = backends.detect("mthreads")
    assert mthreads.pin_env("4") == {"MUSA_VISIBLE_DEVICES": "4"}
    thead = backends.detect("thead")
    assert thead.visible_tokens({"CUDA_VISIBLE_DEVICES": "1, 2"}) == ["1", "2"]


def test_visible_devices_fall_back_to_device_count():
    api = types.SimpleNamespace(device_count=lambda: 3)
    b = backends.Backend("mthreads", "musa",
                         visible_envs=("MUSA_VISIBLE_DEVICES",), api=api)
    assert b.visible_devices({}) == ["0", "1", "2"]
    assert b.visible_devices({"MUSA_VISIBLE_DEVICES": "4,6"}) == ["4", "6"]
    assert b.device_count() == 3


def test_hide_devices_hides_every_vendor_variable():
    env = {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "1",
           "MACA_VISIBLE_DEVICES": "2", "MUSA_VISIBLE_DEVICES": "3", "KEEP": "x"}
    backends.hide_devices(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["HIP_VISIBLE_DEVICES"] == ""
    assert env["MACA_VISIBLE_DEVICES"] == "" and env["MUSA_VISIBLE_DEVICES"] == ""
    assert env["KEEP"] == "x"


def test_graph_capability_comes_from_the_device_api():
    cuda_api = types.SimpleNamespace(CUDAGraph=object, graph=lambda g: None)
    assert backends.Backend("nvidia", "cuda", api=cuda_api).graphs_supported()
    musa_api = types.SimpleNamespace(MUSAGraph=object, graph=lambda g: None)
    assert backends.Backend("mthreads", "musa", api=musa_api).graphs_supported()
    # a graph class without the context manager is not enough
    assert not backends.Backend("nvidia", "cuda",
                                api=types.SimpleNamespace(CUDAGraph=object)).graphs_supported()
    assert not backends.Backend("mthreads", "musa", api=types.SimpleNamespace()).graphs_supported()


def test_describe_names_the_backend():
    b = backends.Backend("metax", "cuda", platform="MetaX C550", source="test",
                         api=types.SimpleNamespace(synchronize=lambda: None))
    text = backends.describe(b)
    assert "metax/cuda (MetaX C550)" in text and "graphs=no" in text


def test_run_batch_uses_the_backend_visibility_variables(monkeypatch):
    b = backends.Backend("hygon", "cuda",
                         visible_envs=("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
                         api=types.SimpleNamespace(device_count=lambda: 2))
    monkeypatch.setattr(backends, "_CURRENT", b)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert run_batch.visible_gpus(None, b) == ["0", "1"]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "5,6")
    assert run_batch.visible_gpus(None, b) == ["5", "6"]
    assert run_batch.visible_gpus("2,3", b) == ["2", "3"]
    assert run_batch._smi(["--list-gpus"]) is None  # nvidia-smi probe only


def test_run_batch_spawn_pins_the_backend_and_uses_the_repo_script(tmp_path, monkeypatch):
    b = backends.Backend("hygon", "cuda",
                         visible_envs=("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"))
    monkeypatch.setattr(backends, "_CURRENT", b)
    captured = {}

    class Proc:
        def __init__(self, argv, **kwargs):
            captured["argv"] = argv
            captured.update(kwargs)

    monkeypatch.setattr(run_batch.subprocess, "Popen", Proc)
    args = argparse.Namespace(env={}, pythonpath=None, use_flagtune=0, shape_file=None,
                              replay_root=None)
    case = run_batch.Case("main", "mm", "mm", "mm")
    run_batch._spawn(case, tmp_path, "3", args, "")
    env = captured["env"]
    assert env["HIP_VISIBLE_DEVICES"] == "3" and env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["BENCH_MODE"] == "kernel"
    assert captured["argv"] == [sys.executable, str(run_batch.PYTHON_DIR / "run_pytest.py")]
    case = run_batch.Case("main", "mm", "mm", "mm", "cudagraph")
    run_batch._spawn(case, tmp_path, "3", args, "")
    assert captured["env"]["BENCH_MODE"] == "cudagraph"


def test_parallel_warmup_reads_devices_from_the_backend(monkeypatch):
    b = backends.Backend("mthreads", "musa",
                         visible_envs=("MUSA_VISIBLE_DEVICES",),
                         api=types.SimpleNamespace(device_count=lambda: 3))
    monkeypatch.setattr(backends, "_CURRENT", b)
    monkeypatch.delenv("MUSA_VISIBLE_DEVICES", raising=False)
    assert parallel_warmup._visible_devices() == ["0", "1", "2"]
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "4,6")
    assert parallel_warmup._visible_devices() == ["4", "6"]
    monkeypatch.setenv("PARALLEL_WARMUP_GPUS", "2")
    monkeypatch.delenv("FLAGGEMS_PERF_WARMUP_WORKER", raising=False)
    assert parallel_warmup._requested_gpus() == 2
