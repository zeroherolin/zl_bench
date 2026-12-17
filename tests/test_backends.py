import argparse
import types

import pytest

from zl_bench import backends
from zl_bench.plugins import parallel_warmup
from zl_bench.tools import run_batch


def test_vendor_specs_map_device_apis_and_visibility():
    nvidia = backends.detect("nvidia")
    assert (nvidia.vendor, nvidia.device_type) == ("nvidia", "cuda")
    assert nvidia.visible_envs == ("CUDA_VISIBLE_DEVICES",)
    ascend = backends.detect("ascend")
    assert (ascend.vendor, ascend.device_type) == ("ascend", "npu")
    assert ascend.visible_envs == ("ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES")
    metax = backends.detect("metax")
    assert metax.pin_env("3") == {"MACA_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}
    # backend aliases resolve to the FlagGems vendor names
    assert backends.detect("cuda").vendor == "nvidia"
    assert backends.detect("hip").vendor == "amd"
    assert backends.detect("musa").vendor == "mthreads"


def test_environment_overrides_and_unknown_vendor():
    assert backends.detect(environ={"GEMS_VENDOR": "Ascend"}).vendor == "ascend"
    assert backends.detect(environ={"PPU_SDK": "/opt/ppu"}).vendor == "thead"
    with pytest.raises(ValueError, match="not a known vendor"):
        backends.detect(environ={"GEMS_VENDOR": "not-a-vendor"})


def test_visible_tokens_and_pinning_per_vendor():
    amd = backends.detect("amd")
    assert amd.visible_tokens({"CUDA_VISIBLE_DEVICES": "0"}) == ["0"]
    assert amd.visible_tokens({"ROCR_VISIBLE_DEVICES": "3"}) == ["3"]
    assert amd.visible_tokens({"ROCR_VISIBLE_DEVICES": "3", "HIP_VISIBLE_DEVICES": "4"}) == ["3"]
    assert amd.pin_env("2") == {
        "ROCR_VISIBLE_DEVICES": "2", "HIP_VISIBLE_DEVICES": "2", "CUDA_VISIBLE_DEVICES": "2"}
    ascend = backends.detect("ascend")
    assert ascend.visible_tokens({"NPU_VISIBLE_DEVICES": " 5, 7 "}) == ["5", "7"]


def test_visible_devices_fall_back_to_device_count():
    api = types.SimpleNamespace(device_count=lambda: 3)
    b = backends.Backend("ascend", "npu",
                         visible_envs=("ASCEND_RT_VISIBLE_DEVICES",), api=api)
    assert b.visible_devices({}) == ["0", "1", "2"]
    assert b.visible_devices({"ASCEND_RT_VISIBLE_DEVICES": "4,6"}) == ["4", "6"]
    assert b.device_count() == 3


def test_hide_devices_hides_every_vendor_variable():
    env = {"CUDA_VISIBLE_DEVICES": "0", "ASCEND_RT_VISIBLE_DEVICES": "1",
           "MACA_VISIBLE_DEVICES": "2", "KEEP": "x"}
    backends.hide_devices(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["ASCEND_RT_VISIBLE_DEVICES"] == ""
    assert env["MACA_VISIBLE_DEVICES"] == "" and env["KEEP"] == "x"


def test_graph_capability_comes_from_the_device_api():
    cuda_api = types.SimpleNamespace(CUDAGraph=object, graph=lambda g: None)
    assert backends.Backend("nvidia", "cuda", api=cuda_api).graphs_supported()
    npu_api = types.SimpleNamespace(NPUGraph=object, graph=lambda g: None)
    assert backends.Backend("ascend", "npu", api=npu_api).graphs_supported()
    # a graph class without the context manager is not enough
    assert not backends.Backend("nvidia", "cuda",
                                api=types.SimpleNamespace(CUDAGraph=object)).graphs_supported()
    assert not backends.Backend("mthreads", "musa", api=types.SimpleNamespace()).graphs_supported()


def test_describe_names_the_backend():
    b = backends.Backend("ascend", "npu", source="test",
                         api=types.SimpleNamespace(synchronize=lambda: None))
    text = backends.describe(b)
    assert "ascend/npu" in text and "graphs=no" in text


def test_run_batch_uses_the_backend_visibility_variables(monkeypatch):
    b = backends.Backend("ascend", "npu",
                         visible_envs=("ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"),
                         api=types.SimpleNamespace(device_count=lambda: 2))
    monkeypatch.setattr(backends, "_CURRENT", b)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NPU_VISIBLE_DEVICES", raising=False)
    assert run_batch.visible_gpus(None, b) == ["0", "1"]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "5,6")
    assert run_batch.visible_gpus(None, b) == ["5", "6"]
    assert run_batch.visible_gpus("2,3", b) == ["2", "3"]
    assert run_batch._smi(["--list-gpus"]) is None  # idle probe is NVIDIA-only


def test_run_batch_spawn_pins_the_backend_and_uses_the_repo_script(tmp_path, monkeypatch):
    b = backends.Backend("ascend", "npu",
                         visible_envs=("ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"))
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
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "3" and env["NPU_VISIBLE_DEVICES"] == "3"
    assert captured["argv"] == ["bash", str(run_batch.ZL_BENCH / "scripts" / "run_pytest.sh")]


def test_parallel_warmup_reads_devices_from_the_backend(monkeypatch):
    b = backends.Backend("ascend", "npu",
                         visible_envs=("ASCEND_RT_VISIBLE_DEVICES",),
                         api=types.SimpleNamespace(device_count=lambda: 3))
    monkeypatch.setattr(backends, "_CURRENT", b)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    assert parallel_warmup._visible_devices() == ["0", "1", "2"]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,6")
    assert parallel_warmup._visible_devices() == ["4", "6"]
    monkeypatch.setenv("PARALLEL_WARMUP_GPUS", "2")
    monkeypatch.delenv("FLAGGEMS_PERF_WARMUP_WORKER", raising=False)
    assert parallel_warmup._requested_gpus() == 2
