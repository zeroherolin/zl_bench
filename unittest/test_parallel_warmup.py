import types

import backends
import parallel_warmup as warmup


def test_gpu_count(monkeypatch, capsys):
    monkeypatch.delenv("FLAGGEMS_PERF_WARMUP_WORKER", raising=False)
    for off in ("", "0", "1"):  # unset, or the documented ways to turn it off: silent
        monkeypatch.setenv("PARALLEL_WARMUP_GPUS", off)
        assert warmup._requested_gpus() == 0 and capsys.readouterr().out == ""
    for bad in ("all", "-2", "2.5"):  # asked for and not given: said so
        monkeypatch.setenv("PARALLEL_WARMUP_GPUS", bad)
        assert warmup._requested_gpus() == 0
        assert "is not a device count" in capsys.readouterr().out


def test_shards_split_every_entry_of_the_shape_set():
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


def test_reads_only_entries_with_shapes(tmp_path):
    path = tmp_path / "set.yaml"
    path.write_text("mm:\n  shapes:\n  - [1, 2]\n  - [3, 4]\nempty:\n  shape_desc: M\nodd: 3\n")
    assert warmup._read_shape_yaml(str(path)) == {"mm": {"shapes": [[1, 2], [3, 4]]}}


def test_reads_devices_from_the_backend(monkeypatch):
    b = backends.Backend("mthreads", "musa",
                         visible_envs=("MUSA_VISIBLE_DEVICES",),
                         api=types.SimpleNamespace(device_count=lambda: 3))
    monkeypatch.setattr(backends, "_CURRENT", b)
    monkeypatch.delenv("MUSA_VISIBLE_DEVICES", raising=False)
    assert warmup._visible_devices() == ["0", "1", "2"]
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "4,6")
    assert warmup._visible_devices() == ["4", "6"]
    monkeypatch.setenv("PARALLEL_WARMUP_GPUS", "2")
    monkeypatch.delenv("FLAGGEMS_PERF_WARMUP_WORKER", raising=False)
    assert warmup._requested_gpus() == 2
