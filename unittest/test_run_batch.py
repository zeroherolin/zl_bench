import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import types

import pytest

import backends
import run_batch


def _row(repo, op, op_file, collected="yes", marked_skip=""):
    return {"repo": repo, "op": op, "op_file": op_file,
            "collected": collected, "marked_skip": marked_skip}


INVENTORY = {
    "main": [
        _row("main", "abs", "abs"),
        _row("main", "perf_x", "a"),
        _row("main", "perf_x", "FLA/b"),
        _row("main", "skipped", "skipped", marked_skip="yes"),
        _row("main", "npu_only", "npu_only", collected="no"),
        _row("main", "dismissed", "dismissed"),
    ],
    "vllm": [_row("vllm", "abs", "abs")],
}


def _args(tmp_path, **kw):
    dismiss = tmp_path / "dismiss.txt"
    dismiss.write_text("# comment\nmain:dismissed@dismissed\nvllm:nothing@nothing\n")
    base = {"all": False, "ops": None, "ops_file": None, "op_list": None, "repos": None,
                "dismiss": dismiss, "include_marked_skip": False}
    base.update(kw)
    return argparse.Namespace(**base)


def test_load_dismiss(tmp_path):
    entry = run_batch.DismissEntry
    assert run_batch.load_dismiss(_args(tmp_path).dismiss) == {
        entry("main", "dismissed", "dismissed", None),
        entry("vllm", "nothing", "nothing", None)}


def test_load_dismiss_scopes_platform_entries(tmp_path):
    path = tmp_path / "dismiss.txt"
    path.write_text("# comment\n"
                    "main:glu@glu\n"
                    "vllm:gemma_rms_norm@gemma_rms_norm\n"
                    "main:glu_metax@glu_metax vendor=metax\n"
                    "vllm:y@y vendor=mthreads\n"
                    "main:z@z vendor=hygon\n")
    entry = run_batch.DismissEntry
    plain = {entry("main", "glu", "glu", None),
             entry("vllm", "gemma_rms_norm", "gemma_rms_norm", None)}
    assert run_batch.load_dismiss(path, "nvidia") == plain
    assert run_batch.load_dismiss(path, "metax") == plain | {
        entry("main", "glu_metax", "glu_metax", "metax")}
    assert run_batch.load_dismiss(path, "mthreads") == plain | {
        entry("vllm", "y", "y", "mthreads")}
    assert run_batch.load_dismiss(path, "hygon") == plain | {
        entry("main", "z", "z", "hygon")}
    # without a known platform only unscoped entries apply
    assert run_batch.load_dismiss(path) == plain


@pytest.mark.parametrize("line", [
    "main:op@op vendor=bogus",
    "main:op@op vendor=",
    "main:op@op vendor=metax vendor=nvidia",
    "main:op@op mode=cudagraph",
    "other:op@op",
    "main@metax:op",
    "main:",
    ":",
])
def test_dismiss_rejects_bad_entries(tmp_path, line):
    path = tmp_path / "dismiss.txt"
    path.write_text(line + "\n")
    with pytest.raises(SystemExit):
        run_batch.load_dismiss(path, "metax")


def test_select_all_applies_scoped_dismiss_by_vendor(tmp_path):
    inv = {"main": [_row("main", "a", "a"), _row("main", "b", "b")], "vllm": []}
    args = _args(tmp_path, all=True)
    args.dismiss.write_text("main:a@a vendor=metax\nmain:never@never\n")
    assert [c.key for c in run_batch.resolve_selection(args, inv, vendor="nvidia")] == [
        "main:a@a", "main:b@b"]
    assert [c.key for c in run_batch.resolve_selection(args, inv, vendor="metax")] == [
        "main:b@b"]


def test_dismiss_entry_with_op_file_matches_only_that_file(tmp_path):
    args = _args(tmp_path, all=True)
    args.dismiss.write_text("main:perf_x@a\n")
    cases = run_batch.resolve_selection(args, INVENTORY, vendor="nvidia")
    assert [c.key for c in cases] == [
        "main:abs@abs", "main:perf_x@FLA/b", "main:dismissed@dismissed", "vllm:abs@abs"]


def test_select_all_filters_and_names_duplicates(tmp_path):
    cases = run_batch.resolve_selection(_args(tmp_path, all=True), INVENTORY)
    assert [c.key for c in cases] == [
        "main:abs@abs", "main:perf_x@a", "main:perf_x@FLA/b", "vllm:abs@abs"]
    assert [c.run_name for c in cases] == ["abs", "perf_x@a", "perf_x@FLA_b", "abs"]


def test_select_specs(tmp_path):
    cases = run_batch.resolve_selection(
        _args(tmp_path, ops=["abs", "vllm:abs", "perf_x@FLA/b"]), INVENTORY)
    assert [c.key for c in cases] == ["main:abs@abs", "vllm:abs@abs", "main:perf_x@FLA/b"]


def test_an_op_named_twice_is_selected_once(tmp_path):
    # changed_ops.txt and a diverged list joined into one file name some ops twice
    ops = tmp_path / "ops.txt"
    ops.write_text("main:abs@abs\nvllm:abs\nabs\n# a comment\nmain:abs@abs\n")
    cases = run_batch.resolve_selection(_args(tmp_path, ops_file=ops, ops=["abs"]), INVENTORY)
    assert [c.key for c in cases] == ["main:abs@abs", "vllm:abs@abs"]


@pytest.mark.parametrize("spec", ["perf_x", "nope", "other:abs", "abs@nope"])
def test_select_rejects_bad_specs(tmp_path, spec):
    with pytest.raises(SystemExit):
        run_batch.resolve_selection(_args(tmp_path, ops=[spec]), INVENTORY)


def test_op_list_entries_can_ask_for_cudagraph_mode(tmp_path):
    lst = tmp_path / "custom-list.txt"
    lst.write_text("# list\nmain:abs@abs\nvllm:abs mode=cudagraph\n")
    cases = run_batch.resolve_selection(_args(tmp_path, op_list=[str(lst)]), INVENTORY)
    assert [(c.key, c.mode) for c in cases] == [
        ("main:abs@abs", "kernel"), ("vllm:abs@abs", "cudagraph")]


def test_op_list_rejects_an_unknown_mode(tmp_path):
    with pytest.raises(SystemExit):
        run_batch._spec_and_mode("main:abs@abs mode=operator")


def test_auto_op_lists_follow_the_backend():
    assert run_batch.op_list_names(["auto"], backends.detect("nvidia")) == ["hopper-common"]
    assert run_batch.op_list_names(["auto"], backends.detect("thead")) == [
        "ppu-common", "ppu-spec"]
    assert run_batch.op_list_names(["auto"], backends.detect("mthreads")) == [
        "mthreads-common", "mthreads-spec"]
    assert run_batch.op_list_names(["auto"], backends.detect("metax")) == [
        "metax-common", "metax-spec"]
    with pytest.raises(SystemExit):
        run_batch.op_list_names(["auto"], backends.detect("hygon"))


def test_auto_op_lists_use_the_explicit_vendor(tmp_path, monkeypatch):
    inv = run_batch.load_inventory()
    args = _args(tmp_path, op_list=["auto"])
    monkeypatch.setattr(run_batch.backends, "current", lambda: backends.detect("nvidia"))
    nvidia = run_batch.resolve_selection(args, inv, vendor="nvidia")
    metax = run_batch.resolve_selection(args, inv, vendor="metax")
    mthreads = run_batch.resolve_selection(args, inv, vendor="mthreads")
    assert any(c.key == "main:metax_linear_tuning_policy@linear" and c.mode == "cudagraph"
               for c in metax)
    assert not any(c.key == "main:metax_linear_tuning_policy@linear" for c in nvidia)
    assert any(c.key == "main:acos@acos" for c in nvidia)
    assert not any(c.key == "main:acos@acos" for c in metax)
    assert any(c.key == "vllm:perf_fused_norm_rope_mthreads_vs_h100@fused_norm_rope"
               for c in mthreads)
    assert not any(c.key == "vllm:perf_fused_norm_rope_mthreads_vs_h100@fused_norm_rope"
                   for c in nvidia)
    assert any(c.key == "main:abs@abs" for c in mthreads)


def test_committed_op_lists_are_unique_valid_and_not_dismissed():
    inv = run_batch.load_inventory()
    index = {(label, r["op"], r["op_file"]): r
             for label, rows in inv.items() for r in rows}
    platform_lists = {
        "hopper-common": "nvidia",
        "ppu-common": "thead",
        "ppu-spec": "thead",
        "mthreads-common": "mthreads",
        "mthreads-spec": "mthreads",
        "metax-common": "metax",
        "metax-spec": "metax",
    }
    list_keys = {}
    for name, vendor in platform_lists.items():
        path = run_batch.OPS_DIR / f"{name}.txt"
        keys = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            spec, _mode = run_batch._spec_and_mode(line)
            keys.append(run_batch._split_spec(spec))
        assert len(keys) == len(set(keys)), f"{name}: duplicate entries"
        dismissed = run_batch.load_dismiss(run_batch.OPS_DIR / "dismiss.txt", vendor)
        exact = {(e.repo, e.op, e.op_file) for e in dismissed if e.op_file}
        loose = {(e.repo, e.op) for e in dismissed if not e.op_file}
        for key in keys:
            row = index.get(key)
            assert row is not None, (name, key)
            assert row.get("marked_skip") != "yes", (name, key)
            assert row.get("collected") != "no", (name, key)
            assert key not in exact and (key[0], key[1]) not in loose, (name, key)
        list_keys[name] = set(keys)
    for common, spec in (
            ("ppu-common", "ppu-spec"),
            ("mthreads-common", "mthreads-spec"),
            ("metax-common", "metax-spec")):
        assert not (list_keys[common] & list_keys[spec]), f"{common} overlaps {spec}"


def test_committed_op_lists_select_from_the_inventory(tmp_path):
    inv = run_batch.load_inventory()
    for name in ("hopper-common", "ppu-common", "ppu-spec", "mthreads-common",
                 "mthreads-spec", "metax-common", "metax-spec"):
        cases = run_batch.resolve_selection(_args(tmp_path, op_list=[name]), inv)
        assert cases, name
    spec = run_batch.resolve_selection(_args(tmp_path, op_list=["metax-spec"]), inv)
    assert any(c.key == "main:metax_linear_tuning_policy@linear" and c.mode == "cudagraph"
               for c in spec)
    ppu_spec = run_batch.resolve_selection(_args(tmp_path, op_list=["ppu-spec"]), inv)
    assert any(c.key == "main:mm_w8a8_int8_thead@mm_w8a8_int8" for c in ppu_spec)
    mthreads_spec = run_batch.resolve_selection(
        _args(tmp_path, op_list=["mthreads-spec"]), inv)
    assert any(c.key == "vllm:perf_deep_gemm_fp8_o_proj_mthreads_vs_h100"
                      "@deep_gemm_fp8_o_proj" for c in mthreads_spec)


def test_metax_common_excludes_tests_skipped_on_metax(tmp_path):
    inv = run_batch.load_inventory()
    keys = {c.key for c in run_batch.resolve_selection(
        _args(tmp_path, op_list=["metax-common"]), inv)}
    # every case skips on MetaX: body/helper gates, missing features or modules
    for key in (
            "main:beam_search_score@beam_search_score",
            "main:beam_search_score_@beam_search_score",
            "main:dswiglu@dswiglu",
            "main:mm_w8a8_fp8@mm_w8a8_fp8",
            "main:mm_w8a8_int8_thead@mm_w8a8_int8",
            "main:perf_sparse_attention@blas_perf_parallel",
            "vllm:beam_search_score@beam_search_score",
            "vllm:beam_search_score_@beam_search_score",
            "vllm:chunk_kda_fwd_with_cumulative_g@chunk_kda",
            "vllm:fused_allreduce_rms_norm_benchmark@fused_allreduce_rms_norm",
            "vllm:megamhc@megamhc",
            "vllm:megamoe@megamoe",
            "vllm:megapreattention@megapreattention",
            "vllm:megapreattention_ppu@megapreattention",
            "vllm:perf_sparse_attention@blas_perf_parallel",
            "vllm:perf_try_low_latency_gemm@try_low_latency_gemm",
            "vllm:perf_try_low_latency_gemm_vs_vllm_plan@try_low_latency_gemm",
            "vllm:perf_w8a8_block_fp8_matmul_deepgemm@blas_perf_parallel"):
        assert key not in keys
    # partial skip: only legacy runs, so the test stays in the common path
    assert "vllm:marlin_gemm@marlin_gemm" in keys
    # blacklist prefix matches do not remove measurable variants
    for key in (
            "main:nll_loss2d_backward@nll_loss2d",
            "main:nll_loss2d_forward@nll_loss2d",
            "main:std_dim@std",
            "main:upsample_bicubic2d_aa_backward@upsample_bicubic2d_aa"):
        assert key in keys
    assert "main:Concat@Concat" in keys


def test_hopper_common_excludes_tests_skipped_on_nvidia(tmp_path):
    inv = run_batch.load_inventory()
    keys = {c.key for c in run_batch.resolve_selection(
        _args(tmp_path, op_list=["hopper-common"]), inv)}
    # gated to another vendor or a non-CUDA device (always SKIP on NVIDIA Hopper)
    for key in (
            "main:hygon_fp32_flash_attention_forward@flash_attention_forward",
            "main:mm_w8a8_int8_thead@mm_w8a8_int8",
            "main:rms_norm_w8a16_int8@rms_norm",
            "vllm:compressor@compressor",
            "vllm:perf_fused_norm_rope_ascend@fused_norm_rope_ascend",
            "vllm:perf_try_low_latency_gemm_thead_vs_h100@try_low_latency_gemm",
            "vllm:perf_int8_einsum@int8_einsum",
            "vllm:perf_deep_gemm_fp8_o_proj_int8_vs_h100@deep_gemm_fp8_o_proj",
            "vllm:qsa_select_paged_decode_ascend_perf_bf16@qsa_select_paged_decode",
            "vllm:v2_apply_penalties@v2_apply_penalties"):
        assert key not in keys
    # still measurable on NVIDIA Hopper
    for key in ("main:abs@abs", "main:mul_backward@mul",
                "vllm:perf_fused_norm_rope@fused_norm_rope"):
        assert key in keys


MX_PROC = """\
+---------------------------------------------------------------------------------+
| Process:                                                                        |
|  GPU                    PID         Process Name                 GPU Memory     |
|                                                                  Usage(MiB)     |
|=================================================================================|
|  5                  1015188         python                       404            |
|  6                  202             /usr/bin/foo bar             12             |
|  no process found                                                               |
+---------------------------------------------------------------------------------+
"""
MX_MEM = """\
Attached GPUs                                     : 8
GPU#5  MXC550  0000:ba:00.0
    Memory
        vis_vram used                             : 999999 KB
        vram used                                 : 883008 KB
        vram usage                                : 1.3 %
GPU#7  MXC550  0000:da:00.0
    Memory
        vis_vram used                             : 900000 KB
        vram used                                 : 900000 KB
        vram usage                                : 1.3 %
End of Log
"""


def test_metax_probe_output_parsing():
    assert run_batch.parse_metax_processes(MX_PROC) == {
        "5": ["pid 1015188 python (404 MiB)"],
        "6": ["pid 202 /usr/bin/foo bar (12 MiB)"]}
    assert run_batch.parse_metax_memory(MX_MEM) == {"5": 862, "7": 878}


def test_gpu_users_uses_mx_smi_on_metax(monkeypatch):
    monkeypatch.setattr(backends, "_CURRENT", backends.detect("metax"))
    responses = {"5": MX_PROC, "7": MX_PROC, "8": MX_PROC}

    def fake(args):
        gpu = args[args.index("-i") + 1]
        if "--show-process" in args:
            return responses.get(gpu, "")
        if gpu == "7":
            return MX_MEM
        if gpu == "8":
            return MX_MEM.replace("GPU#7", "GPU#8").replace(
                "vram used                                 : 900000 KB",
                "vram used                                 : 2000000 KB")
        return ""

    monkeypatch.setattr(run_batch, "_mxsmi", fake)
    assert run_batch.gpu_users("5") == ["pid 1015188 python (404 MiB)"]
    assert run_batch.gpu_users("7") == []
    assert run_batch.gpu_users("8") == ["1953 MiB in use by processes not visible here"]
    assert run_batch.gpu_users("9") is None


PPU_GPUS = "0, GPU-aaa, 11\n1, GPU-bbb, 1200\n"
PPU_APPS = "GPU-bbb, 4242, , 1024\n"


MTT_MEM = """==============mthreads-gmi LOG==============
GPU 00000000:01:00.0
FB Memory Usage
    Total : 16384 MiB
    Used  : 1200 MiB
    Free  : 15184 MiB
"""


def test_mthreads_probe_output_parsing():
    assert run_batch.parse_mthreads_memory(MTT_MEM) == 1200
    assert run_batch.parse_mthreads_memory(
        "FB Memory Usage\nTotal : 1 GiB\nUsed : 2 GiB\n") == 2048
    assert run_batch.parse_mthreads_memory("no memory block") is None


def test_gpu_users_uses_mthreads_gmi_on_mthreads(monkeypatch):
    monkeypatch.setattr(backends, "_CURRENT", backends.detect("mthreads"))
    asked = []

    def fake(args):
        asked.append(args)
        gpu = args[args.index("-i") + 1]
        if gpu == "0":
            return MTT_MEM.replace("1200", "10")
        if gpu == "1":
            return MTT_MEM
        return None

    monkeypatch.setattr(run_batch, "_mthreadsgmi", fake)
    assert run_batch.gpu_users("0") == []
    assert run_batch.gpu_users("1") == ["1200 MiB in use by processes not visible here"]
    assert run_batch.gpu_users("2") is None
    assert all(args[:4] == ["-q", "-d", "MEMORY", "-i"] for args in asked)


def test_gpu_users_uses_ppu_smi_on_thead(monkeypatch):
    monkeypatch.setattr(backends, "_CURRENT", backends.detect("thead"))

    def fake(args):
        gpu = args[args.index("-i") + 1]
        if args[0].startswith("--query-ppu="):
            return PPU_GPUS if gpu in ("0", "1") else ""
        if gpu == "1":
            return PPU_APPS
        return "" if gpu == "0" else None

    monkeypatch.setattr(run_batch, "_ppusmi", fake)
    assert run_batch.gpu_users("0") == []
    assert run_batch.gpu_users("1") == ["pid 4242 (1024 MiB)"]
    assert run_batch.gpu_users("2") is None
    # the memory floor also catches processes hidden by a PID namespace
    monkeypatch.setattr(run_batch, "_ppusmi", lambda args: (
        PPU_GPUS if args[0].startswith("--query-ppu=") else ""))
    assert run_batch.gpu_users("1") == ["1200 MiB in use by processes not visible here"]


def test_gpu_users_reports_conflicting_process_names():
    assert run_batch.parse_compute_apps(
        "GPU-bbb, 7, python, 5\nGPU-bbb, 8, , 6\n", "GPU-bbb") == [
        "pid 7 python (5 MiB)", "pid 8 (6 MiB)"]


def test_partition_is_stable_and_complete(tmp_path):
    cases = run_batch.resolve_selection(_args(tmp_path, all=True), INVENTORY)
    first = run_batch.partition(cases, ["0", "1", "2"])
    again = run_batch.partition(list(reversed(cases)), ["0", "1", "2"])
    assert {g: sorted(c.key for c in cs) for g, cs in first.items()} == \
        {g: sorted(c.key for c in cs) for g, cs in again.items()}
    assert sorted(c.key for cs in first.values() for c in cs) == sorted(c.key for c in cases)


SMI_GPUS = "0, GPU-aaa, 3\n1, GPU-bbb, 1034\n2, GPU-ccc, 20480\n"
SMI_APPS = "GPU-bbb, 4242, python, 1024\nGPU-bbb, 4243, /usr/bin/foo, 10\n"


def test_gpu_parsing():
    gpus = run_batch.parse_gpus(SMI_GPUS)
    assert gpus["0"] == gpus["GPU-aaa"] == ("GPU-aaa", 3)
    assert run_batch.parse_compute_apps(SMI_APPS, "GPU-aaa") == []
    assert run_batch.parse_compute_apps(SMI_APPS, "GPU-bbb") == [
        "pid 4242 python (1024 MiB)", "pid 4243 /usr/bin/foo (10 MiB)"]


def test_gpu_users(monkeypatch):
    monkeypatch.setattr(backends, "_CURRENT", backends.detect("nvidia"))
    out = {"--query-gpu=index,uuid,memory.used": SMI_GPUS}
    monkeypatch.setattr(run_batch, "_smi", lambda args: out.get(args[0], SMI_APPS))
    assert run_batch.gpu_users("0") == []
    assert len(run_batch.gpu_users("1")) == 2
    assert run_batch.gpu_users("2") == ["20480 MiB in use by processes not visible here"]
    assert run_batch.gpu_users("9") is None


def test_wait_for_idle_gpu_policies(monkeypatch):
    monkeypatch.setattr(run_batch, "gpu_users", lambda gpu: ["pid 1 x (1 MiB)"])
    assert run_batch.wait_for_idle_gpu("0", "ignore") == ""
    assert run_batch.wait_for_idle_gpu("0", "warn") == "gpu_busy"
    calls = iter([["pid 1 x (1 MiB)"], []])
    monkeypatch.setattr(run_batch, "gpu_users", lambda gpu: next(calls))
    monkeypatch.setattr(run_batch, "BUSY_POLL_S", 0)
    assert run_batch.wait_for_idle_gpu("0", "wait").startswith("gpu_wait=")


def test_gpu_users_asks_about_one_gpu(monkeypatch):
    # a query over every GPU of a busy box takes seconds, and one is made before each run
    monkeypatch.setattr(backends, "_CURRENT", backends.detect("nvidia"))
    asked = []
    monkeypatch.setattr(run_batch, "_smi", lambda args: asked.append(args) or "")
    run_batch.gpu_users("GPU-bbb")
    assert len(asked) == 2 and all(args[-2:] == ["-i", "GPU-bbb"] for args in asked)


@pytest.fixture
def fresh_stop(monkeypatch):
    """The driver-wide stop flag and child registry, reset for one test."""
    monkeypatch.setattr(run_batch, "_stop", threading.Event())
    monkeypatch.setattr(run_batch, "_children", set())
    monkeypatch.setattr(run_batch, "TERM_GRACE_S", 2)


def _sleeper(seconds=60):
    """A stand-in for a run: its own session, with a child that would outlive it."""
    return subprocess.Popen(["bash", "-c", f"sleep {seconds} & wait"], start_new_session=True)


def _group_gone(pgid, within=3.0):
    """The process group has no member left. Its orphans are reaped by init a moment
    after they are killed, so give it a short while."""
    deadline = time.time() + within
    while time.time() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def _stubborn(seconds=60):
    """A run whose leader dies on SIGTERM while a process it started ignores the signal,
    like a python stuck in a CUDA call under bash."""
    child = ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             f"print('up', flush=True); time.sleep({seconds})")
    proc = subprocess.Popen(["bash", "-c", f"{sys.executable} -c \"{child}\" & wait"],
                            start_new_session=True, stdout=subprocess.PIPE)
    assert proc.stdout.readline() == b"up\n"  # the child ignores SIGTERM from here on
    proc.stdout.close()
    return proc


def test_a_run_that_ignores_sigterm_is_killed(fresh_stop):
    proc = _stubborn()
    t0 = time.time()
    assert run_batch._wait(proc, 1) == (124, True)
    # the leader was gone at once; the group is not left to the child that stays
    assert 1 + run_batch.TERM_GRACE_S <= time.time() - t0 < 1 + run_batch.TERM_GRACE_S + 3
    assert _group_gone(proc.pid, within=1.0)


def test_timeout_kills_the_whole_process_group(fresh_stop):
    proc = _sleeper()
    assert run_batch._wait(proc, 1) == (124, True)
    assert _group_gone(proc.pid)


def test_stop_all_ends_the_runs_under_way(fresh_stop):
    proc = _sleeper()
    seen = []
    waiter = threading.Thread(target=lambda: seen.append(run_batch._wait(proc, 0)))
    waiter.start()
    while not run_batch._children:  # until _wait has registered the run
        time.sleep(0.01)
    t0 = time.time()
    run_batch.stop_all()
    waiter.join(timeout=10)
    assert not waiter.is_alive() and time.time() - t0 < 5
    assert seen[0][1] is False and seen[0][0] != 0  # ended by the signal, not a timeout
    assert _group_gone(proc.pid) and run_batch.stopping()


def test_attempt_gives_no_result_once_the_driver_stops(fresh_stop, tmp_path, monkeypatch):
    case = run_batch.Case("main", "abs", "abs", "abs")
    args = argparse.Namespace(busy_gpu="ignore", op_timeout=0)
    (tmp_path / ".triton_cache").mkdir()
    monkeypatch.setattr(run_batch, "_spawn", lambda *a: _sleeper(0))
    assert run_batch._attempt(case, tmp_path, "0", args, "") == (0, False, "")
    assert not (tmp_path / ".triton_cache").exists()  # left behind only by a killed run
    run_batch._stop.set()
    with pytest.raises(run_batch.Interrupted):
        run_batch._attempt(case, tmp_path, "0", args, "")


def test_waiting_for_a_busy_gpu_can_be_interrupted(fresh_stop, monkeypatch):
    monkeypatch.setattr(run_batch, "gpu_users", lambda gpu: ["pid 1 x (1 MiB)"])
    threading.Timer(0.2, run_batch._stop.set).start()
    t0 = time.time()
    with pytest.raises(run_batch.Interrupted):
        run_batch.wait_for_idle_gpu("0", "wait")  # BUSY_POLL_S is 30 s
    assert time.time() - t0 < 5


@pytest.fixture
def default_signals():
    """SIGINT, SIGTERM and SIGHUP as a foreground process has them, whatever pytest was
    started under (nohup, a background job). Yields their handlers."""
    wanted = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL,
              signal.SIGHUP: signal.SIG_DFL}
    previous = {sig: signal.signal(sig, handler) for sig, handler in wanted.items()}
    yield list(wanted.values())
    for sig, handler in previous.items():
        signal.signal(sig, handler if handler is not None else signal.SIG_DFL)


def _handlers():
    return [signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)]


each_signal = pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP],
                                      ids=["SIGINT", "SIGTERM", "SIGHUP"])


@each_signal
@pytest.mark.parametrize("receiver", ["process", "another thread"])
def test_run_workers_stops_on_a_signal(fresh_stop, default_signals, sig, receiver):
    started, done = threading.Event(), []

    def job():
        for i in range(3):
            if run_batch.stopping():
                return
            proc = _sleeper(10)
            started.set()
            run_batch._wait(proc, 0)
            if run_batch.stopping():
                raise run_batch.Interrupted
            done.append(i)

    def interrupt():
        started.wait()
        if receiver == "process":
            os.kill(os.getpid(), sig)
        else:
            # The kernel may hand a signal to any thread, and one that another thread
            # receives does not wake a main thread blocked in join().
            signal.pthread_kill(threading.get_ident(), sig)

    threading.Thread(target=interrupt).start()
    t0 = time.time()
    assert run_batch.run_workers([job, job]) is False
    assert time.time() - t0 < 8 and done == []  # no run went on after the interrupt
    assert _handlers() == default_signals  # put back


def test_a_signal_while_the_jobs_are_started_stops_them_too(fresh_stop, default_signals):
    # The first job runs, and the signal arrives, before the last thread is started: the
    # main thread is then inside Thread.start(), not waiting for the jobs yet.
    def first():
        os.kill(os.getpid(), signal.SIGTERM)
        while not run_batch.stopping():
            time.sleep(0.01)
        raise run_batch.Interrupted

    t0 = time.time()
    assert run_batch.run_workers([first] + [lambda: None] * 50) is False
    assert time.time() - t0 < 5 and _handlers() == default_signals


def test_a_second_ctrl_c_does_not_leave_runs_behind(fresh_stop, default_signals, monkeypatch):
    procs, started = [], threading.Event()
    stop_all = run_batch.stop_all

    def impatient_stop_all():
        os.kill(os.getpid(), signal.SIGINT)  # Ctrl-C again, while the runs are being stopped
        stop_all()

    def job():
        procs.append(_sleeper())
        started.set()
        run_batch._wait(procs[0], 0)
        raise run_batch.Interrupted

    def ctrl_c():
        started.wait()
        os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(run_batch, "stop_all", impatient_stop_all)
    interrupter = threading.Thread(target=ctrl_c)
    interrupter.start()
    assert run_batch.run_workers([job]) is False
    interrupter.join()
    assert _group_gone(procs[0].pid)


@each_signal
def test_a_signal_the_caller_ignores_stays_ignored(fresh_stop, default_signals, sig):
    # under nohup, or as a background job, the driver is meant to go on
    signal.signal(sig, signal.SIG_IGN)
    seen = []
    assert run_batch.run_workers([lambda: seen.append(signal.getsignal(sig))]) is True
    assert seen == [signal.SIG_IGN] and signal.getsignal(sig) is signal.SIG_IGN


def test_run_workers_reports_a_job_error(fresh_stop):
    def broken():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_batch.run_workers([broken, lambda: None])
    assert run_batch.run_workers([lambda: None]) is True


def _status_row(case, status="PASS", **kw):
    row = {"repo": case.repo, "op": case.op, "op_file": case.op_file, "run_name": case.run_name, "gpu": "3",
               "status": status, "return_code": "0", "elapsed_ms": "41000", "rows_total": "1",
               "rows_success": "1", "notes": "", "out_dir": ""}
    row.update(kw)
    return row


def _finished(batch_dir, case, log="1 passed in 1.0s\n"):
    out = batch_dir / case.repo / case.run_name
    out.mkdir(parents=True)
    (out / "run.log").write_text(log)
    (out / ".complete").write_text("PASS\n")
    return out


def test_resume_keeps_the_row_of_a_finished_run(tmp_path, monkeypatch):
    # resuming on other GPUs must not rewrite where and how long a finished run ran
    case = run_batch.Case("main", "abs", "abs", "abs")
    _finished(tmp_path, case)
    monkeypatch.setattr(run_batch, "_spawn", lambda *a: pytest.fail("a finished op was rerun"))
    args = argparse.Namespace(resume=True)
    before = _status_row(case, notes="dtype_fallback;retry_rc=1->0", out_dir="/moved/away")
    row = run_batch.run_case(case, tmp_path, "0", args, before)
    assert (row["gpu"], row["elapsed_ms"]) == ("3", "41000")
    assert row["notes"] == "resumed;dtype_fallback;retry_rc=1->0"
    assert row["out_dir"] == str(tmp_path / "main" / "abs")  # the batch dir may have moved
    # resumed twice: the note is not repeated
    assert run_batch.run_case(case, tmp_path, "0", args, row)["notes"] == row["notes"]
    # no row to go by (a hand-made batch dir): classified from the log
    row = run_batch.run_case(case, tmp_path, "0", args, None)
    assert (row["gpu"], row["elapsed_ms"], row["notes"]) == ("0", "0", "resumed")


def test_status_rows_describe_the_batch_dir_not_the_invocation(tmp_path):
    a, b, c, d = (run_batch.Case("main", op, op, op) for op in "abcd")
    for case in (a, c):
        _finished(tmp_path, case)
    previous = {x.key: _status_row(x) for x in (a, b, c)}
    previous[b.key]["status"] = "FAIL"
    results = {a.key: _status_row(a, elapsed_ms="5")}
    # selected: a (rerun now), b (failed before, not reached this time), d (not reached);
    # c is not selected and keeps its row
    rows = run_batch.status_rows([a, b, d], results, previous, tmp_path)
    assert [(r["op"], r["status"], r["elapsed_ms"]) for r in rows] == [
        ("a", "PASS", "5"), ("b", "FAIL", "41000"), ("c", "PASS", "41000")]
    # a's run was started over and cut short: its old PASS row describes a run that is
    # gone, while b's FAIL row still says what is known about b
    (tmp_path / "main" / "a" / ".complete").unlink()
    rows = run_batch.status_rows([a, b, d], {}, previous, tmp_path)
    assert [r["op"] for r in rows] == ["b", "c"]


def test_parse_env():
    assert run_batch.parse_env(["A=1", "B=x=y"]) == {"A": "1", "B": "x=y"}
    with pytest.raises(SystemExit):
        run_batch.parse_env(["novalue"])


def test_replay_dir(tmp_path):
    case = run_batch.Case("vllm", "abs", "abs", "abs")
    args = argparse.Namespace(replay_root=tmp_path)
    assert run_batch.replay_dir(case, args) == tmp_path / "vllm" / "abs"
    (tmp_path / "run.log").write_text("")
    assert run_batch.replay_dir(case, args) == tmp_path  # a single-op record
    assert run_batch.replay_dir(case, argparse.Namespace(replay_root=None)) is None


def test_mthreads_common_excludes_skipped_and_dismissed_ops(tmp_path):
    inv = run_batch.load_inventory()
    keys = {c.key for c in run_batch.resolve_selection(
        _args(tmp_path, op_list=["mthreads-common"]), inv)}
    # every case skips on MTT (other-vendor/device gates, missing optional modules)
    for key in (
            "main:act_quant_perf@act_quant",
            "main:cudnn_rnn_benchmark@cudnn_rnn",
            "main:embedding_dense_backward@embedding_dense_backward",
            "main:dswiglu@dswiglu",
            "vllm:megapreattention_ppu@megapreattention"):
        assert key not in keys
    # MTT stack limits are dismissed with vendor=mthreads and stay out of mthreads-common
    for key in (
            "vllm:flash_mla_sparse_fwd_w8a8@flash_mla_sparse_fwd_w8a8",
            "vllm:gdn_w8a16@gdn_w8a16",
            "vllm:kda_recoverssm_verify@kda_recoverssm_verify",
            "vllm:mamba_mixer2@mamba_mixer2",
            "vllm:mamba_mixer2_032@mamba_mixer2",
            "vllm:perf_fp8_einsum_gems_vs_vllm@fp8_einsum",
            "vllm:quantize_and_insert_k_cache@quantize_and_insert_k_cache",
            "vllm:run_kda_projection_overlap@run_kda_projection_overlap"):
        assert key not in keys
    # partial skip and fixed MTT failures remain measurable
    for key in (
            "main:perf_mode@mode",
            "main:lcm@lcm",
            "main:nested_tensor_size@nested_tensor_size",
            "vllm:indexer_k_quant_and_cache_benchmark@indexer_k_quant_and_cache",
            "vllm:fp8_fp4_paged_mqa_logits@fp8_fp4_paged_mqa_logits",
            "vllm:perf_w8a8_block_fp8_matmul_deepgemm@blas_perf_parallel"):
        assert key in keys


def test_ppu_common_excludes_skipped_and_dismissed_ops(tmp_path):
    inv = run_batch.load_inventory()
    keys = {c.key for c in run_batch.resolve_selection(
        _args(tmp_path, op_list=["ppu-common"]), inv)}
    # every case skips on PPU (other-vendor gates, missing optional modules/vLLM entries)
    for key in (
            "main:hygon_fp32_flash_attention_forward@flash_attention_forward",
            "main:layernorm@layer_norm",
            "main:mm_w8a8_int8_thead@mm_w8a8_int8",
            "vllm:chunk_kda_fwd_with_cumulative_g@chunk_kda",
            "vllm:chunk_kda_fwd_with_cumulative_g@chunk_kda_fwd_with_cumulative_g",
            "vllm:perf_fused_norm_rope_metax@fused_norm_rope_metax",
            "vllm:perf_try_low_latency_gemm_thead_vs_h100@try_low_latency_gemm"):
        assert key not in keys
    # PPU stack limits are dismissed with vendor=thead and stay out of ppu-common
    for key in (
            "main:flatten_dense_tensors_perf@flatten_dense_tensors",
            "main:gru@gru",
            "main:linalg_eig@linalg_eig",
            "vllm:perf_bmm_w8a8_int8@bmm_w8a8"):
        assert key not in keys
    # partial skip and fixed PPU failures remain measurable
    for key in (
            "main:std_mean@std_mean",
            "main:nested_from_padded_and_nested_example@nested_from_padded_and_nested_example",
            "main:upsample_bilinear2d_aa_backward@upsample_bilinear2d_aa_backward",
            "main:linalg_cholesky@linalg_cholesky",
            "main:mv_backward@mv"):
        assert key in keys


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
