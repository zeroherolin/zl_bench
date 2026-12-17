from zl_bench.tools import ir_gate

TTGIR = """\
#loc = loc("k.py":1:0)
module {
  %0 = arith.constant 1 : i32 loc(#loc1)
  %1 = arith.addi %0, %0 : i32 loc(#loc2)
}
"""


def test_normalize_ignores_loc_ssa_names_and_order():
    renamed = TTGIR.replace("%0", "%a").replace("%1", "%b").replace("loc(#loc2)", "loc(#loc9)")
    lines = TTGIR.splitlines()
    reordered = "\n".join(lines[:2] + [lines[3], lines[2]] + lines[4:])
    assert ir_gate._normalize(TTGIR, exact=False) == ir_gate._normalize(renamed, exact=False)
    assert ir_gate._normalize(TTGIR, exact=False) == ir_gate._normalize(reordered, exact=False)
    assert ir_gate._normalize(TTGIR, exact=True) != ir_gate._normalize(renamed, exact=True)
    changed = TTGIR.replace("arith.addi", "arith.muli")
    assert ir_gate._normalize(TTGIR, exact=False) != ir_gate._normalize(changed, exact=False)


def _run_dir(root, kernels):
    """A run dir with ttir/<hash>/<kernel>.{ttir,json} and a matching index.tsv."""
    rows = ["shape\tkernel\tfile\tlaunches\tsweep_launches\tnum_warps\tnum_stages\t"
            "constexprs\tcache_hash"]
    for h, kernel, launches in kernels:
        d = root / "ttir" / h
        d.mkdir(parents=True)
        (d / f"{kernel}.ttir").write_text("module {}")
        (d / f"{kernel}.json").write_text("{}")
        rows.append(f"4x4\t{kernel}\tw4s3.ttgir\t{launches}\t0\t4\t3\t{{}}\t{h}")
    (root / "ir").mkdir()
    (root / "ir" / "index.tsv").write_text("\n".join(rows) + "\n")
    return root


def test_collect_dedups_by_cache_hash_and_labels_batch_ops(tmp_path):
    batch = tmp_path / "batch"
    (batch / "main").mkdir(parents=True)
    _run_dir(batch / "main" / "abs", [("H1", "abs_kernel", 2), ("H2", "fill_kernel", 1)])
    _run_dir(batch / "main" / "neg", [("H2", "fill_kernel", 1)])
    (batch / "ops_status.csv").write_text(
        "repo,op,op_file,run_name\nmain,abs,abs,abs\nmain,neg,neg,neg\n")
    items = ir_gate.collect([batch])
    assert sorted(v.ttir.parent.name for v in items) == ["H1", "H2"]
    assert {v.label for v in items} == {"main:abs@abs"}
    assert all(v.recorded and v.recorded.name == "w4s3.ttgir" for v in items)


def test_a_single_op_record_is_labelled_by_its_spec(tmp_path):
    # changed_ops.txt and all_ops.txt are --ops-file input: the op, not the dir name
    run = _run_dir(tmp_path / "softmax_20261110-120000", [("H1", "softmax_kernel", 1)])
    assert ir_gate.run_dirs([run])[0].label == "softmax_20261110-120000"  # a record without the line
    log = ">>> op=softmax  mode=record  USE_FLAGTUNE=0\n>>> spec=vllm:softmax@FLA/softmax\n>>> out=x\n"
    (run / "run.log").write_text(log)
    (rd,) = ir_gate.run_dirs([run])
    assert (rd.label, rd.run) == ("vllm:softmax@FLA/softmax", "")


def test_collect_single_run_dir(tmp_path):
    run = _run_dir(tmp_path / "softmax_run", [("H1", "softmax_kernel", 1)])
    (item,) = ir_gate.collect([run])
    assert item.label == "softmax_run"
    assert item.recorded is not None and item.recorded.name == "w4s3.ttgir"


def _digest(ir="t1", norm="n1", binary="c1", shared=0, stages=("ttgir", "llir", "ptx", "cubin")):
    digests = {s: f"{s}-{ir}" for s in stages}
    digests[stages[-1]] = binary
    out = {"ir": ir, "ir_norm": norm, "ops": {}, "stages": list(stages),
           "digests": digests, "binary": binary, "main_ir": stages[0],
           "meta": {"shared": shared, "num_warps": 4}}
    return out


def test_compare_finds_the_first_differing_stage():
    base = _digest()
    assert ir_gate.compare(base, _digest(), "binary") == ("0", "-", "same")
    # same main IR, different binary: only the binary gate sees it
    assert ir_gate.compare(base, _digest(binary="c2"), "binary") == ("1", "cubin", "same")
    assert ir_gate.compare(base, _digest(binary="c2"), "ir") == ("0", "-", "same")
    # a reordered main IR that ends in the same binary measures the same: a control
    assert ir_gate.compare(base, _digest(ir="t2"), "binary") == ("0", "(ttgir)", "order")
    assert ir_gate.compare(base, _digest(ir="t2"), "ir") == ("1", "ttgir", "order")
    other = _digest(ir="t2", norm="n2", binary="c2")
    assert ir_gate.compare(base, other, "binary") == ("1", "ttgir", "changed")
    assert ir_gate.compare(base, _digest(shared=1024), "binary") == ("1", "meta", "same")
    assert ir_gate.compare(base, _digest(ir="t2", shared=1024), "binary") == ("1", "ttgir", "order")
    assert ir_gate.compare(base, None, "binary") == ("?", "error", "?")


def test_compare_works_for_any_backend_stage_names():
    stages = ("ttadapter", "mlirbc", "bcmlir", "npubin")
    base = _digest(stages=stages)
    assert ir_gate.compare(base, _digest(stages=stages), "binary") == ("0", "-", "same")
    assert ir_gate.compare(base, _digest(stages=stages, binary="c2"), "binary") == (
        "1", "npubin", "same")
    assert ir_gate.compare(base, _digest(stages=stages, ir="t2"), "ir") == (
        "1", "ttadapter", "order")


def _row(kernels, row="0"):
    return {"op_name": "mm", "dtype": "torch.float16", "row": row, "shape": "4x4", "kernels": kernels}


def test_judge_rows():
    status = {"H0": ("0", "-", "same"), "H1": ("1", "cubin", "same"), "HX": ("?", "error", "?")}
    rows = [_row("H0"), _row("H0,H1", "1"), _row("H0,HX", "2"), _row("?", "3"), _row("H0,NEW", "4")]
    judged = ir_gate.judge_rows(rows, status, {"H0", "H1", "HX"})
    assert [(flag, which) for _, flag, which in judged] == [
        ("0", ""), ("1", "H1"), ("?", "HX"), ("?", ""), ("?", "NEW")]


def test_a_row_without_kernels_is_cleared_only_if_no_variant_is_unaccounted_for():
    status = {"H0": ("0", "-", "same"), "H1": ("1", "cubin", "same")}
    rows = [_row("H0"), _row("", "1")]
    # every variant the run used is in some row: the empty row launches no kernel
    assert [f for _, f, _ in ir_gate.judge_rows(rows, status, {"H0"})] == ["0", "0"]
    # the run used a variant no row claims (H1, changed): the empty row may have run it
    assert [f for _, f, _ in ir_gate.judge_rows(rows, status, {"H0", "H1"})] == ["0", "?"]


def test_a_cut_off_line_of_rows_tsv_does_not_break_the_gate(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "rows.tsv").write_text(
        "op_name\tdtype\trow\tshape\tkernels\nmm\ttorch.float16\t0\t4x4\tH0\nmm\ttorch.fl")
    rows = ir_gate.read_rows(run)
    assert len(rows) == 2
    judged = ir_gate.judge_rows(rows, {"H0": ("0", "-", "same")}, {"H0"})
    assert [(r["row"], flag) for r, flag, _ in judged] == [("0", "0")]


def test_run_dirs_and_rows(tmp_path):
    batch = tmp_path / "batch"
    run = _run_dir(batch / "main" / "abs", [("H1", "abs_kernel", 2)])
    (batch / "ops_status.csv").write_text("repo,op,op_file,run_name\nmain,abs,abs,abs\n")
    (run / "rows.tsv").write_text("op_name\tdtype\trow\tshape\tkernels\nabs\ttorch.float16\t0\t4x4\tH1\n")
    (rd,) = ir_gate.run_dirs([batch])
    assert (rd.label, rd.run) == ("main:abs@abs", "main/abs")
    assert ir_gate.run_hashes(rd.path) == {"H1"}
    assert ir_gate.read_rows(rd.path)[0]["kernels"] == "H1"
    assert ir_gate.read_rows(tmp_path) is None


def test_option_drift():
    # The record was made by a build without the pipeline_* options; the new build has
    # them. An operator library may set them where they exist, so the new side may
    # launch variants the record does not hold.
    old = {"options": ["num_stages", "num_warps"], "unrecorded_options": []}
    new = {"options": ["num_stages", "num_warps", "pipeline_merge_loads"],
               "unrecorded_options": ["pipeline_merge_loads"]}
    assert ir_gate.option_drift([old, old], [new, None]) == ["pipeline_merge_loads"]
    assert ir_gate.option_drift([old], [old]) == []
    # both builds have the option but the record was made without it
    assert ir_gate.option_drift([new], [new]) == ["pipeline_merge_loads"]
    # recorded with the newer build: nothing unrecorded, but the older side lacks it
    recorded_new = dict(new, unrecorded_options=[])
    assert ir_gate.option_drift([old], [recorded_new]) == ["pipeline_merge_loads"]
    # no --base (the recorded main IR is the baseline) and failed compiles are no evidence
    assert ir_gate.option_drift([], [recorded_new]) == []
    assert ir_gate.option_drift([None], [None]) == []


def test_op_counts_and_diff():
    base = ir_gate.op_counts(TTGIR)
    assert base == {"arith.constant": 1, "arith.addi": 1}
    new = ir_gate.op_counts(TTGIR.replace("%1 = arith.addi %0, %0", '%1:2 = "tt.foo.bar"(%0)')
                            + "  ttg.local_load %0 : i32\n  ttg.local_load %1 : i32\n")
    assert new["tt.foo.bar"] == 1 and new["ttg.local_load"] == 2
    diff = ir_gate.op_diff({"ops": base}, {"ops": new})
    assert diff == "ttg.local_load:+2 arith.addi:-1 tt.foo.bar:+1"
    assert ir_gate.op_diff(None, {"ops": new}) == ""


def test_compile_one_follows_the_backend_stage_pipeline(tmp_path, monkeypatch):
    import json
    import sys
    import types

    class Options:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class FakeBackend:
        def parse_options(self, opts):
            values = {"num_warps": 4, "num_stages": 3}
            values.update(opts)
            return Options(**values)

        def add_stages(self, stages, options, language):
            if self.target == "simt":
                stages["ttir"] = lambda m, md: m
                stages["npubin"] = lambda m, md: b"simt-binary"
                return
            stages["ttir"] = lambda m, md: m
            stages["ttadapter"] = lambda m, md: f"module {{ ttadapter w{md['num_warps']} }}"
            stages["mlirbc"] = lambda m, md: b"bc"
            stages["bcmlir"] = lambda m, md: "module { bcmlir }"
            stages["npubin"] = lambda m, md: b"npubin"

        def get_codegen_implementation(self, options):
            return {}

        def get_module_map(self):
            return {}

        def make_ir(self, src, options, codegen, module_map, context):
            return "module { ttir }"

    class GPUTarget:
        def __init__(self, backend, arch, warp_size):
            self.backend, self.arch, self.warp_size = backend, arch, warp_size

    class IRSource:
        ext = "ttir"
        language = "triton"

        def __init__(self, path, context, backend):
            self.path = path

    def make_backend(target):
        backend = FakeBackend()
        backend.target = target.backend
        return backend

    triton = types.ModuleType("triton")
    c_mod = types.ModuleType("triton._C")
    libtriton = types.ModuleType("triton._C.libtriton")
    libtriton.ir = types.SimpleNamespace(context=lambda: "ctx")
    backends = types.ModuleType("triton.backends")
    backends_compiler = types.ModuleType("triton.backends.compiler")
    backends_compiler.GPUTarget = GPUTarget
    compiler = types.ModuleType("triton.compiler")
    compiler_compiler = types.ModuleType("triton.compiler.compiler")
    compiler_compiler.IRSource = IRSource
    compiler_compiler.make_backend = make_backend
    triton._C = c_mod
    triton.backends = backends
    triton.compiler = compiler
    c_mod.libtriton = libtriton
    backends.compiler = backends_compiler
    compiler.compiler = compiler_compiler
    for name, mod in {
        "triton": triton, "triton._C": c_mod, "triton._C.libtriton": libtriton,
        "triton.backends": backends, "triton.backends.compiler": backends_compiler,
        "triton.compiler": compiler, "triton.compiler.compiler": compiler_compiler,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    def record(target_backend, arch):
        folder = tmp_path / target_backend
        folder.mkdir()
        ttir = folder / "k.ttir"
        ttir.write_text("module {}")
        ttir.with_suffix(".json").write_text(json.dumps({
            "target": {"backend": target_backend, "arch": arch, "warp_size": 1},
            "num_warps": 4, "num_stages": 2, "hash": target_backend}))
        return ttir

    ttir = record("npu", "Ascend910B")
    dest = tmp_path / "out" / "npu"
    assert ir_gate._compile_one(str(ttir), str(dest), "binary") is None
    digest = json.loads((tmp_path / "out" / "npu.digest.json").read_text())
    assert digest["stages"] == ["ttadapter", "mlirbc", "bcmlir", "npubin"]
    assert digest["main_ir"] == "ttadapter" and digest["binary"] == ir_gate._digest(b"npubin")
    assert (tmp_path / "out" / "npu.ttadapter").read_text() == "module { ttadapter w4 }"

    dest_ir = tmp_path / "out" / "npu_ir"
    assert ir_gate._compile_one(str(ttir), str(dest_ir), "ir") is None
    digest_ir = json.loads((tmp_path / "out" / "npu_ir.digest.json").read_text())
    assert digest_ir["stages"] == ["ttadapter"] and "binary" not in digest_ir
    assert digest_ir["main_ir"] == "ttadapter"

    # A backend that lowers straight to its binary has only ttir as readable IR.
    simt = record("simt", "x")
    dest_simt = tmp_path / "out" / "simt_ir"
    assert ir_gate._compile_one(str(simt), str(dest_simt), "ir") is None
    digest_simt = json.loads((tmp_path / "out" / "simt_ir.digest.json").read_text())
    assert digest_simt["stages"] == [] and digest_simt["main_ir"] == "ttir"
    assert (tmp_path / "out" / "simt_ir.ttir").is_file()
    assert ir_gate._compile_one(str(simt), str(tmp_path / "out" / "simt_bin"), "binary") is None
    digest_simt_bin = json.loads((tmp_path / "out" / "simt_bin.digest.json").read_text())
    assert digest_simt_bin["stages"] == ["npubin"] and digest_simt_bin["main_ir"] == "ttir"
    assert digest_simt_bin["binary"] == ir_gate._digest(b"simt-binary")
