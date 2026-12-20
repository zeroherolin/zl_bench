import shape_override as plugin


class FakeBenchmark:
    def __init__(self, op_name, shapes):
        self.op_name, self._shapes = op_name, shapes

    def init_user_config(self):
        self.shapes = list(self._shapes)  # what a hardcoded set_shapes() leaves behind


def _patched(monkeypatch, entries):
    monkeypatch.setattr(plugin, "_entries", entries)

    class Bench(FakeBenchmark):
        pass

    plugin._patch_init_user_config(Bench)
    return Bench


def test_yaml_shapes_override_hardcoded(monkeypatch):
    Bench = _patched(monkeypatch, {"moe": {"shapes": [[1, 2, 3]], "shape_desc": "M, N, K"}})
    b = Bench("moe", [(9, 9, 9), (8, 8, 8)])
    b.init_user_config()
    assert b.shapes == [(1, 2, 3)]
    assert b.shape_desc == "M, N, K"


def test_ops_without_entry_keep_their_shapes(monkeypatch):
    Bench = _patched(monkeypatch, {"other": {"shapes": [[1]]}})
    b = Bench("moe", [(9, 9, 9)])
    b.init_user_config()
    assert b.shapes == [(9, 9, 9)]


def test_arity_normalization_is_preserved(monkeypatch):
    Bench = _patched(monkeypatch, {"mm": {"shapes": [[2, 64, 64, 64]]}})
    b = Bench("mm", [(64, 64, 64)])  # subclass normalized (B, M, N, K) -> (M, N, K)
    b.init_user_config()
    assert b.shapes == [(64, 64, 64)]


def test_backward_shape_cap_is_preserved(monkeypatch):
    # upstream set_shapes() drops backward shapes over MAX_BACKWARD_ELEMENTS;
    # putting the yaml shapes back must keep that budget.
    class Backward(FakeBenchmark):
        is_backward = True
        MAX_BACKWARD_ELEMENTS = 4

    monkeypatch.setattr(plugin, "_entries", {"op": {"shapes": [[2, 2], [3, 3]]}})
    b = Backward("op", [(9, 9)])
    b.shapes = [(9, 9)]
    plugin._apply_entry(b)
    assert b.shapes == [(2, 2)]
    # if none fit, upstream keeps the list rather than measuring nothing
    monkeypatch.setattr(plugin, "_entries", {"op": {"shapes": [[9, 9]]}})
    plugin._apply_entry(b)
    assert b.shapes == [(9, 9)]


def test_layernorm_class_entry_wins_over_shared_op_name(monkeypatch):
    # MetaX's test_layernorm shares op_name layer_norm with the generic
    # benchmark but reads (input_shape, normalized_shape, eps) from the class key.
    entries = {
        "layer_norm": {"shapes": [[20, 6, 65536]]},
        "LayernormBenchmark": {"shapes": [[[1, 40999], [40999], "1e-05"]]},
    }
    monkeypatch.setattr(plugin, "_entries", entries)

    class LayernormBenchmark(FakeBenchmark):
        pass

    b = LayernormBenchmark("layer_norm", [(20, 6, 65536)])
    b.shapes = [(20, 6, 65536)]
    plugin._apply_entry(b)
    assert b.shapes == [([1, 40999], [40999], "1e-05")]
    source, problem = plugin._shape_source(
        "layer_norm", LayernormBenchmark, [plugin._freeze(s) for s in b.shapes], "")
    assert "class key 'LayernormBenchmark'" in source and problem is None


def test_standard_input_fn_signature():
    assert plugin._takes_shape_dtype_device(lambda shape, dtype, device: None)
    assert not plugin._takes_shape_dtype_device(lambda b, m, n, k, dtype, device, t: None)
    assert not plugin._takes_shape_dtype_device(None)


def _report(monkeypatch, capsys, entries, run, test_name=""):
    """The end-of-session report for a shape file. run(Base) configures the benchmarks
    of the session; Base stands for upstream's Benchmark, patched like it."""
    monkeypatch.setattr(plugin, "_entries", entries)
    monkeypatch.setattr(plugin, "_benches", [])
    monkeypatch.setattr(plugin, "_own_inputs", set())
    monkeypatch.setenv("FLAGGEMS_PERF_CURRENT_OP", test_name)

    class Benchmark(FakeBenchmark):
        pass

    plugin._patch_init_user_config(Benchmark)
    run(Benchmark)
    plugin.pytest_sessionfinish(None, 0)
    return capsys.readouterr().err


def _hardcoded(op_name, shapes):
    """Configure one benchmark whose set_shapes() hardcodes `shapes`."""
    return lambda Base: Base(op_name, shapes).init_user_config()


ONE = {"shapes": [[1, 2]]}


def test_renamed_key_is_reported(monkeypatch, capsys):
    # a curated set still carries the op's old name: no entry applies, own shapes ran
    err = _report(monkeypatch, capsys, {"grouped_topk_old": ONE}, _hardcoded("grouped_topk", [(9, 9)]))
    assert "SHAPE_KEYS_UNUSED grouped_topk has no entry" in err


def test_matching_key_is_silent_and_named(monkeypatch, capsys):
    err = _report(monkeypatch, capsys, {"grouped_topk": ONE}, _hardcoded("grouped_topk", [(9, 9)]))
    assert "SHAPE_KEYS_UNUSED" not in err
    assert "shapes of grouped_topk: 1 of the 1 of key 'grouped_topk'" in err


def test_class_key_fallback_is_not_a_problem(monkeypatch, capsys):
    # upstream's fallback chain: most ops of a whole-suite set have no entry of their own
    entries = {"Benchmark": {"shapes": [[4096, 4096]]}, "softmax": ONE}
    err = _report(monkeypatch, capsys, entries, _hardcoded("concat", [(4096, 4096)]))
    assert "SHAPE_KEYS_UNUSED" not in err
    assert "shapes of concat: 1 of the 1 of class key 'Benchmark'" in err
    # a benchmark that hardcodes its shapes does not read the class key either; the log
    # says so, without flagging every such op
    err = _report(monkeypatch, capsys, entries, _hardcoded("pool", [(2, 3, 8), (4, 16, 16)]))
    assert "SHAPE_KEYS_UNUSED" not in err
    assert "shapes of pool: its own 2 (class key 'Benchmark' not used)" in err


def test_key_on_the_test_name_instead_of_the_op_name_is_reported(monkeypatch, capsys):
    # FlagGems-vllm's test_fused_marlin_moe_w4a16_mxfp4 uses the op_name
    # fused_marlin_moe_w4a16: the entry under the test's name drives nothing
    entries = {"Benchmark": ONE, "fused_marlin_moe_w4a16_mxfp4": ONE}
    run = _hardcoded("fused_marlin_moe_w4a16", [(1, 8, 4096), (16, 8, 4096)])
    err = _report(monkeypatch, capsys, entries, run, test_name="fused_marlin_moe_w4a16_mxfp4")
    assert "SHAPE_KEYS_UNUSED fused_marlin_moe_w4a16 has no entry" in err
    assert "'fused_marlin_moe_w4a16_mxfp4' is the name of the test" in err
    # with its own entry the same benchmark is fine
    entries["fused_marlin_moe_w4a16"] = ONE
    assert "SHAPE_KEYS_UNUSED" not in _report(monkeypatch, capsys, entries, run,
                                              test_name="fused_marlin_moe_w4a16_mxfp4")


def _own_init(cls):
    """Wrap the class's own init_user_config the way pytest_collection_finish does."""
    own = cls.__dict__["init_user_config"]
    cls.init_user_config = plugin._configured(own, plugin._only_assigns_shapes(own))
    return cls


def test_an_init_user_config_that_hardcodes_shapes_gets_the_entry(monkeypatch, capsys):
    seen = []

    def run(Base):
        class Replacing(Base):  # adaptive_max_pool3d: reads the file, then sets its own list
            def init_user_config(self):
                super().init_user_config()
                self.shapes = [(7, 7), (8, 8)]

        class Alone(Base):  # beam_search_score: never calls Benchmark.init_user_config
            def init_user_config(self):
                self.shapes = [(3, 3)]

        _own_init(Replacing)
        _own_init(Alone)
        for cls, name in ((Replacing, "pool3d"), (Alone, "beam"), (Alone, "other")):
            bench = cls(name, [(9, 9)])
            bench.init_user_config()
            seen.append(bench.shapes)

    err = _report(monkeypatch, capsys, {"pool3d": ONE, "beam": ONE}, run)
    assert seen == [[(1, 2)], [(1, 2)], [(3, 3)]]  # an op without an entry keeps its own
    assert "SHAPE_KEYS_UNUSED other has no entry" in err and err.count("has no entry") == 1
    assert "shapes of pool3d: 1 of the 1 of key 'pool3d'" in err


def test_an_entry_the_benchmark_rejects_is_reported(monkeypatch, capsys):
    def run(Base):
        class Validating(Base):  # the chunk_* family: falls back to its defaults
            def init_user_config(self):
                super().init_user_config()
                if any(s[0] > 4 for s in self.shapes):
                    self.shapes = [(1, 1), (2, 2)]

        _own_init(Validating)("gdn", [(9, 9)]).init_user_config()

    err = _report(monkeypatch, capsys, {"gdn": {"shapes": [[8, 8]]}}, run)
    assert "SHAPE_KEYS_UNUSED gdn has an entry, but the benchmark replaced it" in err
    assert "shapes of gdn: its own 2 (key 'gdn' not used)" in err


def test_an_entry_the_benchmark_filters_is_fine(monkeypatch, capsys):
    def run(Base):
        class Filtering(Base):  # cat, isin: drop the shapes that would not fit in memory
            def init_user_config(self):
                super().init_user_config()
                self.shapes = [s for s in self.shapes if s[0] < 100]

        _own_init(Filtering)("cat", [(9, 9)]).init_user_config()

    err = _report(monkeypatch, capsys, {"cat": {"shapes": [[1, 2], [512, 2]]}}, run)
    assert "SHAPE_KEYS_UNUSED" not in err and "shapes of cat: 1 of the 2 of key 'cat'" in err


def test_only_assigns_shapes():
    class B:
        def hardcodes(self):
            self.mode = 1
            self.shapes = [(1,)]

        def filters(self):
            self.shapes = [s for s in self.shapes if s]

        def validates(self):
            if self.shapes == []:
                self.shapes = [(1,)]

        def iterates(self):
            for s in self.shapes:
                print(s)

        def elsewhere(self):
            self.mode = 1

    assert plugin._only_assigns_shapes(B.hardcodes)
    for name in ("filters", "validates", "iterates", "elsewhere"):
        assert not plugin._only_assigns_shapes(getattr(B, name)), name
    assert not plugin._only_assigns_shapes(len)  # no source: left alone


def test_inputs_built_without_reading_shapes_are_reported(monkeypatch, capsys):
    def run(Base):
        class Own(Base):
            device, input_fn = "cpu", None  # no standard input_fn to redirect through

            def get_input_iter(self, dtype):
                yield "an input from a hardcoded list"

        Own.get_input_iter = plugin._yaml_input_iter(Own.__dict__["get_input_iter"])
        bench = Own("conv_pad", [(9, 9)])
        bench.init_user_config()
        assert list(bench.get_input_iter(None)) == ["an input from a hardcoded list"]

    err = _report(monkeypatch, capsys, {"conv_pad": ONE}, run)
    assert "SHAPE_KEYS_UNUSED conv_pad has an entry, but its get_input_iter builds inputs" in err


def test_arity_normalization_is_not_reported(monkeypatch, capsys):
    entries = {"mm": {"shapes": [[2, 64, 64, 64]]}}
    err = _report(monkeypatch, capsys, entries, _hardcoded("mm", [(64, 64, 64)]))
    assert "SHAPE_KEYS_UNUSED" not in err and "derived from key 'mm' (other arity)" in err


def test_shapes_that_are_not_plain_tuples_do_not_break_the_report(monkeypatch, capsys):
    class Param:  # an unhashable stand-in for the TestParam dataclasses some benchmarks keep
        __hash__ = None

        def __repr__(self):
            return "Param(1)"

    err = _report(monkeypatch, capsys, {"Benchmark": ONE}, _hardcoded("sparse", [Param(), [[1, 2], [3]]]))
    assert "shapes of sparse: its own 2 (class key 'Benchmark' not used)" in err


def test_scalar_shapes_are_compared_the_way_upstream_reads_them(monkeypatch, capsys):
    # `shapes: [1024, 4096]` reaches the benchmark as (1024,), (4096,)
    err = _report(monkeypatch, capsys, {"vec": {"shapes": [1024, 4096]}}, _hardcoded("vec", [(9,)]))
    assert "SHAPE_KEYS_UNUSED" not in err and "shapes of vec: 2 of the 2 of key 'vec'" in err


def test_no_shape_file_is_silent(monkeypatch, capsys):
    assert _report(monkeypatch, capsys, {}, _hardcoded("mm", [(9, 9)])) == ""


def test_incompatible_class_entry_wins_over_op_entry(monkeypatch):
    # Same op_name, different shape schemas: MetaX's linear policy benchmark takes
    # (m, n, k, bias-flag) while Blas' linear takes (B, M, N, K). The class entry
    # carries the benchmark's own schema and must win over the shared op key.
    entries = {
        "linear": {"shapes": [[2, 384, 384, 384]]},
        "MetaXLinearPolicyBenchmark": {"shapes": [[1, 3072, 1024, False]]},
        "LinearBenchmark": {"shapes": [[4, 1, 1024, 4096]]},
    }
    monkeypatch.setattr(plugin, "_entries", entries)

    class MetaXLinearPolicyBenchmark(FakeBenchmark):
        pass

    b = MetaXLinearPolicyBenchmark("linear", [(9, 9, 9, 9)])
    b.shapes = [(9, 9, 9, 9)]
    plugin._apply_entry(b)
    assert b.shapes == [(1, 3072, 1024, False)]
    source, problem = plugin._shape_source(
        "linear", MetaXLinearPolicyBenchmark, [plugin._freeze(s) for s in b.shapes], "")
    assert "class key 'MetaXLinearPolicyBenchmark'" in source and problem is None

    # A compatible class entry (same schema, e.g. LinearBenchmark) still defers to
    # the shared op_name entry, which holds the op's full shape set.
    class LinearBenchmark(FakeBenchmark):
        pass

    b2 = LinearBenchmark("linear", [(9, 9, 9, 9)])
    b2.shapes = [(9, 9, 9, 9)]
    plugin._apply_entry(b2)
    assert b2.shapes == [(2, 384, 384, 384)]


def test_complex_backward_shapes_do_not_break_the_budget(monkeypatch):
    # Config-style shapes contain nested lists/strings/None; math.prod raises
    # TypeError on them. The plugin must keep them instead of crashing.
    entries = {"op": {"shapes": [[[2, 9, 4], [4, 4], [3, 3]], [8, 8], "cfg"]}}
    monkeypatch.setattr(plugin, "_entries", entries)

    class Backward(FakeBenchmark):
        is_backward = True
        MAX_BACKWARD_ELEMENTS = 100

    b = Backward("op", [(9, 9)])
    b.shapes = [([2, 9, 4], [4, 4], [3, 3]), (8, 8), "cfg"]
    plugin._apply_entry(b)
    assert b.shapes == [([2, 9, 4], [4, 4], [3, 3]), (8, 8), "cfg"]
    # numeric shapes over the budget are still dropped, as upstream does
    b.MAX_BACKWARD_ELEMENTS = 4
    monkeypatch.setattr(plugin, "_entries", {"op": {"shapes": [[2, 2], [9, 9]]}})
    plugin._apply_entry(b)
    assert b.shapes == [(2, 2)]


def test_base_set_shapes_backward_budget_tolerates_complex_shapes():
    class Base:
        is_backward = True
        MAX_BACKWARD_ELEMENTS = 4

        def set_shapes(self, shape_file_path=None):
            self.shapes = [([2, 9, 4], [4, 4]), (9, 9), (2, 2)]

    Base.set_shapes = staticmethod(Base.set_shapes)
    plugin._patch_base_set_shapes(Base)
    b = Base()
    b.set_shapes("x.yaml")
    assert b.shapes == [([2, 9, 4], [4, 4]), (2, 2)]


def test_op_entry_filters_shapes_to_benchmark_schema(monkeypatch):
    entries = {"op": {"shapes": [[1, 2, 3], [4, 5], "cfg"]}}
    monkeypatch.setattr(plugin, "_entries", entries)

    class Bench(FakeBenchmark):
        pass

    b = Bench("op", [(9, 9)])
    b.shapes = [(9, 9)]
    plugin._apply_entry(b)
    assert b.shapes == [(4, 5)]


def test_noop_set_shapes_keeps_shapes_assigned_by_the_test(monkeypatch):
    entries = {"op": {"shapes": [[1, 2, 3]]}}
    monkeypatch.setattr(plugin, "_entries", entries)

    class Bench(FakeBenchmark):
        def set_shapes(self, *args, **kwargs):
            pass

    b = Bench("op", [(9, 9)])
    b.shapes = [(7, 7)]
    plugin._apply_entry(b)
    assert b.shapes == [(7, 7)]


def test_per_case_benchmark_keeps_its_instance_shapes(monkeypatch):
    entries = {"mamba_mixer2": {"shapes": [["case_a"], ["case_b"]]}}
    monkeypatch.setattr(plugin, "_entries", entries)

    class MambaMixer2Benchmark(FakeBenchmark):
        pass

    b = MambaMixer2Benchmark("mamba_mixer2", [("case_b",)])
    b.shapes = [("case_b",)]
    plugin._apply_entry(b)
    assert b.shapes == [("case_b",)]


def test_local_contract_shape_file_redirect_preserves_default_shapes(monkeypatch, tmp_path):
    import types
    from pathlib import Path

    repo_bench = tmp_path / "benchmark"
    repo_bench.mkdir()
    (repo_bench / "core_shapes.yaml").write_text("rejection_sample:\n  shapes: []\n")
    import inspect

    def fake_getsource(cls):
        return str(repo_bench / "test_rejection.py")

    monkeypatch.setattr(inspect, "getsourcefile", fake_getsource)

    class RejectionSampleBenchmark(FakeBenchmark):
        DEFAULT = [(1, 0, 128, "bonus", False, False)]

        def set_shapes(self, shape_file=None):
            if shape_file and shape_file != str(repo_bench / "core_shapes.yaml"):
                raise ValueError("rejection_sample uses its explicit local contract matrix")
            self.shapes = list(self.DEFAULT)

    plugin._patch_local_contract_shape_file(RejectionSampleBenchmark)
    b = RejectionSampleBenchmark("rejection_sample", [])
    b.shapes = []
    b.set_shapes("/tmp/resolved.yaml")
    assert b.shapes == [(1, 0, 128, "bonus", False, False)]
    # the resolved yaml entry is applied after the local-contract redirect
    monkeypatch.setattr(plugin, "_entries",
                        {"rejection_sample": {"shapes": [[32, 5, 1025, "middle", True, False]]}})
    plugin._apply_entry(b)
    assert b.shapes == [(32, 5, 1025, "middle", True, False)]


def test_case_binding_benchmark_is_reported_as_selected_from_key(monkeypatch, capsys):
    monkeypatch.setattr(plugin, "_entries",
                        {"moe_permute": {"shapes": [["decode1"]]}})
    monkeypatch.setattr(plugin, "_benches", [])
    monkeypatch.setattr(plugin, "_own_inputs", set())
    monkeypatch.setenv("FLAGGEMS_PERF_CURRENT_OP", "")

    class Benchmark(FakeBenchmark):
        pass

    plugin._patch_init_user_config(Benchmark)

    class MoEPermuteBenchmark(Benchmark):
        pass

    b = MoEPermuteBenchmark("moe_permute", [{"case": ("decode1",)}])
    b.shapes = [{"case": ("decode1",)}]
    b.init_user_config()
    plugin.pytest_sessionfinish(None, 0)
    err = capsys.readouterr().err
    assert "SHAPE_KEYS_UNUSED" not in err
    assert "shapes of moe_permute: 1 selected from key 'moe_permute'" in err


def test_upsample_bilinear_bespoke_builder_uses_yaml_shape(monkeypatch):
    entries = {
        "upsample_bilinear2d_aa_backward": {
            "shapes": [[1, 1, 64, 64, 32, 32, False]]
        }
    }
    monkeypatch.setattr(plugin, "_entries", entries)

    class UpsampleBilinear2dAaBackwardBenchmark:
        def __init__(self):
            self.op_name = "upsample_bilinear2d_aa_backward"
            self._cfgs = [
                (4, 16, 4, 4, 1, 1, False, "tiny 4x down"),
                (256, 512, 64, 64, 128, 128, False, "NC=131K 2x up"),
            ]

        def get_input_iter(self, dtype):
            for N, C, Hi, Wi, Ho, Wo, ac, _label in self._cfgs:
                yield (N, C, Hi, Wi, Ho, Wo, ac)

    builder = plugin._BESPOKE_BUILDERS["UpsampleBilinear2dAaBackwardBenchmark"]
    wrapped = plugin._bespoke_input_iter(
        UpsampleBilinear2dAaBackwardBenchmark.get_input_iter, builder
    )
    bench = UpsampleBilinear2dAaBackwardBenchmark()
    assert list(wrapped(bench, False)) == [(1, 1, 64, 64, 32, 32, False)]
