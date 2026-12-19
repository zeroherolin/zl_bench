import textwrap

import shape_collect as sc
import gen_inventory as gen


def test_pick_single_shape_prefers_bounded_cost():
    shapes = [[64, 64], [4096, 4096], [1024, 1024, 1024], [1]]
    assert sc.pick_single_shape(shapes) == [4096, 4096]  # largest within 2**24
    # all above budget -> smallest
    assert sc.pick_single_shape([[2048, 2048, 2048], [1024, 1024, 1024],
                                 [1024, 2048, 2048]]) == [1024, 1024, 1024]
    # nested shapes sum their tensors instead of multiplying them
    assert sc._shape_cost([[[1024, 1024]], [[1024, 1024]]]) == 2 * 1024 * 1024
    # zero-size shapes are avoided when a positive shape exists
    assert sc.pick_single_shape([[0, 4096], [64, 64]]) == [64, 64]


def _mini_repo(tmp_path):
    bench = tmp_path / "benchmark"
    bench.mkdir(parents=True)
    (bench / "core_shapes.yaml").write_text(
        "core_op:\n  shapes:\n  - [1, 2]\n  - [3, 4]\n")
    (bench / "test_sample.py").write_text(textwrap.dedent('''
        class HardBenchmark(Benchmark):
            def set_shapes(self, shape_file_path=None):
                self.shapes = [(8, 8), (16, 16)]

            def get_input_iter(self, dtype):
                for shape in self.shapes:
                    yield shape

        def test_hard():
            bench = HardBenchmark(op_name="hard", torch_op=None, dtypes=[])
            bench.run()

        class InlineBenchmark(Benchmark):
            pass

        def test_inline():
            bench = InlineBenchmark(op_name="inline", torch_op=None, dtypes=[])
            bench.shapes = [(32, 32), (64, 64)]
            bench.run()
    '''))
    return tmp_path


def test_collect_repo_reads_hardcoded_and_inline_shapes(tmp_path):
    repo = _mini_repo(tmp_path)
    shapes = sc.collect_repo("main", repo)
    assert shapes.op_shapes["hard"] == [[8, 8], [16, 16]]
    assert shapes.op_shapes["inline"] == [[32, 32], [64, 64]]
    assert shapes.op_shapes["core_op"] == [[1, 2], [3, 4]]
    # one representative shape under the budget is the larger allowed one
    assert sc.pick_single_shape(shapes.op_shapes["hard"]) == [16, 16]


def test_collect_repo_reads_yaml_dict_and_constructor_shapes(tmp_path):
    bench = tmp_path / "benchmark"
    bench.mkdir(parents=True)
    (bench / "core_shapes.yaml").write_text(
        "cfg_shapes:\n  shapes:\n  - [2, 3]\n  - [4, 5]\n")
    (bench / "test_sample.py").write_text(textwrap.dedent('''
        import os
        import yaml

        SHAPE_FILE = os.path.join(os.path.dirname(__file__), "core_shapes.yaml")
        with open(SHAPE_FILE) as f:
            _cfg = yaml.safe_load(f)
        CONFIG_SHAPES = [(tuple(s), 2) for s in _cfg["cfg_shapes"]["shapes"]]

        class ConfigBenchmark(Benchmark):
            def set_shapes(self, shape_file_path=None):
                self.shapes = CONFIG_SHAPES

            def get_input_iter(self, dtype):
                for shape in self.shapes:
                    yield shape

        class CustomBenchmark(Benchmark):
            def __init__(self, custom_shapes=None):
                self._custom = custom_shapes

            def set_shapes(self, shape_file_path=None):
                self.shapes = self._custom

            def get_input_iter(self, dtype):
                for shape in self.shapes:
                    yield shape

        class NoopBenchmark(Benchmark):
            def set_shapes(self, *args, **kwargs):
                pass

            def get_input_iter(self, dtype):
                for shape in self.shapes:
                    yield shape

        def test_config():
            ConfigBenchmark(op_name="config_op", torch_op=None, dtypes=[]).run()

        def test_custom():
            custom_shapes = [(4, 5), (6, 7)]
            bench = CustomBenchmark(op_name="custom_op", torch_op=None, dtypes=[],
                                    custom_shapes=custom_shapes)
            bench.run()

        def test_noop():
            bench = NoopBenchmark(op_name="noop_op", torch_op=None, dtypes=[])
            bench.shapes = [(8, 8)]
            bench.run()
    '''))
    shapes = sc.collect_repo("main", tmp_path)
    assert shapes.op_shapes["config_op"] == [[[2, 3], 2], [[4, 5], 2]]
    assert shapes.op_shapes["custom_op"] == [[4, 5], [6, 7]]
    assert shapes.op_shapes["noop_op"] == [[8, 8]]


def test_dict_shape_binding_is_preserved(tmp_path):
    bench = tmp_path / "benchmark"
    bench.mkdir(parents=True)
    (bench / "test_dict.py").write_text(textwrap.dedent('''
        class DictBenchmark(Benchmark):
            def set_shapes(self, shape_file_path=None):
                self.shapes = [{"format": "bf16", "tokens": 1}]

            def get_input_iter(self, dtype):
                for shape in self.shapes:
                    yield shape

        def test_dict():
            DictBenchmark(op_name="dict_op", torch_op=None, dtypes=[]).run()
    '''))
    shapes = sc.collect_repo("main", tmp_path)
    assert shapes.op_shapes["dict_op"] == [{"format": "bf16", "tokens": 1}]


def test_refresh_uses_collected_repo_shapes(tmp_path):
    repo = _mini_repo(tmp_path)
    out_path = tmp_path / "set.yaml"
    out_path.write_text("hard:\n  shapes:\n  - [999, 999]\n")
    gen.refresh_shapes(out_path, {"hard", "inline", "core_op"}, [("main", repo)])
    out = gen.yaml.safe_load(out_path.read_text())
    assert out["hard"]["shapes"] == [[8, 8], [16, 16]]
    assert out["inline"]["shapes"] == [[32, 32], [64, 64]]
    gen.refresh_shapes(out_path, {"hard", "inline", "core_op"}, [("main", repo)],
                       one_shape=True)
    out = gen.yaml.safe_load(out_path.read_text())
    assert out["hard"]["shapes"] == [[16, 16]]
    assert out["inline"]["shapes"] == [[64, 64]]
