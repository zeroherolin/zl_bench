"""pytest plugin: make the shape yaml (--shape_file) authoritative.

Upstream reads shapes in Benchmark.set_shapes() (op_name key -> MRO class-name
key -> DEFAULT_SHAPES), but a good share of benchmarks bypass it. This plugin
closes the three gaps. Each fix reuses the class's own input construction and
only swaps where the shapes come from, so the measured kernel is unchanged; ops
without a yaml entry keep their upstream shapes.

1. Shapes hardcoded in set_shapes() (e.g. fused_marlin_moe_*): wrap
   Benchmark.init_user_config, which runs right after set_shapes(), and put
   the yaml shapes back. The same after a subclass's own init_user_config
   that assigns self.shapes and never reads it (adaptive_max_pool3d); one
   that reads it filters or validates what the yaml gave and is left alone.
   Skipped when the subclass normalizes the arity after reading the yaml
   (BLAS (B,M,N,K) <-> (M,N,K)), detected as both sides being homogeneous in
   arity but different. Case-API benchmarks (get_case_iter + build_inputs)
   enumerate self.shapes, so this covers them.
2. get_input_iter overridden with a hardcoded list that never reads
   self.shapes (conv padding / pool / nll / scaled_softmax families): yield
   one input per yaml shape through the class's standard
   input_fn(shape, dtype, device). Classes without such an input_fn are left
   alone.
3. Bespoke inputs built from TestParam objects, config tables or a sampled
   kit, handled per class name (_BESPOKE_BUILDERS, _patch_cutlass_kit). These
   couple to upstream internals; a mismatch surfaces as a loud benchmark FAIL,
   not as silent corruption.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
import re
import sys
import textwrap

import yaml

import shape_scope
from fg_benchmark import benchmark_classes
from term_style import tag

_TAG = "[shape-override-plugin]"
_entries: dict = {}  # top-level yaml key (op_name or class name) -> entry
_benches: list = []  # (op_name, class, shapes) of every benchmark configured in this session
_own_inputs: set = set()  # op_names whose inputs came from a get_input_iter that reads no shapes

# Benchmarks that take their shapes from their class-name key even when the
# op_name key exists: upstream's MetaX test_layernorm shares op_name "layer_norm"
# with the generic benchmark but reads (input_shape, normalized_shape, eps)
# triples from the LayernormBenchmark entry, which the generic shape list is not.
_CLASS_ENTRY_FIRST = {"LayernormBenchmark"}

# Benchmark instances whose shapes are already selected per parametrized case
# (the resolved shape file drives pytest_generate_tests; set_shapes() only
# reports the case that instance represents). An op-level yaml entry must not
# replace that one-case list with every case in the file.
_KEEP_BENCHMARK_SHAPES = {
    "MambaMixer2Benchmark",
    "MoEPermuteBenchmark",
    "MoEUnpermuteSweepBenchmark",
    "VLLM032MoEUnpermuteBenchmark",
    "LightningIndexerBenchmark",
}


def _yaml_entry(op_name):
    entry = _entries.get(op_name)
    return entry if isinstance(entry, dict) and entry.get("shapes") else None


def _yaml_shapes(op_name):
    entry = _yaml_entry(op_name)
    return entry["shapes"] if entry else None


# --- 1. hardcoded set_shapes() ----------------------------------------------

def _arity(shape) -> int:
    return len(shape) if isinstance(shape, (list, tuple)) else 1


def _note(bench) -> None:
    """Record the benchmark's shapes as they stand; the last call per benchmark wins, i.e.
    the one after its outermost init_user_config."""
    note = (getattr(bench, "op_name", None), type(bench),
            [_freeze(s) for s in getattr(bench, "shapes", None) or []])
    index = getattr(bench, "_zl_shape_note", None)
    if index is None:
        bench._zl_shape_note = len(_benches)
        _benches.append(note)
    else:
        _benches[index] = note


# self.shapes anywhere but on the left of an assignment
_SHAPES_READ_RE = re.compile(r"\bself\.shapes\b(?!\s*=(?!=))")


def _only_assigns_shapes(func) -> bool:
    """The method sets self.shapes and never reads it: what it leaves there is
    hardcoded, whatever the yaml gave. False when the source is unavailable."""
    try:
        source = inspect.getsource(func)
    except (OSError, TypeError):
        return False
    return "self.shapes" in source and not _SHAPES_READ_RE.search(source)


def _as_upstream(shapes, have=None) -> list:
    """The shapes of a yaml entry in the container types upstream expects.

    Upstream's base set_shapes makes each top-level shape a tuple; nested
    elements (e.g. coupled batch shapes or config tuples) keep whatever type
    the benchmark's own shape uses. When the existing shapes have a matching
    structure, restore tuple-vs-list per element; otherwise keep nested lists."""
    def conv(value, template):
        if isinstance(value, (list, tuple)) \
                and isinstance(template, (list, tuple)) \
                and len(value) == len(template):
            elems = [conv(v, t) for v, t in zip(value, template, strict=True)]
            return tuple(elems) if isinstance(template, tuple) else elems
        return value

    have_list = list(have or [])
    out = []
    for shape in shapes:
        if isinstance(shape, (list, tuple)):
            tmpl = next(
                (h for h in have_list
                 if isinstance(h, (list, tuple)) and len(h) == len(shape)),
                None)
            if tmpl is not None:
                out.append(tuple(conv(v, t) for v, t in zip(shape, tmpl, strict=True)))
            else:
                out.append(tuple(shape))
        else:
            out.append(shape)
    return out


def _elem_kind(value):
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "num"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (list, tuple)):
        return "list"
    if isinstance(value, dict):
        return "dict"
    if value is None:
        return "none"
    return "other"


def _shape_sig(shape):
    if isinstance(shape, (list, tuple)):
        return (len(shape), tuple(sorted({_elem_kind(x) for x in shape})))
    return ("scalar", _elem_kind(shape))


def _canon_sig(shape):
    if isinstance(shape, (list, tuple)):
        return ("seq", len(shape), tuple(sorted({_elem_kind(x) for x in shape})))
    return ("seq", 1, (_elem_kind(shape),))


def _set_shapes_noop(cls) -> bool:
    """A class whose own set_shapes() is just `pass` keeps shapes set by the
    test (e.g. EinsumGenericBenchmark); an op/class yaml key must not replace them."""
    fn = getattr(cls, "set_shapes", None)
    if fn is None:
        return False
    try:
        src = inspect.getsource(fn)
        tree = ast.parse(textwrap.dedent(src))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return False
    node = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)), None)
    if node is None:
        return False
    body = [st for st in node.body
            if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant)
                    and isinstance(st.value.value, str))]
    return not body or all(isinstance(st, ast.Pass) for st in body)


def _shape_numel(shape):
    """Product of a numeric shape, or None when the shape holds non-numeric
    structure (nested config lists, flags, labels) that math.prod cannot take.

    Upstream's backward budget assumes plain integer dimensions; a config-style
    entry such as (input_shape, normalized_shape, eps) has no single element
    count, so the budget leaves it alone instead of raising TypeError."""
    if not isinstance(shape, (list, tuple)):
        return None
    total = 1
    for dim in shape:
        if isinstance(dim, (bool, int, float)):
            total *= dim
        else:
            return None
    return total


def _within_backward_budget(shape, cap) -> bool:
    numel = _shape_numel(shape)
    return numel is None or numel <= cap


def _entries_overlap(a, b):
    """Whether two shape entries describe the same shape structure at all."""
    sa = {_shape_sig(s) for s in a.get("shapes") or []}
    sb = {_shape_sig(s) for s in b.get("shapes") or []}
    return bool(sa & sb)


def _class_entry_for(cls, op_entry):
    """A class-name entry that takes precedence over the op_name entry.

    The op_name key is normally authoritative, but two benchmark classes can share
    an op_name with incompatible shape schemas (e.g. MetaXLinearPolicyBenchmark's
    (m, n, k, bias) vs BlasBenchmark's (B, M, N, K) for `linear`). In that case the
    class-name key carries the benchmark's own shapes. Entry names in _CLASS_ENTRY_FIRST
    always win when present. A class entry that only repeats the base Benchmark
    defaults is never used to override a real op_name entry."""
    class_entry = _yaml_entry(cls.__name__)
    if class_entry is None:
        return None, None
    if cls.__name__ in _CLASS_ENTRY_FIRST:
        return class_entry, cls.__name__
    if op_entry is not None:
        base_entry = _yaml_entry("Benchmark")
        if base_entry is not None:
            base_sigs = {_shape_sig(s) for s in base_entry.get("shapes") or []}
            class_sigs = {_shape_sig(s) for s in class_entry.get("shapes") or []}
            if class_sigs and class_sigs <= base_sigs:
                return None, None
        if not _entries_overlap(class_entry, op_entry):
            return class_entry, cls.__name__
    return None, None


def _entry_for(bench):
    """The yaml entry a benchmark takes its shapes from: its op_name key, except
    for class-key-first entries (explicitly listed, or structurally disjoint from
    the op_name entry)."""
    op_entry = _yaml_entry(getattr(bench, "op_name", None))
    cls_entry, _key = _class_entry_for(type(bench), op_entry)
    if cls_entry is not None:
        return cls_entry
    return op_entry


def _apply_entry(self) -> None:
    """Put the shapes of the benchmark's yaml entry into self.shapes."""
    cls = type(self)
    if cls.__name__ in _KEEP_BENCHMARK_SHAPES:
        return
    op_entry = _yaml_entry(getattr(self, "op_name", None))
    cls_entry, _key = _class_entry_for(cls, op_entry)
    is_class_entry = cls_entry is not None
    entry = cls_entry if is_class_entry else op_entry
    if entry is None:
        return
    shapes = entry["shapes"]
    have_shapes = self.shapes or []
    have = {_arity(s) for s in have_shapes}
    want = {_arity(s) for s in shapes}
    if len(have) == 1 and len(want) == 1 and have != want:
        print(f"{tag(_TAG)} keep subclass shapes for {self.op_name!r}: it "
              f"normalizes arity to {next(iter(have))}, yaml has "
              f"{next(iter(want))}", file=sys.stderr)
        return
    if (not is_class_entry or _set_shapes_noop(cls)) and have_shapes:
        have_sigs = {_canon_sig(s) for s in have_shapes}
        compatible = [s for s in shapes if _canon_sig(s) in have_sigs]
        if not compatible:
            print(f"{tag(_TAG)} keep subclass shapes for {self.op_name!r}: "
                  f"no yaml shape matches its {len(have_shapes)} shape(s)",
                  file=sys.stderr)
            return
        if len(compatible) != len(shapes):
            shapes = compatible
    self.shapes = _as_upstream(shapes, have_shapes)
    if "shape_desc" in entry:
        self.shape_desc = entry["shape_desc"]
    if getattr(self, "is_backward", False):
        cap = getattr(self, "MAX_BACKWARD_ELEMENTS", None)
        if cap is not None:
            # Preserve upstream's VRAM guard: set_shapes() dropped backward shapes
            # over the cap, and putting the yaml shapes back must not undo that.
            kept = [s for s in self.shapes if _within_backward_budget(s, cap)]
            if kept:
                self.shapes = kept


def _configured(original, hardcodes: bool = True):
    """An init_user_config that ends with the yaml entry in place (when the original
    hardcodes the shapes) and the benchmark noted for the end-of-session report. A
    subclass's own init_user_config is wrapped too: it may never call the base class."""
    @functools.wraps(original)
    def init_user_config(self):
        original(self)
        try:
            if hardcodes:
                _apply_entry(self)
        finally:
            _note(self)
    return init_user_config


def _patch_init_user_config(benchmark_cls) -> None:
    benchmark_cls.init_user_config = _configured(benchmark_cls.init_user_config)


# --- 2. hardcoded get_input_iter ----------------------------------------------

def _reads_self_shapes(func) -> bool:
    """Already driven by self.shapes, i.e. by fix 1. True when the source is
    unavailable: leave such a method alone."""
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError):
        return True
    # A subclass iterator may delegate to super().get_input_iter, which reads
    # self.shapes (e.g. CholeskySolveOutBenchmark).
    return "self.shapes" in src or "super().get_input_iter" in src


def _takes_shape_dtype_device(fn) -> bool:
    """The standard input_fn(shape, dtype, device) signature, as opposed to
    e.g. BLAS-style fn(b, m, n, k, dtype, device, ...)."""
    if not callable(fn):
        return False
    try:
        inspect.signature(fn).bind(None, None, None)
    except (TypeError, ValueError):
        return False
    return True


def _yaml_input_iter(original):
    def get_input_iter(self, dtype):
        shapes = _yaml_shapes(getattr(self, "op_name", None))
        input_fn = getattr(self, "input_fn", None)
        if shapes and _takes_shape_dtype_device(input_fn):
            for shape in shape_scope.walk(shapes):
                yield from input_fn(tuple(shape), dtype, self.device)
        else:
            _own_inputs.add(getattr(self, "op_name", None))
            yield from original(self, dtype)
    return get_input_iter


# --- 3. bespoke input construction --------------------------------------------

def _upstream(original, name, builder):
    """A name the bespoke builder needs from the benchmark module it patches.

    These builders reach into upstream internals (a TestParam dataclass, a helper).
    When upstream renames or drops one, say which builder broke and on what, instead
    of a bare KeyError from a globals lookup deep inside an input iterator.
    """
    try:
        return original.__globals__[name]
    except KeyError:
        raise RuntimeError(
            f"{_TAG} {builder}: upstream no longer defines {name!r} in "
            f"{original.__globals__.get('__name__', '?')}; update _BESPOKE_BUILDERS in "
            "shape_override.py, or drop the yaml entry to keep upstream's shapes"
        ) from None


def _upsample_builder(self, dtype, shapes, original):
    # _cfgs rows are (N, C, Hi, Wi, Ho, Wo, align_corners, label); the yaml
    # carries the 7 numbers.
    self._cfgs = [tuple(shape) + ("yaml",) for shape in shapes]
    yield from original(self, dtype)


def _fused_deepseek_builder(self, dtype, shapes, original):
    TestParam = _upstream(original, "TestParam", "_fused_deepseek_builder")
    for num_tokens, num_heads, num_tokens_insert, block_size, max_pos, eps in shape_scope.walk(shapes):
        yield from type(self).make_input(TestParam(
            num_tokens=num_tokens, num_heads=num_heads,
            num_tokens_insert=num_tokens_insert, block_size=block_size,
            max_pos=max_pos, eps=eps))


_BESPOKE_BUILDERS = {
    "UpsampleBicubic2dAaBackwardBenchmark": _upsample_builder,
    "UpsampleBilinear2dAaBackwardBenchmark": _upsample_builder,
    "FusedDeepseekV4QnormRopeKVRopeQuantInsertBenchmark": _fused_deepseek_builder,
}


def _bespoke_input_iter(original, builder):
    def get_input_iter(self, dtype):
        shapes = _yaml_shapes(getattr(self, "op_name", None))
        if shapes:
            yield from builder(self, dtype, shapes, original)
        else:
            yield from original(self, dtype)
    return get_input_iter


def _patch_cutlass_kit(benchmark_cls) -> bool:
    """CutlassScaledMMPerfKit samples cases from mnk x quant modes; swap mnk for
    the yaml (M, N, K) and keep upstream's quant-mode product as is."""
    shapes = _yaml_shapes("cutlass_scaled_mm")
    kit = getattr(sys.modules.get(benchmark_cls.__module__), "CutlassScaledMMPerfKit", None)
    if not shapes or kit is None:
        return False
    original = kit._get_all_combinations
    # Upstream returns product(mnk, *quant_modes); dedup the tails in order.
    quant_modes = list(dict.fromkeys(combo[1:] for combo in original()))

    def _get_all_combinations():
        return ((tuple(mnk),) + modes for mnk in shapes for modes in quant_modes)

    kit._get_all_combinations = staticmethod(_get_all_combinations)
    return True


# --- registration ---------------------------------------------------------------

def _load(path: str) -> dict:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"{tag(_TAG)} cannot read {path}: {exc}", file=sys.stderr)
        return {}


def _patch_local_contract_shape_file(cls) -> None:
    """Let a benchmark whose set_shapes() rejects any external shape file use its
    local default contract matrix under zl_bench's resolved shape file.

    RejectionSampleBenchmark raises unless the path is the repo's own
    core_shapes.yaml; the resolved run shape file lives elsewhere, so redirect
    the call to the repo file. The yaml entry is then applied by the usual
    init_user_config wrapper."""
    original = getattr(cls, "set_shapes", None)
    if original is None or getattr(original, "_zl_local_contract", False):
        return
    import inspect
    from pathlib import Path

    source = inspect.getsourcefile(cls)
    if source is None:
        return
    default = Path(source).with_name("core_shapes.yaml")

    @functools.wraps(original)
    def set_shapes(self, shape_file=None):
        try:
            return original(self, shape_file)
        except ValueError as exc:
            if "explicit local contract matrix" not in str(exc):
                raise
            return original(self, str(default))

    set_shapes._zl_local_contract = True
    cls.set_shapes = set_shapes


def _patch_base_set_shapes(benchmark_cls) -> None:
    """Keep upstream's backward shape budget from crashing on complex entries.

    base.Benchmark.set_shapes filters backward shapes with math.prod(s), which
    raises TypeError for config-style shapes containing nested lists, strings or
    None. The override plugin applies the shape yaml itself; this wrapper skips
    the base class's budget while it loads, then re-applies the same budget with
    the safe product."""
    original = getattr(benchmark_cls, "set_shapes", None)
    if original is None or getattr(original, "_zl_safe_backward_cap", False):
        return

    @functools.wraps(original)
    def set_shapes(self, shape_file_path=None):
        if not getattr(self, "is_backward", False) or \
                getattr(self, "MAX_BACKWARD_ELEMENTS", None) is None:
            return original(self, shape_file_path)
        cap = self.MAX_BACKWARD_ELEMENTS
        backward = self.is_backward
        self.is_backward = False
        try:
            result = original(self, shape_file_path)
        finally:
            self.is_backward = backward
        kept = [s for s in self.shapes
                if _within_backward_budget(s, cap)]
        if kept:
            self.shapes = kept
        return result

    set_shapes._zl_safe_backward_cap = True
    benchmark_cls.set_shapes = set_shapes


def pytest_collection_finish(session):
    # After collection: every Benchmark subclass is defined by now, and
    # ir_dump (trylast) wraps the get_input_iter installed here.
    _entries.update(_load(session.config.getoption("shape_file", default="")))
    from benchmark import base
    _patch_init_user_config(base.Benchmark)
    _patch_base_set_shapes(base.Benchmark)

    redirected, bespoke = 0, []
    for cls in benchmark_classes():
        if cls.__name__ == "RejectionSampleBenchmark":
            _patch_local_contract_shape_file(cls)
        if cls is not base.Benchmark and "init_user_config" in cls.__dict__:
            own_init = cls.__dict__["init_user_config"]
            cls.init_user_config = _configured(own_init, _only_assigns_shapes(own_init))
        own = cls.__dict__.get("get_input_iter")
        builder = _BESPOKE_BUILDERS.get(cls.__name__)
        if cls.__name__ == "CutlassScaledMMBenchmark" and _patch_cutlass_kit(cls):
            # its get_input_iter reads the kit, which now samples the yaml shapes
            bespoke.append("CutlassScaledMMPerfKit")
        elif own is not None and builder is not None:
            cls.get_input_iter = _bespoke_input_iter(own, builder)
            bespoke.append(cls.__name__)
        elif own is not None and not _reads_self_shapes(own):
            cls.get_input_iter = _yaml_input_iter(own)
            redirected += 1

    print(f"{tag(_TAG)} yaml shapes now override set_shapes(); "
          f"{redirected} hardcoded get_input_iter redirected; bespoke: "
          f"{', '.join(bespoke) or 'none'}", file=sys.stderr, flush=True)


def _freeze(value):
    """A shape, hashable: nested lists (a shape may be [input_shape, output_size]) as
    tuples, and whatever else a benchmark keeps in self.shapes (a TestParam dataclass)
    by its repr."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _shape_source(name, cls, have, test_name: str):
    """(where the shapes a benchmark measured came from, why that is a problem or None).

    name, cls and have are the benchmark's op_name, class and final self.shapes. The
    source goes to the log for every benchmark, so a run says which key drove it. A
    problem is only what the author of the shape file cannot have meant:

    - no entry applies at all, neither the op_name nor a class along the MRO: a curated
      set whose key does not (or no longer does) match the benchmark's op_name;
    - the op has an entry, but the benchmark put its own shapes back after reading it,
      or builds its inputs without reading shapes;
    - the file has an entry named after the test, but none for the op_name the benchmark
      uses: the key is on the wrong name.

    Falling back to a class-name key is upstream's design and no problem, even when the
    benchmark hardcodes its shapes and so does not read that key either: a whole-suite
    set has no entry for most ops, and flagging each would bury the cases above
    (gen_inventory.py --check-shapes lists the hardcoded ones worth an entry).
    """
    op_entry = _yaml_entry(name)
    class_first, class_key = _class_entry_for(cls, op_entry)
    if class_first is not None:
        own = None
        key = class_key
    else:
        own = op_entry
        key = name if own else next((c.__name__ for c in cls.__mro__ if _yaml_entry(c.__name__)), None)
    wrong_name = None
    if not own and test_name != name and _yaml_entry(test_name):
        wrong_name = (f"{name} has no entry: {test_name!r} is the name of the test, the "
                      "benchmark's op_name is the key")
    if key is None:
        return f"{name}: its own, no entry applies", wrong_name or f"{name} has no entry"
    want = [_freeze(s) for s in _as_upstream(_entries[key]["shapes"])]
    kind = "key" if own else "class key"
    if name in _own_inputs:
        source = f"its own inputs, get_input_iter reads no shapes ({kind} {key!r} not used)"
        problem = f"{name} has an entry, but its get_input_iter builds inputs without reading shapes"
    elif set(have) <= set(want):
        return f"{name}: {len(have)} of the {len(want)} of {kind} {key!r}", wrong_name
    elif own and len(set(map(_arity, have))) == 1 and len(set(map(_arity, want))) == 1 \
            and _arity(have[0]) != _arity(want[0]):
        # fix 1 left them alone: the subclass derived them from the entry
        return f"{name}: {len(have)} derived from key {key!r} (other arity)", None
    elif own and cls.__name__ == "MoEPermuteBenchmark":
        # set_shapes() reads the resolved shape file itself and stores the
        # selected workload bindings (dicts), so the case names match the key.
        return f"{name}: {len(have)} selected from key {key!r}", wrong_name
    else:
        source = f"its own {len(have)} ({kind} {key!r} not used)"
        problem = f"{name} has an entry, but the benchmark replaced it with shapes of its own"
    return f"{name}: {source}", problem if own else wrong_name


def pytest_sessionfinish(session, exitstatus):
    """Log where each benchmark's shapes came from, and report the ops that did not run
    the shapes the shape file gives them.

    Upstream renames an op_name now and then (fused_marlin_moe_w8a16_fp8 became
    fused_marlin_moe_w8a16). A set still keyed on the old name matches nothing,
    upstream falls back to the benchmark's own hardcoded shapes, and the run looks
    clean -- the numbers are simply for other shapes than the ones asked for.
    """
    if not _entries:
        return
    test_name = os.environ.get("FLAGGEMS_PERF_CURRENT_OP", "").strip()
    try:
        found = [_shape_source(*note, test_name) for note in _benches if note[0]]
    except Exception as exc:  # the report is a diagnostic; the measurement stands without it
        print(f"{tag(_TAG)} warning: cannot tell where the shapes came from "
              f"({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
        return
    for source in dict.fromkeys(s for s, _ in found):
        print(f"{tag(_TAG)} shapes of {source}", file=sys.stderr, flush=True)
    problems = list(dict.fromkeys(p for _, p in found if p))
    if problems:
        print(f"{tag(_TAG)} SHAPE_KEYS_UNUSED {'; '.join(problems)} -- the benchmark's own "
              "shapes were measured, not the shape file's", file=sys.stderr, flush=True)
