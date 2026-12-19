#!/usr/bin/env python3
"""Collect the shapes the Gems benchmark sources define, without importing them.

Upstream shapes are not all in core_shapes.yaml: benchmark classes carry
DEFAULT_SHAPES, hardcoded set_shapes()/set_more_shapes()/get_input_iter()
lists, __init__ config tables (_cfgs), dataclass test parameters and baseline
workload grids. This module walks each repo's benchmark/ and baseline/ sources
and evaluates just enough of the Python (a small AST interpreter: no torch, no
GPU, no exec/import of repo code) to recover the shapes each key can run.

The public entry point is `collect_repo(label, root)`, returning a
`RepoShapes` with:

- `by_key`: key -> ordered shapes. Keys are upstream op_names and Benchmark
  class names; yaml entries are attributed to their own keys, and class /
  module / baseline shapes to the op_names the benchmark is created with (and
  to the class name as the MRO fallback key).
- `op_names_by_class` / `classes_for_op`: the test-call mapping used above.
- `yaml_entries`: the shape entries read from core_shapes.yaml and
  model(s)_shapes/*.yaml, kept separate for merging and shape_desc.
"""

from __future__ import annotations

import ast
import itertools
import json
import pathlib
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

UNK = object()

# Fail-safe for pathological source: a single probe may not loop or recurse forever.
MAX_LOOP = 50000
MAX_DEPTH = 24


# ---------------------------------------------------------------------------
# shape values


def _shape_key(shape) -> str:
    """Hashable, order-preserving and type-aware (True != 1) key of a shape."""
    try:
        return json.dumps(shape, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(shape)


def _valid_elem(x) -> bool:
    if x is UNK or x is None:
        return x is None
    if isinstance(x, (bool, int, float, str)):
        return True
    if isinstance(x, (list, tuple)):
        return all(_valid_elem(e) for e in x)
    if isinstance(x, dict):
        return all(
            isinstance(k, (bool, int, float, str)) and _valid_elem(v)
            for k, v in x.items())
    return False


def _freeze_elem(x):
    if isinstance(x, (list, tuple)):
        return [_freeze_elem(e) for e in x]
    if isinstance(x, dict):
        return {k: _freeze_elem(v) for k, v in x.items()}
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    raise ValueError("not a shape element")


def _strip_label(shape):
    """Drop a trailing descriptive string label, e.g. upsample's
    (N, C, Hi, Wi, Ho, Wo, ac, "tiny 4x down") -> its 7 numeric fields."""
    if isinstance(shape, list) and len(shape) >= 2 and isinstance(shape[-1], str) \
            and " " in shape[-1]:
        return shape[:-1]
    return shape


def _obj_shape(obj) -> Optional[list]:
    """A dataclass-like instance (TestParam) as a shape tuple, in field order."""
    cls = obj.cls
    values = []
    fields = [name for name in getattr(cls, "fields", []) if name in obj.provided] \
        or [name for name in getattr(cls, "fields", []) if name in obj.attrs]
    if not fields:
        return None
    for name in fields:
        value = obj.attrs.get(name, UNK)
        if isinstance(value, (bool, int, float, str)) or value is None:
            values.append(value)
        elif value is not UNK:
            return None
    if not values:
        return None
    return _strip_label(values)


def shapes_of(value) -> List[list]:
    """Normalize a shape-container value to shapes, or [] if it is not one.

    A container element is itself a shape; scalars are valid 1-item shapes
    (upstream has scalar shape entries too). A mapping (BINDINGS = {shape: ...})
    contributes its keys. Unknown values contribute nothing.
    """
    if value is UNK:
        return []
    if isinstance(value, dict):
        items = list(value.keys())
    elif isinstance(value, Obj):
        shape = _obj_shape(value)
        return [shape] if shape is not None else []
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []
    out = []
    for item in items:
        if isinstance(item, Obj):
            shape = _obj_shape(item)
            if shape is not None:
                out.append(_strip_label(shape))
            continue
        if not _valid_elem(item):
            continue
        try:
            shape = _freeze_elem(item)
        except ValueError:
            continue
        if isinstance(shape, list):
            shape = _strip_label(shape)
        out.append(shape)
    return out


def _is_shape_name(name: str) -> bool:
    upper = name.upper()
    if not upper:
        return False
    if any(bad in upper for bad in (
            "SHAPE_CONFIG_KEYS", "SHAPE_FILE", "SHAPE_DESC", "SHAPE_SCOPE",
            "SHAPE_DICT", "SHAPE_MAP", "SHAPE_TEXT", "SHAPE_TYPE",
            "SHAPE_FIELD", "SHAPE_KIND", "SHAPE_NAME")):
        return False
    if upper in {"ROWS", "CASES", "CASE_LIST", "BINDINGS", "SIZES", "CFGS",
                 "CONFIGS", "MNK"}:
        return True
    return "SHAPE" in upper or upper.endswith("CFGS")


def _singular_shape_name(name: str) -> bool:
    low = name.lower()
    return low == "shape" or (low.endswith("_shape") and not low.endswith("_shapes"))


def _record_instance_shape_name(collector: Collector, name: str, value) -> None:
    if _singular_shape_name(name):
        return
    collector.add_value(name, value)


class Collector:
    """Ordered, type-aware shape sink for one probe."""

    def __init__(self):
        self.shapes: List[list] = []
        self._seen: Set[str] = set()

    def add(self, shape) -> None:
        key = _shape_key(shape)
        if key not in self._seen:
            self._seen.add(key)
            self.shapes.append(shape)

    def add_value(self, name: str, value) -> None:
        if not _is_shape_name(name) and _is_shape_name(name.lstrip("_")):
            # e.g. _cfgs: the leading underscore does not change what it is
            pass
        elif not _is_shape_name(name):
            return
        for shape in shapes_of(value):
            self.add(shape)

    def extend(self, shapes: Iterable[list]) -> None:
        for shape in shapes:
            self.add(shape)


# ---------------------------------------------------------------------------
# values / interpreter


class Module:
    def __init__(self, path: Path, label: str, repo: "RepoIndex", tree: ast.Module):
        self.path = path
        self.label = label
        self.repo = repo
        self.tree = tree
        self.attrs: Dict[str, object] = {"__file__": str(path)}
        self.classes: Dict[str, "ClassVal"] = {}
        self.functions: Dict[str, "FuncVal"] = {}
        self.package_dir: Optional[Path] = None


class FuncVal:
    def __init__(self, node: ast.AST, module: Module, owner: Optional["ClassVal"] = None,
                 decorators: Sequence[str] = ()):
        self.node = node
        self.module = module
        self.owner = owner
        self.decorators = tuple(decorators)
        self.closure: Optional[Dict[str, object]] = None


class ClassVal:
    def __init__(self, node: ast.ClassDef, module: Module, name: str):
        self.node = node
        self.module = module
        self.name = name
        self.attrs: Dict[str, object] = {}
        self.methods: Dict[str, ast.FunctionDef] = {}
        self.method_decorators: Dict[str, Tuple[str, ...]] = {}
        self.bases: List["ClassVal"] = []
        self.fields: List[str] = []
        self.closure: Dict[str, object] = {}


class Obj:
    def __init__(self, cls: Optional[ClassVal] = None, attrs: Optional[dict] = None):
        self.cls = cls
        self.attrs = dict(attrs or {})
        self.provided: Set[str] = set()


class BoundMethod:
    def __init__(self, func: FuncVal, obj, cls: Optional[ClassVal] = None):
        self.func = func
        self.obj = obj
        self.cls = cls or func.owner


class SuperProxy:
    def __init__(self, cls: ClassVal, obj, start: int = 1):
        self.cls = cls
        self.obj = obj
        self.start = start


class BreakEx(Exception):
    pass


class ContinueEx(Exception):
    pass


class ReturnEx(Exception):
    def __init__(self, value):
        self.value = value


class AbortEx(Exception):
    pass


class _BuiltinList:
    pass


class FileObj:
    def __init__(self, path, mode="r"):
        self.path = Path(path) if path is not UNK else None
        self.mode = mode
        self.closed = False

    def read(self):
        if self.path is None or not self.path.is_file():
            return UNK
        try:
            return self.path.read_text(errors="replace")
        except Exception:
            return UNK

    def readlines(self):
        text = self.read()
        return text.splitlines() if isinstance(text, str) else UNK

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False


class _YamlProxy:
    @staticmethod
    def _load(source):
        import yaml as _y
        if isinstance(source, FileObj):
            source = source.read()
        if not isinstance(source, str):
            return UNK
        try:
            return _y.load(source, Loader=getattr(_y, "CSafeLoader", _y.SafeLoader))
        except Exception:
            return UNK

    safe_load = staticmethod(_load)
    load = staticmethod(_load)


class _OsPath:
    @staticmethod
    def join(*parts):
        try:
            return str(pathlib.PurePosixPath(*(str(p) for p in parts if isinstance(p, str))))
        except Exception:
            return UNK

    @staticmethod
    def dirname(path):
        return str(pathlib.PurePosixPath(str(path)).parent) if isinstance(path, str) else UNK

    @staticmethod
    def basename(path):
        return pathlib.PurePosixPath(str(path)).name if isinstance(path, str) else UNK

    @staticmethod
    def abspath(path):
        return str(path) if isinstance(path, str) else UNK

    @staticmethod
    def exists(path):
        return pathlib.Path(str(path)).exists() if isinstance(path, str) else UNK

    @staticmethod
    def isfile(path):
        return pathlib.Path(str(path)).is_file() if isinstance(path, str) else UNK


class _OsProxy:
    path = _OsPath

    @staticmethod
    def getenv(name, default=None):
        return default if default is not None else UNK

    @staticmethod
    def environ_get(name, default=None):
        return default if default is not None else UNK

    @staticmethod
    def environ():
        return {}


_YAML_PROXY = _YamlProxy
_OS_PROXY = _OsProxy


class RepoIndex:
    """Loads modules of one repo checkout and resolves imports between them."""

    def __init__(self, label: str, root: Path):
        self.label = label
        self.root = Path(root).resolve()
        self.modules: Dict[Path, Module] = {}
        self.loading: Set[Path] = set()

    # -- loading ---------------------------------------------------------
    def load(self, path: Path) -> Optional[Module]:
        path = Path(path).resolve()
        if path in self.modules:
            return self.modules[path]
        if path in self.loading:
            return Module(path, self.label, self, ast.Module(body=[], type_ignores=[]))
        if not path.is_file():
            return None
        self.loading.add(path)
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            self.loading.discard(path)
            return None
        mod = Module(path, self.label, self, tree)
        if path.name == "__init__.py":
            mod.package_dir = path.parent
        self.modules[path] = mod
        # predeclare top-level functions and classes so forward refs resolve
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fv = FuncVal(node, mod)
                mod.functions[node.name] = fv
                mod.attrs[node.name] = fv
            elif isinstance(node, ast.ClassDef):
                cls = ClassVal(node, mod, node.name)
                mod.classes[node.name] = cls
                mod.attrs[node.name] = cls
        interp = Interp()
        for st in tree.body:
            try:
                interp.exec_stmt(st, mod.attrs, mod, None)
            except (ReturnEx, BreakEx, ContinueEx, AbortEx):
                pass
            except Exception:
                continue
        self.loading.discard(path)
        return mod

    def _find(self, base: Path, parts: Sequence[str]) -> Optional[Path]:
        if not parts:
            return None
        p = base.joinpath(*parts)
        for cand in (p.with_suffix(".py"), p / "__init__.py"):
            if cand.is_file():
                return cand
        # namespace-style package directory without __init__.py
        return None

    def module_by_name(self, dotted: str, from_path: Optional[Path] = None) -> Optional[Module]:
        parts = [p for p in dotted.split(".") if p]
        if not parts:
            return None
        starts = [self.root, self.root / "benchmark"]
        if from_path is not None:
            starts.append(Path(from_path).parent)
        for base in starts:
            cand = self._find(base, parts)
            if cand:
                return self.load(cand)
            # package directory without __init__.py: synthesize empty module
            d = base.joinpath(*parts)
            if d.is_dir():
                mod = Module(d, self.label, self, ast.Module(body=[], type_ignores=[]))
                mod.package_dir = d
                return mod
        return None

    def load_relative(self, mod: Module, module_name: str, level: int) -> Optional[Module]:
        base = mod.path.parent
        for _ in range(max(0, level - 1)):
            base = base.parent
        parts = [p for p in module_name.split(".") if p] if module_name else []
        if not parts:
            pkg = self._find(base, []) if base.name == "__init__" else None
            # `from . import x`: return a synthetic package view of base
            mod2 = Module(base, self.label, self, ast.Module(body=[], type_ignores=[]))
            mod2.package_dir = base
            return mod2
        cand = self._find(base, parts)
        if cand:
            return self.load(cand)
        d = base.joinpath(*parts)
        if d.is_dir():
            pkg = d / "__init__.py"
            if pkg.is_file():
                return self.load(pkg)
            mod2 = Module(d, self.label, self, ast.Module(body=[], type_ignores=[]))
            mod2.package_dir = d
            return mod2
        return None

    def submodule(self, mod: Optional[Module], name: str) -> Optional[Module]:
        if mod is None or mod.package_dir is None:
            return None
        cand = self._find(mod.package_dir, [name])
        if cand:
            return self.load(cand)
        d = mod.package_dir / name
        if d.is_dir():
            init = d / "__init__.py"
            if init.is_file():
                return self.load(init)
            m = Module(d, self.label, self, ast.Module(body=[], type_ignores=[]))
            m.package_dir = d
            return m
        return None


def _decorators(node) -> Tuple[str, ...]:
    names = []
    for d in getattr(node, "decorator_list", []):
        if isinstance(d, ast.Name):
            names.append(d.id)
        elif isinstance(d, ast.Attribute):
            names.append(d.attr)
        elif isinstance(d, ast.Call):
            f = d.func
            names.append(f.id if isinstance(f, ast.Name) else
                         f.attr if isinstance(f, ast.Attribute) else "")
    return tuple(names)


def _class_mro(cls: Optional[ClassVal]) -> List[ClassVal]:
    out, seen, stack = [], set(), [cls] if cls else []
    while stack:
        c = stack.pop()
        if c is None or id(c) in seen:
            continue
        seen.add(id(c))
        out.append(c)
        stack.extend(reversed(c.bases))
    return out


_RETURN_SHAPE_FUNCS = {
    "set_shapes", "set_more_shapes", "get_performance_test_params",
    "model_shapes",
}


def _returns_shapes(name: str) -> bool:
    if not name:
        return False
    return name in _RETURN_SHAPE_FUNCS or name.endswith("_shapes") \
        or name.lower().endswith("cfgs")


class Interp:
    def __init__(self, depth: int = 0, collector: Optional[Collector] = None,
                 names: tuple = (), created: Optional[list] = None,
                 created_classes: Optional[list] = None,
                 record_attrs: bool = False, stub_super_set_shapes: bool = False,
                 record_self_shapes: bool = False,
                 self_shapes_baseline: Optional[List[list]] = None,
                 collect_local_shapes: bool = True):
        self.depth = depth
        self.collector = collector
        self.loops = 0
        self.names = names
        self.created = created
        self.created_classes = created_classes
        self.record_attrs = record_attrs
        self.stub_super_set_shapes = stub_super_set_shapes
        self.record_self_shapes = record_self_shapes
        self.self_shapes_baseline = self_shapes_baseline
        self.collect_local_shapes = collect_local_shapes

    def _rec_attr(self, name: str, value):
        if (self.record_attrs and self.collector is not None and name != "shapes"
                and _is_shape_name(name)
                and not isinstance(value, (FuncVal, ClassVal, Module, BoundMethod))):
            self.collector.add_value(name, value)
        return value

    def _current_function_name(self) -> str:
        return self.names[-1] if self.names else ""

    # -- attribute access ------------------------------------------------
    def get_attr(self, obj, name: str):
        if obj is itertools or obj is math or obj is pathlib:
            return getattr(obj, name, UNK)
        if obj is _OS_PROXY:
            return _OsPath if name == "path" else getattr(_OsProxy, name, UNK)
        if obj is _OsPath:
            return getattr(_OsPath, name, UNK)
        if obj is _YAML_PROXY:
            return {"safe_load": _YamlProxy.safe_load, "load": _YamlProxy.load}.get(name, UNK)
        if isinstance(obj, pathlib.PurePath):
            return getattr(obj, name, UNK)
        if obj is UNK or obj is None:
            return UNK
        if isinstance(obj, Module):
            if name in obj.attrs:
                return self._rec_attr(name, obj.attrs[name])
            sub = obj.repo.submodule(obj, name)
            if sub is not None:
                obj.attrs[name] = sub
                return sub
            return UNK
        if isinstance(obj, ClassVal):
            if name == "__name__":
                return obj.name
            if name == "__mro__":
                return tuple(_class_mro(obj))
            if name in obj.attrs:
                return self._rec_attr(name, obj.attrs[name])
            if name in obj.methods:
                return FuncVal(obj.methods[name], obj.module, obj,
                               obj.method_decorators.get(name, ()))
            for base in obj.bases:
                v = self.get_attr(base, name)
                if v is not UNK:
                    return v
            return UNK
        if isinstance(obj, Obj):
            if name in obj.attrs:
                return self._rec_attr(name, obj.attrs[name])
            if obj.cls is not None:
                v = self.get_attr(obj.cls, name)
                if v is not UNK:
                    if isinstance(v, FuncVal):
                        return BoundMethod(v, obj, obj.cls)
                    return v
                if name == "_asdict" and obj.cls.fields:
                    fields = list(obj.cls.fields)
                    return lambda: {f: obj.attrs.get(f, UNK) for f in fields}
                if name == "_fields" and obj.cls.fields:
                    return tuple(obj.cls.fields)
            return UNK
        if isinstance(obj, BoundMethod):
            return self.get_attr(obj.obj, name)
        if isinstance(obj, SuperProxy):
            mro = _class_mro(obj.cls)
            for base in mro[obj.start:]:
                if name in base.methods:
                    return BoundMethod(
                        FuncVal(base.methods[name], base.module, base,
                                base.method_decorators.get(name, ())),
                        obj.obj, base)
                if name in base.attrs:
                    return self._rec_attr(name, base.attrs[name])
            return UNK
        if isinstance(obj, list):
            return ("list_method", obj, name)
        if isinstance(obj, dict):
            return ("dict_method", obj, name)
        if isinstance(obj, (str, bytes)):
            return ("str_method", obj, name)
        if isinstance(obj, tuple):
            return ("tuple_method", obj, name)
        if isinstance(obj, type) and obj in (dict, list, str, tuple, set):
            return getattr(obj, name, UNK)
        return UNK

    # -- expression evaluation ------------------------------------------
    def eval(self, node, env, mod: Module, cls: Optional[ClassVal] = None):
        if node is None:
            return UNK
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in mod.attrs:
                return self._rec_attr(node.id, mod.attrs[node.id])
            builtins_map = _BUILTINS
            if node.id in builtins_map:
                return builtins_map[node.id]
            return UNK
        if isinstance(node, ast.Attribute):
            base = self.eval(node.value, env, mod, cls)
            if base is UNK:
                return UNK
            return self.get_attr(base, node.attr)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = []
            for e in node.elts:
                if isinstance(e, ast.Starred):
                    sv = self.eval(e.value, env, mod, cls)
                    if isinstance(sv, (list, tuple, set, range)):
                        vals.extend(sv)
                    else:
                        return UNK
                else:
                    vals.append(self.eval(e, env, mod, cls))
            if isinstance(node, ast.Tuple):
                return tuple(vals)
            if isinstance(node, ast.Set):
                try:
                    return set(vals)
                except TypeError:
                    return UNK
            return vals
        if isinstance(node, ast.Dict):
            out = {}
            for k, v in zip(node.keys, node.values):
                if k is None:
                    dv = self.eval(v, env, mod, cls)
                    if isinstance(dv, dict):
                        out.update(dv)
                    else:
                        return UNK
                    continue
                kv = self.eval(k, env, mod, cls)
                vv = self.eval(v, env, mod, cls)
                if kv is UNK:
                    return UNK
                try:
                    out[kv] = vv
                except TypeError:
                    return UNK
            return out
        if isinstance(node, ast.UnaryOp):
            v = self.eval(node.operand, env, mod, cls)
            if v is UNK:
                return UNK
            try:
                if isinstance(node.op, ast.Not):
                    return not v
                if isinstance(node.op, ast.USub):
                    return -v
                if isinstance(node.op, ast.UAdd):
                    return +v
                if isinstance(node.op, ast.Invert):
                    return ~v
            except Exception:
                return UNK
            return UNK
        if isinstance(node, ast.BinOp):
            a = self.eval(node.left, env, mod, cls)
            b = self.eval(node.right, env, mod, cls)
            if a is UNK or b is UNK:
                return UNK
            try:
                op = node.op
                if isinstance(op, ast.Add):
                    return a + b
                if isinstance(op, ast.Sub):
                    return a - b
                if isinstance(op, ast.Mult):
                    return a * b
                if isinstance(op, ast.Div):
                    return a / b
                if isinstance(op, ast.FloorDiv):
                    return a // b
                if isinstance(op, ast.Mod):
                    return a % b
                if isinstance(op, ast.Pow):
                    return a ** b
                if isinstance(op, ast.LShift):
                    return a << b
                if isinstance(op, ast.RShift):
                    return a >> b
                if isinstance(op, ast.BitOr):
                    return a | b
                if isinstance(op, ast.BitAnd):
                    return a & b
                if isinstance(op, ast.BitXor):
                    return a ^ b
            except Exception:
                return UNK
            return UNK
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                last = True
                for v in node.values:
                    val = self.eval(v, env, mod, cls)
                    if val is UNK:
                        return UNK
                    last = val
                    if not val:
                        return val
                return last
            last = False
            for v in node.values:
                val = self.eval(v, env, mod, cls)
                if val is UNK:
                    return UNK
                last = val
                if val:
                    return val
            return last
        if isinstance(node, ast.Compare):
            def has_unk(val):
                if val is UNK:
                    return True
                if isinstance(val, (list, tuple)):
                    return any(has_unk(v) for v in val)
                if isinstance(val, dict):
                    return any(has_unk(v) for v in val.values())
                return False
            left = self.eval(node.left, env, mod, cls)
            if has_unk(left):
                return UNK
            for op, comp in zip(node.ops, node.comparators):
                right = self.eval(comp, env, mod, cls)
                if has_unk(right):
                    return UNK
                try:
                    if isinstance(op, ast.Eq):
                        ok = left == right
                    elif isinstance(op, ast.NotEq):
                        ok = left != right
                    elif isinstance(op, ast.Lt):
                        ok = left < right
                    elif isinstance(op, ast.LtE):
                        ok = left <= right
                    elif isinstance(op, ast.Gt):
                        ok = left > right
                    elif isinstance(op, ast.GtE):
                        ok = left >= right
                    elif isinstance(op, ast.In):
                        ok = left in right
                    elif isinstance(op, ast.NotIn):
                        ok = left not in right
                    elif isinstance(op, ast.Is):
                        ok = left is right
                    elif isinstance(op, ast.IsNot):
                        ok = left is not right
                    else:
                        return UNK
                except Exception:
                    return UNK
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            test = self.eval(node.test, env, mod, cls)
            if test is UNK:
                left = self.eval(node.body, env, mod, cls)
                right = self.eval(node.orelse, env, mod, cls)
                if isinstance(left, list) and isinstance(right, list):
                    return left + right
                if isinstance(left, tuple) and isinstance(right, tuple):
                    return left + right
                return left if left is right else UNK
            return self.eval(node.body if test else node.orelse, env, mod, cls)
        if isinstance(node, ast.Subscript):
            value = self.eval(node.value, env, mod, cls)
            if value is UNK:
                return UNK
            sl = node.slice
            try:
                if isinstance(sl, ast.Slice):
                    lo = self.eval(sl.lower, env, mod, cls) if sl.lower else None
                    hi = self.eval(sl.upper, env, mod, cls) if sl.upper else None
                    step = self.eval(sl.step, env, mod, cls) if sl.step else None
                    if any(x is UNK for x in (lo, hi, step)):
                        return UNK
                    return value[slice(lo, hi, step)]
                idx = self.eval(sl, env, mod, cls)
                if idx is UNK:
                    return UNK
                return value[idx]
            except Exception:
                return UNK
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self.eval_comp(node, env, mod, cls)
        if isinstance(node, ast.Call):
            return self.eval_call(node, env, mod, cls)
        if isinstance(node, ast.JoinedStr):
            parts = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    parts.append(str(value.value))
                elif isinstance(value, ast.FormattedValue):
                    v = self.eval(value.value, env, mod, cls)
                    if v is UNK:
                        return UNK
                    try:
                        parts.append(format(v, value.format_spec.value
                                            if isinstance(value.format_spec, ast.Constant)
                                            else "") if value.format_spec else str(v))
                    except Exception:
                        return UNK
            return "".join(parts)
        if isinstance(node, ast.NamedExpr):
            v = self.eval(node.value, env, mod, cls)
            env[node.target.id] = v
            return v
        if isinstance(node, ast.Lambda):
            return UNK
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            if isinstance(node, ast.Await):
                return self.eval(node.value, env, mod, cls)
            if isinstance(node, ast.YieldFrom):
                return self.eval(node.value, env, mod, cls)
            return self.eval(node.value, env, mod, cls) if node.value else None
        if isinstance(node, ast.Starred):
            return self.eval(node.value, env, mod, cls)
        return UNK

    def eval_comp(self, node, env, mod, cls):
        results = []

        def rec(i, local_env):
            if len(results) > 20000:
                return
            if i == len(node.generators):
                try:
                    if isinstance(node, ast.DictComp):
                        results.append((self.eval(node.key, local_env, mod, cls),
                                        self.eval(node.value, local_env, mod, cls)))
                    else:
                        results.append(self.eval(node.elt, local_env, mod, cls))
                except Exception:
                    pass
                return
            gen = node.generators[i]
            it = self.eval(gen.iter, local_env, mod, cls)
            if it is UNK:
                return
            try:
                it = list(it)
            except Exception:
                return
            if len(it) > 20000:
                it = it[:20000]
            for item in it:
                local2 = dict(local_env)
                if not self.bind_target(gen.target, item, local2):
                    continue
                ok = True
                for cond in gen.ifs:
                    cv = self.eval(cond, local2, mod, cls)
                    # An unknown condition (host capability, vendor, dtype) is a
                    # source selection, not a filter: include the shape.
                    if cv is not UNK and not cv:
                        ok = False
                        break
                if ok:
                    rec(i + 1, local2)

        rec(0, env)
        if isinstance(node, ast.DictComp):
            try:
                return dict(results)
            except Exception:
                return UNK
        if isinstance(node, ast.SetComp):
            try:
                return set(results)
            except Exception:
                return UNK
        return results

    def bind_target(self, target, value, env) -> bool:
        if isinstance(target, ast.Name):
            env[target.id] = value
            return True
        if isinstance(target, (ast.Tuple, ast.List)):
            try:
                vals = list(value)
            except Exception:
                return False
            if len(vals) != len(target.elts):
                return False
            for t, v in zip(target.elts, vals):
                if not self.bind_target(t, v, env):
                    return False
            return True
        return False

    def _stub_base_set_shapes(self, func, args, kwargs):
        """Emulate base.Benchmark.set_shapes from the repo's core_shapes.yaml
        without entering the interpreter's disk/config branches."""
        obj = func.obj
        if not isinstance(obj, Obj):
            return None
        path = args[0] if args else kwargs.get("shape_file_path")
        cfg = {}
        if isinstance(path, str) and pathlib.Path(path).is_file():
            try:
                cfg = yaml.load(pathlib.Path(path).read_text(),
                                Loader=yaml.CSafeLoader) or {}
            except Exception:
                cfg = {}
        cls = obj.cls or func.cls
        op = obj.attrs.get("op_name")
        entry = cfg.get(op) if isinstance(op, str) else None
        if not isinstance(entry, dict):
            for c in _class_mro(cls):
                if c.name == "Benchmark":
                    continue
                if isinstance(cfg.get(c.name), dict):
                    entry = cfg[c.name]
                    break
        if isinstance(entry, dict) and "shapes" in entry:
            shapes = shapes_of(entry.get("shapes"))
            if shapes:
                obj.attrs["shapes"] = shapes
            if entry.get("shape_desc"):
                obj.attrs["shape_desc"] = entry["shape_desc"]
            return None
        for c in _class_mro(cls):
            if "DEFAULT_SHAPES" in c.attrs:
                raw = c.attrs["DEFAULT_SHAPES"]
                if isinstance(raw, (list, tuple)) and shapes_of(raw):
                    obj.attrs["shapes"] = list(raw) if isinstance(raw, list) else raw
                break
        return None

    # -- calls -----------------------------------------------------------
    def eval_call(self, node, env, mod, cls):
        if isinstance(node.func, ast.Name) and node.func.id == "super":
            if cls is not None and "self" in env:
                return SuperProxy(cls, env["self"], 1)
            return UNK
        func = self.eval(node.func, env, mod, cls)
        args, kwargs = [], {}
        for a in node.args:
            if isinstance(a, ast.Starred):
                av = self.eval(a.value, env, mod, cls)
                if isinstance(av, (list, tuple, range)):
                    args.extend(av)
                elif av is UNK:
                    args.append(UNK)
                else:
                    return UNK
            else:
                args.append(self.eval(a, env, mod, cls))
        for kw in node.keywords:
            v = self.eval(kw.value, env, mod, cls)
            if kw.arg is None:
                if isinstance(v, dict):
                    kwargs.update(v)
                elif v is not UNK:
                    return UNK
            else:
                kwargs[kw.arg] = v
        if func is UNK:
            return UNK
        # builtin container methods
        if isinstance(func, tuple) and len(func) == 3:
            kind, obj, name = func
            return self._call_method(kind, obj, name, args, kwargs)
        if isinstance(func, ClassVal):
            return self.instantiate(func, args, kwargs)
        if isinstance(func, BoundMethod):
            if (self.stub_super_set_shapes
                    and func.func.node.name == "set_shapes"
                    and func.func.module.path.name == "base.py"):
                return self._stub_base_set_shapes(func, args, kwargs)
            return self.call_function(func.func, args, kwargs, func.func.module,
                                      cls=func.cls, bound=func.obj)
        if isinstance(func, FuncVal):
            return self.call_function(func, args, kwargs, func.module, cls=func.owner)
        if isinstance(func, type):
            try:
                return func(*args, **kwargs)
            except Exception:
                return UNK
        if callable(func):
            try:
                return func(*[a for a in args], **kwargs)
            except Exception:
                return UNK
        return UNK

    def _call_method(self, kind, obj, name, args, kwargs):
        try:
            if kind == "list_method":
                if name == "copy":
                    return list(obj)
                if name == "append":
                    obj.append(args[0] if args else UNK)
                    return None
                if name == "extend":
                    obj.extend(args[0] if args and isinstance(args[0], (list, tuple)) else [])
                    return None
                if name == "insert":
                    obj.insert(args[0], args[1])
                    return None
                if name == "index":
                    return obj.index(*args)
                if name == "count":
                    return obj.count(*args)
                if name == "sort":
                    return None
            elif kind == "dict_method":
                if name == "get":
                    return obj.get(*args, **kwargs)
                if name == "items":
                    return list(obj.items())
                if name == "keys":
                    return list(obj.keys())
                if name == "values":
                    return list(obj.values())
                if name == "copy":
                    return dict(obj)
                if name == "update":
                    for a in args:
                        if isinstance(a, dict):
                            obj.update(a)
                    obj.update(kwargs)
                    return None
            elif kind == "str_method":
                if name in ("format", "format_map", "split", "rsplit", "join",
                            "strip", "lstrip", "rstrip", "lower", "upper",
                            "replace", "startswith", "endswith", "splitlines",
                            "isdigit", "find", "rfind", "index", "rindex",
                            "count", "partition", "rpartition"):
                    return getattr(obj, name)(*args, **kwargs)
            elif kind == "tuple_method":
                if name == "count":
                    return obj.count(*args)
                if name == "index":
                    return obj.index(*args)
        except Exception:
            return UNK
        return UNK

    def instantiate(self, cls: ClassVal, args, kwargs):
        obj = Obj(cls)
        # dataclass fields are positional before __init__ runs
        fields = cls.fields
        if fields and not any("__init__" in c.methods for c in _class_mro(cls)):
            for i, name in enumerate(fields):
                if i < len(args):
                    obj.attrs[name] = args[i]
                    obj.provided.add(name)
                elif name in kwargs:
                    obj.attrs[name] = kwargs.pop(name)
                    obj.provided.add(name)
                else:
                    default = cls.attrs.get(f"__default_{name}", UNK)
                    obj.attrs[name] = default
        init = None
        for c in _class_mro(cls):
            if "__init__" in c.methods:
                init = (c, c.methods["__init__"])
                break
        if init is not None:
            owner, node = init
            fv = FuncVal(node, owner.module, owner)
            # record explicitly supplied fields on dataclasses too
            if fields:
                pos = list(node.args.args)
                if pos and pos[0].arg == "self":
                    pos = pos[1:]
                for i, p in enumerate(pos):
                    if i < len(args) and p.arg in fields:
                        obj.provided.add(p.arg)
                for kw in kwargs:
                    if kw in fields:
                        obj.provided.add(kw)
            try:
                self.call_function(fv, args, kwargs, owner.module, cls=owner, bound=obj)
            except (ReturnEx, AbortEx):
                pass
            except Exception:
                pass
        # dataclass fields take positional/kw values even when an __init__ exists
        if fields:
            for i, name in enumerate(fields):
                if name in obj.attrs and name in obj.provided:
                    continue
                if i < len(args) and obj.provided:
                    obj.attrs.setdefault(name, args[i])
                    obj.provided.add(name)
        if self.collector is not None:
            for name, value in obj.attrs.items():
                if name == "shapes":
                    self.collector.add_value(name, value)
                else:
                    _record_instance_shape_name(self.collector, name, value)
        if self.created is not None:
            op = obj.attrs.get("op_name")
            if isinstance(op, str):
                self.created.append((cls, op))
        return obj

    def call_function(self, func: FuncVal, args, kwargs, mod: Module,
                      cls: Optional[ClassVal] = None, bound=None):
        if self.depth > MAX_DEPTH:
            return UNK
        node = func.node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return UNK
        # base.Benchmark.set_shapes reads core_shapes.yaml from disk; the repo
        # yaml entries are collected separately, and subclasses calling
        # super().set_shapes() still run their own filtering/appends below.
        if node.name == "set_shapes" and func.module.path.name == "base.py":
            return None
        if node.name == "run" and func.module.path.name == "base.py":
            return None
        owner = func.owner or cls
        local: Dict[str, object] = {}
        if owner is not None:
            closure = getattr(owner, "closure", None)
            if closure:
                local.update(closure)
        if func.closure:
            local.update(func.closure)
        if bound is not None:
            local["self"] = bound
        if cls is not None and "classmethod" in func.decorators:
            local["cls"] = cls
        posonly = list(getattr(node.args, "posonlyargs", []))
        positional = posonly + list(node.args.args)
        if bound is not None and positional and positional[0].arg in ("self", "cls"):
            positional = positional[1:]
        elif "classmethod" in func.decorators and positional and positional[0].arg == "cls":
            positional = positional[1:]
        if "classmethod" in func.decorators and cls is not None:
            local.pop("cls", None)
            local["cls"] = cls
        defaults = list(node.args.defaults)
        default_at = {}
        for i, d in enumerate(defaults):
            default_at[len(positional) - len(defaults) + i] = d
        kwargs = dict(kwargs)
        for i, p in enumerate(positional):
            if i < len(args):
                local[p.arg] = args[i]
            elif p.arg in kwargs:
                local[p.arg] = kwargs.pop(p.arg)
            elif i in default_at:
                local[p.arg] = self.eval(default_at[i], mod.attrs, mod, cls)
            else:
                local[p.arg] = UNK
        for p, d in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if p.arg in kwargs:
                local[p.arg] = kwargs.pop(p.arg)
            elif d is not None:
                local[p.arg] = self.eval(d, mod.attrs, mod, cls)
            else:
                local[p.arg] = UNK
        if node.args.vararg:
            local[node.args.vararg.arg] = tuple(args[len(positional):])
        if node.args.kwarg:
            local[node.args.kwarg.arg] = kwargs
        child = Interp(self.depth + 1, self.collector, self.names + (node.name,),
                       created=self.created, created_classes=self.created_classes,
                       record_attrs=self.record_attrs,
                       stub_super_set_shapes=self.stub_super_set_shapes,
                       record_self_shapes=self.record_self_shapes,
                       self_shapes_baseline=self.self_shapes_baseline,
                       collect_local_shapes=self.collect_local_shapes)
        try:
            child.exec_block(node.body, local, mod, owner or cls)
        except ReturnEx as r:
            return r.value
        except AbortEx:
            return UNK
        return None

    # -- statements ------------------------------------------------------
    def _snapshot_self_shapes(self, env, mod, cls) -> None:
        if not self.record_self_shapes or self.collector is None:
            return
        obj = env.get("self")
        if isinstance(obj, Obj):
            current = shapes_of(obj.attrs.get("shapes", []))
            if self.self_shapes_baseline is not None:
                base = [_shape_key(s) for s in self.self_shapes_baseline]
                if [_shape_key(s) for s in current] == base:
                    return
            for shape in current:
                self.collector.add(shape)

    def exec_block(self, stmts, env, mod, cls):
        for st in stmts:
            self.exec_stmt(st, env, mod, cls)

    def exec_stmt(self, node, env, mod, cls):
        if isinstance(node, ast.Assign):
            value = self.eval(node.value, env, mod, cls)
            for target in node.targets:
                self.assign_target(target, value, env, mod, cls)
        elif isinstance(node, ast.AnnAssign):
            value = self.eval(node.value, env, mod, cls) if node.value is not None else UNK
            if isinstance(node.target, ast.Name) and node.target.id:
                # dataclass field defaults live on the class
                if cls is not None and isinstance(cls, ClassVal) and node.target.id not in cls.attrs:
                    cls.attrs[f"__default_{node.target.id}"] = value
            if node.target is not None:
                self.assign_target(node.target, value, env, mod, cls)
        elif isinstance(node, ast.AugAssign):
            old = self.eval(node.target, env, mod, cls)
            rhs = self.eval(node.value, env, mod, cls)
            if old is UNK or rhs is UNK:
                value = UNK
            else:
                try:
                    if isinstance(node.op, ast.Add):
                        value = old + rhs
                    elif isinstance(node.op, ast.Sub):
                        value = old - rhs
                    elif isinstance(node.op, ast.Mult):
                        value = old * rhs
                    elif isinstance(node.op, ast.BitOr):
                        value = old | rhs
                    else:
                        value = UNK
                except Exception:
                    value = UNK
            self.assign_target(node.target, value, env, mod, cls)
        elif isinstance(node, ast.Expr):
            self.eval(node.value, env, mod, cls)
        elif isinstance(node, ast.Return):
            value = self.eval(node.value, env, mod, cls) if node.value is not None else None
            fname = self._current_function_name()
            if self.collector is not None and _returns_shapes(fname):
                for shape in shapes_of(value):
                    self.collector.add(shape)
            raise ReturnEx(value)
        elif isinstance(node, ast.For):
            it = self.eval(node.iter, env, mod, cls)
            if it is UNK:
                return
            try:
                items = list(it)
            except Exception:
                return
            for item in items[:MAX_LOOP]:
                self.loops += 1
                if self.loops > MAX_LOOP:
                    return
                if not self.bind_target(node.target, item, env):
                    break
                try:
                    self.exec_block(node.body, env, mod, cls)
                except BreakEx:
                    break
                except ContinueEx:
                    continue
            else:
                self.exec_block(node.orelse, env, mod, cls)
        elif isinstance(node, ast.While):
            for _ in range(MAX_LOOP):
                test = self.eval(node.test, env, mod, cls)
                if test is UNK or not test:
                    break
                try:
                    self.exec_block(node.body, env, mod, cls)
                except BreakEx:
                    break
                except ContinueEx:
                    continue
        elif isinstance(node, ast.If):
            test = self.eval(node.test, env, mod, cls)
            if test is not UNK:
                if test:
                    self.exec_block(node.body, env, mod, cls)
                else:
                    self.exec_block(node.orelse, env, mod, cls)
            else:
                # Unknown condition (vendor/config): every branch is a repo shape source.
                env1 = dict(env)
                env2 = dict(env)
                rets = []
                returned = [False, False]
                shape_obj = env.get("self") if self.record_self_shapes else None
                shape_snapshots = []
                if isinstance(shape_obj, Obj):
                    base_shapes = shape_obj.attrs.get("shapes")
                    before = list(base_shapes) if isinstance(base_shapes, list) else base_shapes
                else:
                    before = None
                for idx, (stmts, target_env) in enumerate(
                        ((node.body, env1), (node.orelse, env2))):
                    if isinstance(shape_obj, Obj):
                        shape_obj.attrs["shapes"] = (
                            list(before) if isinstance(before, list) else before)
                    try:
                        self.exec_block(stmts, target_env, mod, cls)
                    except ReturnEx as r:
                        returned[idx] = True
                        rets.append(r.value)
                    except (BreakEx, ContinueEx, AbortEx):
                        pass
                    if isinstance(shape_obj, Obj):
                        value = shape_obj.attrs.get("shapes")
                        shape_snapshots.append(value)
                concrete = [v for v in rets if v is not None and v is not UNK]
                if concrete:
                    if len(concrete) == 2 and isinstance(concrete[0], list) \
                            and isinstance(concrete[1], list):
                        raise ReturnEx(concrete[0] + concrete[1])
                    raise ReturnEx(concrete[0])
                for k, v in env1.items():
                    if k not in env or env[k] is UNK:
                        env[k] = v
                if isinstance(shape_obj, Obj) and shape_snapshots:
                    merged: List[list] = []
                    for value in shape_snapshots:
                        merged = _merge_shapes(merged, shapes_of(value))
                    if merged:
                        shape_obj.attrs["shapes"] = [
                            s if isinstance(s, (list, tuple)) else [s] for s in merged
                        ]
                    else:
                        shape_obj.attrs["shapes"] = (
                            list(before) if isinstance(before, list) else before)
        elif isinstance(node, ast.Try):
            try:
                self.exec_block(node.body, env, mod, cls)
            except ReturnEx:
                raise
            except (BreakEx, ContinueEx):
                raise
            except Exception:
                pass
            else:
                self.exec_block(node.orelse, env, mod, cls)
            for handler in node.handlers:
                try:
                    self.exec_block(handler.body, env, mod, cls)
                except ReturnEx:
                    raise
                except Exception:
                    pass
            self.exec_block(node.finalbody, env, mod, cls)
        elif isinstance(node, ast.With):
            for item in node.items:
                value = self.eval(item.context_expr, env, mod, cls)
                if item.optional_vars is not None:
                    self.assign_target(item.optional_vars, value, env, mod, cls)
            self.exec_block(node.body, env, mod, cls)
        elif isinstance(node, ast.Break):
            raise BreakEx()
        elif isinstance(node, ast.Continue):
            raise ContinueEx()
        elif isinstance(node, ast.Raise):
            raise AbortEx()
        elif isinstance(node, ast.Pass):
            pass
        elif isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".")[0]
                std = _STDLIB_MODULES.get(alias.name)
                if std is not None:
                    env[asname] = std
                    continue
                loaded = mod.repo.module_by_name(alias.name, mod.path)
                if loaded is not None:
                    env[asname] = loaded
        elif isinstance(node, ast.ImportFrom):
            self._exec_import_from(node, env, mod, cls)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fv = FuncVal(node, mod, cls, _decorators(node))
            if self.depth > 0:
                fv.closure = dict(env)
                fv.closure[node.name] = fv
            env[node.name] = fv
            mod.functions[node.name] = fv
        elif isinstance(node, ast.ClassDef):
            c = ClassVal(node, mod, node.name)
            if self.created_classes is not None:
                self.created_classes.append(c)
            if self.depth > 0:
                c.closure = dict(env)
            for b in node.bases:
                bv = self.eval(b, env, mod, cls)
                if isinstance(bv, ClassVal):
                    c.bases.append(bv)
            fields = []
            class_env = dict(env)
            for st in node.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    c.methods[st.name] = st
                    c.method_decorators[st.name] = _decorators(st)
                elif isinstance(st, ast.Assign):
                    v = self.eval(st.value, class_env, mod, cls)
                    for t in st.targets:
                        if isinstance(t, ast.Name):
                            c.attrs[t.id] = v
                            class_env[t.id] = v
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    name = st.target.id
                    fields.append(name)
                    if st.value is not None:
                        v = self.eval(st.value, class_env, mod, cls)
                        c.attrs[f"__default_{name}"] = v
                        class_env[name] = v
                    else:
                        c.attrs.setdefault(f"__default_{name}", UNK)
                    c.attrs[name] = c.attrs.get(name, UNK)
            if fields:
                c.fields = fields
            env[node.name] = c
            mod.classes[node.name] = c
            mod.attrs[node.name] = c

    def _exec_import_from(self, node: ast.ImportFrom, env, mod, cls):
        modname = node.module or ""
        if node.level == 0 and modname in _STDLIB_MODULES:
            std = _STDLIB_MODULES[modname]
            for alias in node.names:
                if alias.name == "*":
                    if isinstance(std, Module):
                        env.update({k: v for k, v in std.attrs.items()})
                    continue
                env[alias.asname or alias.name] = self.get_attr(std, alias.name)
            return
        loaded = None
        if node.level:
            loaded = mod.repo.load_relative(mod, modname, node.level)
        if loaded is None and modname:
            loaded = mod.repo.module_by_name(modname, mod.path)
        for alias in node.names:
            asname = alias.asname or alias.name
            val = UNK
            if loaded is not None:
                if alias.name == "*":
                    for k, v in loaded.attrs.items():
                        if not k.startswith("_"):
                            env[k] = v
                    continue
                if alias.name in loaded.attrs:
                    val = loaded.attrs[alias.name]
                else:
                    sub = mod.repo.submodule(loaded, alias.name)
                    if sub is not None:
                        val = sub
                    elif modname:
                        sub2 = mod.repo.module_by_name(f"{modname}.{alias.name}", mod.path)
                        if sub2 is not None:
                            val = sub2
            if val is UNK and modname == "baseline":
                sub = mod.repo.module_by_name(f"baseline.{alias.name}", mod.path)
                if sub is not None:
                    val = sub
            if val is UNK and modname and modname not in ("flag_gems", "flaggems_vllm", "torch"):
                cand = mod.path.parent / f"{alias.name}.py"
                if cand.is_file():
                    sub = mod.repo.load(cand)
                    if sub is not None:
                        val = sub
            env[asname] = val

    def assign_target(self, target, value, env, mod, cls):
        if isinstance(target, ast.Name):
            env[target.id] = value
            if self.collector is not None and self.collect_local_shapes:
                _record_instance_shape_name(self.collector, target.id, value)
            return
        if isinstance(target, ast.Attribute):
            base = self.eval(target.value, env, mod, cls)
            if isinstance(base, Obj):
                base.attrs[target.attr] = value
            elif isinstance(base, ClassVal):
                base.attrs[target.attr] = value
            elif isinstance(base, Module):
                base.attrs[target.attr] = value
            if self.collector is not None and target.attr != "shapes":
                _record_instance_shape_name(self.collector, target.attr, value)
            return
        if isinstance(target, ast.Subscript):
            base = self.eval(target.value, env, mod, cls)
            idx = self.eval(target.slice, env, mod, cls)
            try:
                base[idx] = value
            except Exception:
                pass
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (list, tuple)) and len(value) == len(target.elts):
                for t, v in zip(target.elts, value):
                    self.assign_target(t, v, env, mod, cls)


_STDLIB_MODULES = {
    "itertools": itertools,
    "math": math,
    "pathlib": pathlib,
    "os": _OS_PROXY,
    "os.path": _OsPath,
    "yaml": _YAML_PROXY,
}

_BUILTINS = {
    "range": range, "list": list, "tuple": tuple, "dict": dict, "set": set,
    "frozenset": frozenset, "len": len, "sorted": sorted, "reversed": reversed,
    "enumerate": enumerate, "zip": zip, "sum": sum, "min": min, "max": max,
    "abs": abs, "int": int, "float": float, "bool": bool, "str": str,
    "any": any, "all": all, "round": round, "itertools": itertools, "math": math,
    "type": lambda x: x.cls if isinstance(x, Obj) else type(x),
    "product": itertools.product, "chain": itertools.chain,
    "combinations": itertools.combinations, "permutations": itertools.permutations,
    "repeat": itertools.repeat, "islice": itertools.islice, "super": "super",
    "isinstance": isinstance, "hasattr": hasattr, "getattr": getattr,
    "open": lambda path, mode="r", *a, **k: FileObj(path, mode),
    "repr": repr, "list": list,
}


# ---------------------------------------------------------------------------
# source collection


def _load_yaml_map(path: Path) -> Dict[str, dict]:
    try:
        data = yaml.load(path.read_text(), Loader=yaml.CSafeLoader) or {}
    except Exception:
        return {}
    out = {}
    for key, value in data.items():
        if not isinstance(value, dict):
            continue
        entry = {"shapes": []}
        shapes = shapes_of(value.get("shapes"))
        if shapes:
            entry["shapes"] = shapes
        if "shape_desc" in value:
            entry["shape_desc"] = value["shape_desc"]
        out[key] = entry
    return out


def _load_yaml_sources(root: Path) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """(core_shapes.yaml entries, model-profile entries from model(s)_shapes/*.yaml)."""
    core: Dict[str, dict] = {}
    core_path = root / "benchmark" / "core_shapes.yaml"
    if core_path.is_file():
        core = _load_yaml_map(core_path)
    profile: Dict[str, dict] = {}
    for dname in ("models_shapes", "model_shapes"):
        d = root / "benchmark" / dname
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.yaml")):
            for key, entry in _load_yaml_map(path).items():
                if key not in profile:
                    profile[key] = {"shapes": list(entry["shapes"])}
                else:
                    seen = {_shape_key(s) for s in profile[key]["shapes"]}
                    for shape in entry["shapes"]:
                        if _shape_key(shape) not in seen:
                            seen.add(_shape_key(shape))
                            profile[key]["shapes"].append(shape)
                if "shape_desc" in entry and "shape_desc" not in profile[key]:
                    profile[key]["shape_desc"] = entry["shape_desc"]
    return core, profile


def _merge_shapes(*groups) -> List[list]:
    out, seen = [], set()
    for group in groups:
        for shape in group or []:
            key = _shape_key(shape)
            if key not in seen:
                seen.add(key)
                out.append(shape)
    # A scalar written beside sequence shapes (e.g. (65535) missing its comma)
    # is a one-dimensional shape; keep upstream's tuple(shape) contract intact.
    if any(isinstance(s, (list, tuple)) for s in out) \
            and any(not isinstance(s, (list, tuple)) for s in out):
        out = [[s] if not isinstance(s, (list, tuple)) else s for s in out]
    return out


def _shape_sig(shape):
    if isinstance(shape, list):
        kinds = tuple(sorted({_elem_kind(x) for x in shape}))
        return (len(shape), kinds)
    return ("scalar", _elem_kind(shape))


def _elem_kind(value):
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "num"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    if value is None:
        return "none"
    return "other"


def _compatible(shape, existing_shapes) -> bool:
    if not existing_shapes:
        return True
    sig = _shape_sig(shape)
    return any(_shape_sig(other) == sig for other in existing_shapes)


def _method_reads_yaml(node) -> bool:
    src = ast.unparse(node)
    if "_get_shape_config_keys" in src or "SHAPE_CONFIG_KEYS" in src:
        return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "yaml":
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in ("safe_load", "load"):
            if isinstance(sub.value, ast.Name) and sub.value.id == "yaml":
                return True
    return False


def _method_owner(cls: ClassVal, name: str) -> Optional[ClassVal]:
    for c in _class_mro(cls):
        if name in c.methods:
            return c
    return None


def _is_base_benchmark(owner: Optional[ClassVal]) -> bool:
    return owner is not None and owner.module.path.name == "base.py" \
        and owner.name == "Benchmark"


class ClassProbe:
    """Shape sources of one benchmark class, probed once."""

    def __init__(self, cls: ClassVal):
        self.cls = cls
        self.config_keys: List[str] = []
        for c in _class_mro(cls):
            keys = c.attrs.get("SHAPE_CONFIG_KEYS")
            if isinstance(keys, (list, tuple)):
                self.config_keys = [k for k in keys if isinstance(k, str)]
                if self.config_keys:
                    break
        self.init_attrs: Dict[str, object] = {}
        self.init_self_shapes: List[list] = []
        self.init_other_shapes: List[list] = []
        self.init_config_shapes: List[list] = []
        self.own_attrs_shapes: List[list] = []
        self.default_shapes: List[list] = []
        self.base_default_shapes: List[list] = []
        self.set_owner: Optional[ClassVal] = None
        self.set_calls_super = False
        self.has_custom_set = False
        self.set_noop = False
        self.set_reads_yaml = False
        self.super_uses_yaml = False
        self.more_shapes: List[list] = []
        self.iter_owner: Optional[ClassVal] = None
        self.iter_reads_shapes = True
        self.iter_shapes: List[list] = []
        self.iter_uses_default_shapes = False

        self._probe()

    def _probe(self) -> None:
        cls = self.cls
        interp = Interp()
        obj = Obj(cls, {"shapes": []})
        init_owner = _method_owner(cls, "__init__")
        if init_owner is not None:
            col = Collector()
            pint = Interp(collector=col)
            try:
                pint.call_function(
                    FuncVal(init_owner.methods["__init__"], init_owner.module, init_owner),
                    [], {}, init_owner.module, cls=init_owner, bound=obj)
            except (ReturnEx, AbortEx):
                pass
            except Exception:
                pass
            self.init_attrs = dict(obj.attrs)
            self.init_self_shapes = shapes_of(obj.attrs.get("shapes", []))
            for name, value in obj.attrs.items():
                if name != "shapes" and _is_shape_name(name) \
                        and not _singular_shape_name(name):
                    self.init_other_shapes = _merge_shapes(
                        self.init_other_shapes, shapes_of(value))
            # locals assigned to shape-like names inside __init__
            self.init_other_shapes = _merge_shapes(self.init_other_shapes, col.shapes)

        for name, value in cls.attrs.items():
            if name.startswith("__default_"):
                continue
            if _is_shape_name(name):
                self.own_attrs_shapes = _merge_shapes(
                    self.own_attrs_shapes, shapes_of(value))
        for c in _class_mro(cls):
            if "DEFAULT_SHAPES" in c.attrs:
                self.default_shapes = _merge_shapes(shapes_of(c.attrs["DEFAULT_SHAPES"]))
                break
        for c in _class_mro(cls):
            if c.name == "Benchmark" and "DEFAULT_SHAPES" in c.attrs:
                self.base_default_shapes = _merge_shapes(
                    shapes_of(c.attrs["DEFAULT_SHAPES"]))
                break

        self.set_owner = _method_owner(cls, "set_shapes")
        self.has_custom_set = self.set_owner is not None and not _is_base_benchmark(self.set_owner)
        if self.has_custom_set:
            node = self.set_owner.methods["set_shapes"]
            src = ast.unparse(node)
            body = [st for st in node.body
                    if not (isinstance(st, ast.Expr)
                            and isinstance(st.value, ast.Constant)
                            and isinstance(st.value.value, str))]
            self.set_noop = not body or all(isinstance(st, ast.Pass) for st in body)
            self.set_calls_super = "super().set_shapes" in src
            self.set_reads_yaml = _method_reads_yaml(node)
            if self.set_calls_super:
                # does the super set_shapes read the yaml instead of base defaults?
                mro = _class_mro(cls)
                try:
                    idx = mro.index(self.set_owner)
                except ValueError:
                    idx = -1
                for c in (mro[idx + 1:] if idx >= 0 else []):
                    if "set_shapes" in c.methods:
                        parent = c
                        if not _is_base_benchmark(parent):
                            self.super_uses_yaml = _method_reads_yaml(
                                parent.methods["set_shapes"])
                        break

        iu_owner = _method_owner(cls, "init_user_config")
        if iu_owner is not None and not (
                iu_owner.module.path.name == "base.py"
                and iu_owner.name == "Benchmark"):
            for st in ast.walk(iu_owner.methods["init_user_config"]):
                if not isinstance(st, ast.Assign):
                    continue
                if not any(isinstance(t, ast.Attribute) and t.attr == "shapes"
                           and isinstance(t.value, ast.Name) and t.value.id == "self"
                           for t in st.targets):
                    continue
                try:
                    val = Interp().eval(st.value, iu_owner.module.attrs,
                                        iu_owner.module, iu_owner)
                except Exception:
                    continue
                self.init_config_shapes = _merge_shapes(
                    self.init_config_shapes, shapes_of(val))

        more_owner = _method_owner(cls, "set_more_shapes")
        if more_owner is not None and not _is_base_benchmark(more_owner):
            mobj = Obj(cls)
            mobj.attrs.update(self.init_attrs)
            initial_self = shapes_of(mobj.attrs.get("shapes", []))
            col = Collector()
            mint = Interp(collector=col)
            try:
                res = mint.call_function(
                    FuncVal(more_owner.methods["set_more_shapes"], more_owner.module, more_owner),
                    [], {}, more_owner.module, cls=more_owner, bound=mobj)
            except (ReturnEx, AbortEx) as r:
                res = r.value if isinstance(r, ReturnEx) else UNK
            except Exception:
                res = UNK
            more = shapes_of(res)
            final_self = shapes_of(mobj.attrs.get("shapes", []))
            if final_self != initial_self:
                more = _merge_shapes(more, final_self)
            for name, value in mobj.attrs.items():
                if name != "shapes" and _is_shape_name(name) \
                        and not _singular_shape_name(name):
                    more = _merge_shapes(more, shapes_of(value))
            self.more_shapes = more

        self.iter_owner = _method_owner(cls, "get_input_iter")
        if self.iter_owner is not None:
            node = self.iter_owner.methods["get_input_iter"]
            src = ast.unparse(node)
            self.iter_reads_shapes = (
                "self.shapes" in src or "super().get_input_iter" in src
                or "self.get_case_iter" in src
            )
            self.iter_uses_default_shapes = "DEFAULT_SHAPES" in src
            if not self.iter_reads_shapes:
                iobj = Obj(cls)
                iobj.attrs.update(self.init_attrs)
                col = Collector()
                iint = Interp(collector=col, record_attrs=True)
                try:
                    iint.call_function(
                        FuncVal(node, self.iter_owner.module, self.iter_owner),
                        [UNK], {}, self.iter_owner.module,
                        cls=self.iter_owner, bound=iobj)
                except (ReturnEx, AbortEx):
                    pass
                except Exception:
                    pass
                self.iter_shapes = _merge_shapes(col.shapes)
                for name, value in iobj.attrs.items():
                    if name != "shapes" and _is_shape_name(name) \
                            and not _singular_shape_name(name):
                        self.iter_shapes = _merge_shapes(self.iter_shapes, shapes_of(value))
                # Hardcoded `for shape in [...]` loops do not touch self.shapes;
                # collect their literal/list iterables directly.
                for sub in ast.walk(node):
                    if not isinstance(sub, ast.For):
                        continue
                    try:
                        val = Interp().eval(sub.iter, self.iter_owner.module.attrs,
                                            self.iter_owner.module, self.iter_owner)
                    except Exception:
                        continue
                    shapes = shapes_of(val)
                    if shapes:
                        self.iter_shapes = _merge_shapes(self.iter_shapes, shapes)

    def run_set_shapes(self, initial: List[list], op: Optional[str] = None) -> List[list]:
        owner = self.set_owner
        if owner is None:
            return list(initial)
        obj = Obj(self.cls)
        obj.attrs.update(self.init_attrs)
        if op:
            obj.attrs["op_name"] = op
        obj.attrs["shapes"] = [list(s) if isinstance(s, list) else s for s in initial]
        col = Collector()
        interp = Interp(collector=col, stub_super_set_shapes=True,
                        record_self_shapes=True, self_shapes_baseline=initial,
                        collect_local_shapes=False)
        node = owner.methods["set_shapes"]
        pos = list(getattr(node.args, "posonlyargs", [])) + list(node.args.args)
        call_args = []
        if len(pos) > 1 or node.args.vararg:
            core = owner.module.repo.root / "benchmark" / "core_shapes.yaml"
            if core.is_file():
                call_args = [str(core)]
        try:
            res = interp.call_function(
                FuncVal(node, owner.module, owner),
                call_args, {}, owner.module, cls=owner, bound=obj)
        except ReturnEx as r:
            res = r.value
        except AbortEx:
            res = UNK
        except Exception:
            res = UNK
        final = shapes_of(obj.attrs.get("shapes", []))
        if not final:
            final = shapes_of(res)
        return _merge_shapes(col.shapes, final)

    def hardcoded_iterator_shapes(self) -> List[list]:
        shapes = _merge_shapes(self.iter_shapes, self.init_other_shapes)
        if self.iter_uses_default_shapes:
            shapes = _merge_shapes(shapes, self.default_shapes)
        return shapes


def _yaml_lookup(probe: ClassProbe, key: str, core: Dict[str, dict]) -> List[list]:
    """Upstream Benchmark.set_shapes: key -> MRO class name -> DEFAULT_SHAPES; an
    entry without `shapes` (shape_desc only) still stops the fallback chain."""
    if key in core:
        return list(core[key].get("shapes") or probe.default_shapes)
    for c in _class_mro(probe.cls):
        if c.name in core:
            return list(core[c.name].get("shapes") or probe.default_shapes)
    return list(probe.default_shapes)


def _drop_unresolved_custom(probe: ClassProbe, shapes: List[list]) -> List[list]:
    """A custom set_shapes() that we could not evaluate (or that only leaves the
    inherited Benchmark default) must not be written as if it were that class's
    shape definition: doing so would override its real, source-defined shapes."""
    if not probe.has_custom_set:
        return shapes
    if not shapes:
        return []
    if _is_generic_default(shapes, probe.base_default_shapes):
        # A subclass that calls super().set_shapes() and filters it can
        # legitimately leave the base defaults (or a subset); only an
        # override that bypasses super and leaves the inherited list was
        # unresolvable.
        return shapes if probe.set_calls_super else []
    return shapes


def _core_entry_for(probe: ClassProbe, op: Optional[str],
                    core: Dict[str, dict]) -> Optional[dict]:
    # Direct config keys (e.g. mm, w8a8_block_fp8_matmul) first; fallback
    # class-named keys (BlasBenchmark) come after the probe's own MRO keys so
    # a class with its own core entry is not shadowed by a fallback schema.
    direct = [k for k in probe.config_keys if not k.endswith("Benchmark")]
    fallback = [k for k in probe.config_keys if k.endswith("Benchmark")]
    keys = list(direct)
    if op:
        keys.append(op)
    keys.extend(c.name for c in _class_mro(probe.cls) if c.name != "Benchmark")
    keys.extend(fallback)
    for key in keys:
        entry = core.get(key)
        if entry and entry.get("shapes"):
            return entry
    return None


def _resolve_op_shapes(probe: ClassProbe, op: str,
                       core: Dict[str, dict]) -> List[list]:
    if probe.init_config_shapes:
        return probe.init_config_shapes
    if probe.has_custom_set and probe.set_noop:
        if probe.init_self_shapes and not _is_generic_default(
                probe.init_self_shapes, probe.base_default_shapes):
            return probe.init_self_shapes
        return []
    if not probe.iter_reads_shapes:
        hard = probe.hardcoded_iterator_shapes()
        if hard:
            return _drop_unresolved_custom(probe, hard)
    if probe.has_custom_set:
        if probe.set_reads_yaml:
            entry = _core_entry_for(probe, op, core)
            if entry and entry.get("shapes"):
                return list(entry["shapes"])
            initial = list(probe.default_shapes) or \
                _merge_shapes(probe.init_self_shapes, probe.init_other_shapes)
            cand = probe.run_set_shapes(initial, op)
            base_def = {_shape_key(s) for s in probe.base_default_shapes}
            if cand and (not probe.default_shapes
                         or {_shape_key(s) for s in cand} != base_def):
                return _drop_unresolved_custom(probe, cand)
            return _drop_unresolved_custom(
                probe, list(probe.default_shapes) or cand)
        if probe.set_calls_super:
            if probe.super_uses_yaml:
                base = list(probe.default_shapes) or _yaml_lookup(probe, op, core)
                initial = base
            else:
                base = _yaml_lookup(probe, op, core)
                initial = _merge_shapes(base, probe.more_shapes)
            shapes = probe.run_set_shapes(initial, op)
            return _drop_unresolved_custom(probe, shapes or initial)
        initial = list(probe.init_self_shapes)
        shapes = probe.run_set_shapes(initial, op)
        return _drop_unresolved_custom(probe, shapes)
    base = _yaml_lookup(probe, op, core)
    return _merge_shapes(base, probe.more_shapes)


def _resolve_class_shapes(probe: ClassProbe, core: Dict[str, dict]) -> List[list]:
    cls = probe.cls
    if probe.init_config_shapes:
        return probe.init_config_shapes
    if probe.has_custom_set and probe.set_noop:
        if probe.init_self_shapes and not _is_generic_default(
                probe.init_self_shapes, probe.base_default_shapes):
            return probe.init_self_shapes
        return []
    if not probe.iter_reads_shapes:
        hard = probe.hardcoded_iterator_shapes()
        if hard:
            return _drop_unresolved_custom(probe, hard)
    entry = None
    for key in list(probe.config_keys) + [cls.name]:
        candidate = core.get(key)
        if candidate and candidate.get("shapes"):
            entry = candidate
            break
    class_base = (list(entry.get("shapes") or probe.default_shapes)
                  if entry is not None else [])
    if probe.has_custom_set:
        if class_base:
            # An explicit class entry in core_shapes.yaml is source-defined.
            if probe.set_reads_yaml:
                cand = probe.run_set_shapes(_merge_shapes(probe.default_shapes, class_base))
                return _merge_shapes(class_base, cand)
        if probe.set_reads_yaml:
            initial = _merge_shapes(probe.default_shapes, class_base)
            cand = probe.run_set_shapes(initial)
            base_def = {_shape_key(s) for s in probe.base_default_shapes}
            if cand and (not probe.default_shapes
                         or {_shape_key(s) for s in cand} != base_def):
                return _drop_unresolved_custom(
                    probe, _merge_shapes(class_base, cand))
            return _drop_unresolved_custom(
                probe, _merge_shapes(class_base, probe.default_shapes or cand))
        if probe.set_calls_super:
            if probe.super_uses_yaml:
                base = list(probe.default_shapes) or class_base
                initial = base
            else:
                base = class_base or list(probe.default_shapes)
                initial = _merge_shapes(base, probe.more_shapes)
            shapes = probe.run_set_shapes(initial)
            return _drop_unresolved_custom(probe, shapes or initial)
        initial = list(probe.init_self_shapes)
        shapes = probe.run_set_shapes(initial)
        return _drop_unresolved_custom(probe, _merge_shapes(class_base, shapes))
    base = class_base or list(probe.default_shapes)
    return _merge_shapes(base, probe.more_shapes)


def _resolve_callee_class(func, mod: Module, interp: Interp) -> Optional[ClassVal]:
    if isinstance(func, ast.Name):
        val = mod.attrs.get(func.id, UNK)
        return val if isinstance(val, ClassVal) else None
    if isinstance(func, ast.Attribute):
        base = interp.eval(func.value, mod.attrs, mod, None)
        if isinstance(base, (Module, ClassVal)):
            val = interp.get_attr(base, func.attr)
            return val if isinstance(val, ClassVal) else None
    return None


def _class_init_op_names(cls: ClassVal) -> Set[str]:
    names = set()
    for c in _class_mro(cls):
        if "__init__" not in c.methods:
            continue
        for sub in ast.walk(c.methods["__init__"]):
            if not isinstance(sub, ast.Call):
                continue
            f = sub.func
            is_super_init = (
                isinstance(f, ast.Attribute) and f.attr == "__init__"
                and isinstance(f.value, ast.Call)
                and isinstance(f.value.func, ast.Name) and f.value.func.id == "super")
            if not is_super_init:
                continue
            interp = Interp()
            for kw in sub.keywords:
                if kw.arg == "op_name":
                    v = interp.eval(kw.value, c.module.attrs, c.module, c)
                    if isinstance(v, str):
                        names.add(v)
            if sub.args:
                v = interp.eval(sub.args[0], c.module.attrs, c.module, c)
                if isinstance(v, str):
                    names.add(v)
    return names


def _string_candidates(node, mod: Module, interp: Interp,
                       env: Optional[dict] = None) -> Set[str]:
    v = interp.eval(node, env if env is not None else mod.attrs, mod, None)
    if isinstance(v, str):
        return {v}
    if isinstance(node, ast.IfExp):
        return _string_candidates(node.body, mod, interp, env) | \
            _string_candidates(node.orelse, mod, interp, env)
    if isinstance(node, ast.Attribute):
        base = interp.eval(node.value, env if env is not None else mod.attrs, mod, None)
        if isinstance(base, Module):
            name = base.attrs.get("OP_NAME")
            if isinstance(name, str):
                return {name}
    return set()


def _op_names_from_call(node: ast.Call, cls: ClassVal, mod: Module,
                        interp: Interp, index: RepoIndex,
                        env: Optional[dict] = None) -> Set[str]:
    for kw in node.keywords:
        if kw.arg == "op_name":
            return _string_candidates(kw.value, mod, interp, env)
    init_node = None
    for c in _class_mro(cls):
        if "__init__" in c.methods:
            init_node = c.methods["__init__"]
            break
    if init_node is not None:
        args = list(init_node.args.posonlyargs) + list(init_node.args.args)
        if args and args[0].arg in ("self", "cls"):
            args = args[1:]
        for i, a in enumerate(args):
            if a.arg == "op_name":
                if i < len(node.args):
                    return _string_candidates(node.args[i], mod, interp, env)
                break
    return set()


_HARNESS_FILES = {"test_benchmark_case_api.py"}
CLASS_ENTRY_FIRST = {"LayernormBenchmark"}


class RepoShapes:
    def __init__(self, label: str, root: Path):
        self.label = label
        self.root = root
        self.core_yaml: Dict[str, dict] = {}
        self.profile_yaml: Dict[str, dict] = {}
        self.op_shapes: Dict[str, List[list]] = {}
        self.class_key_shapes: Dict[str, List[list]] = {}
        self.class_names: Set[str] = set()
        self.op_names_for_class: Dict[ClassVal, Set[str]] = {}
        self.classes_for_op: Dict[str, Set[ClassVal]] = {}
        self.unmapped_classes: List[ClassVal] = []
        self.by_key: Dict[str, dict] = {}
        self.class_objs: List[ClassVal] = []


def _key_strings(node) -> Set[str]:
    """String keys in a SHAPE_CONFIG_KEYS expression (not vendor names in tests)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        return _key_strings(node.body) | _key_strings(node.orelse)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out = set()
        for e in node.elts:
            out |= _key_strings(e)
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _key_strings(node.left) | _key_strings(node.right)
    return set()


def _collect_test_shape_sources(modules: List[Module]) -> List[Tuple[str, Optional[ClassVal], List[list]]]:
    """Shapes assigned in test functions (`bench.shapes = [...]`), mapped to the
    benchmark op_name/class created in the same function."""
    out: List[Tuple[str, Optional[ClassVal], List[list]]] = []
    for mod in modules:
        if mod.path.name in _HARNESS_FILES:
            continue
        for fn in mod.tree.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # Local variables defined in the test body (e.g. custom_shapes) are
            # common inputs to benchmark constructors and `.shapes = ...`.
            local: Dict[str, object] = {}
            assigns_nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)]
            for node in sorted(assigns_nodes,
                               key=lambda n: (getattr(n, "lineno", 0),
                                              getattr(n, "col_offset", 0))):
                try:
                    val = Interp().eval(node.value, local, mod, None)
                except Exception:
                    continue
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        local[tgt.id] = val
            assigns = []
            for node in assigns_nodes:
                for tgt in node.targets:
                    if not (isinstance(tgt, ast.Attribute) and tgt.attr == "shapes"):
                        continue
                    if isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                        continue
                    try:
                        val = Interp().eval(node.value, local, mod, None)
                    except Exception:
                        continue
                    shapes = shapes_of(val)
                    if shapes:
                        assigns.append(shapes)
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                for kw in node.keywords:
                    if kw.arg is None or not _is_shape_name(kw.arg):
                        continue
                    try:
                        val = Interp().eval(kw.value, local, mod, None)
                    except Exception:
                        continue
                    shapes = shapes_of(val)
                    if shapes:
                        assigns.append(shapes)
            if not assigns:
                continue
            interp = Interp()
            pairs: List[Tuple[ClassVal, str]] = []
            seen_pairs = set()
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                cls = _resolve_callee_class(node.func, mod, interp)
                if cls is None:
                    continue
                for op in _op_names_from_call(node, cls, mod, interp, None, local):
                    if (id(cls), op) not in seen_pairs:
                        seen_pairs.add((id(cls), op))
                        pairs.append((cls, op))
            for shapes in assigns:
                if pairs:
                    for cls, op in pairs:
                        out.append((op, cls, shapes))
                else:
                    out.append(("", None, shapes))
    return out


def _is_generic_default(shapes: List[list], base_default: List[list]) -> bool:
    if not shapes or not base_default:
        return False
    return {_shape_key(s) for s in shapes} == {_shape_key(s) for s in base_default}


def _base_defaults_of(cls: ClassVal) -> List[list]:
    for c in _class_mro(cls):
        if c.name == "Benchmark" and "DEFAULT_SHAPES" in c.attrs:
            return _merge_shapes(shapes_of(c.attrs["DEFAULT_SHAPES"]))
    return []


def _build_class_keys(out: RepoShapes, class_resolved: Dict[int, List[list]],
                      test_sources) -> None:
    by_name: Dict[str, List[Tuple[ClassVal, List[list]]]] = {}
    for cls in out.class_objs:
        shapes = list(class_resolved.get(id(cls), []))
        by_name.setdefault(cls.name, []).append((cls, shapes))
    # attach test-assigned shapes to the class that created the bench
    test_classes = {id(cls) for _op, cls, _sh in test_sources if cls is not None}
    for name, items in by_name.items():
        by_name[name] = [
            (c, [] if id(c) in test_classes
             and _is_generic_default(sh, _base_defaults_of(c)) else sh)
            for c, sh in items]
    for _op, cls, shapes in test_sources:
        if cls is None:
            continue
        for name, items in by_name.items():
            for i, (c, existing) in enumerate(items):
                if c is cls:
                    by_name[name][i] = (c, _merge_shapes(existing, shapes))
                    break
    for name, items in by_name.items():
        nonempty = [(c, sh) for c, sh in items if sh]
        # A class with no shape definitions of its own simply inherits the base
        # DEFAULT_SHAPES; that needs no class entry unless core_shapes defines one.
        nonempty = [
            (c, sh) for c, sh in nonempty
            if name in out.core_yaml
            or not _is_generic_default(sh, _base_defaults_of(c))
        ]
        if not nonempty:
            continue
        if len(nonempty) > 1:
            # Same class name defined in several modules with different shape
            # lists: the class key is ambiguous, so the op_name keys drive the
            # benchmarks and the class key is left out (unless it is an explicit
            # core_shapes key, which the repo itself defines).
            shape_sets = [{_shape_key(s) for s in sh} for _, sh in nonempty]
            if name not in out.core_yaml and any(
                    shape_sets[0] != other for other in shape_sets[1:]):
                continue
        shapes: List[list] = []
        for _, sh in nonempty:
            shapes = _merge_shapes(shapes, sh)
        out.class_key_shapes[name] = shapes


def collect_repo(label: str, root: Path, *, include_profiles: bool = True) -> RepoShapes:
    root = Path(root)
    index = RepoIndex(label, root)
    out = RepoShapes(label, root)
    out.core_yaml, out.profile_yaml = _load_yaml_sources(root)

    bench = root / "benchmark"
    modules: List[Module] = []
    if bench.is_dir():
        for path in sorted(bench.rglob("*.py")):
            if "deprecated" in path.parts or path.name in _HARNESS_FILES:
                continue
            mod = index.load(path)
            if mod is not None:
                modules.append(mod)

    class_defs: List[ClassVal] = []
    for mod in modules:
        for cname, cls in list(mod.classes.items()):
            class_defs.append(cls)
            out.class_names.add(cname)

    # op_name attribution: each call site resolved once
    call_ops: Dict[int, Set[str]] = {}
    for mod in modules:
        interp = Interp()
        for node in ast.walk(mod.tree):
            if not isinstance(node, ast.Call):
                continue
            cls = _resolve_callee_class(node.func, mod, interp)
            if cls is None:
                continue
            for op in _op_names_from_call(node, cls, mod, interp, index):
                call_ops.setdefault(id(cls), set()).add(op)

    # SHAPE_CONFIG_KEYS are alternate yaml keys read by a benchmark. Add each
    # as a shape key for its class unless it is already a real op name (a shared
    # key like w8a8_block_matmul belongs to the benchmark that defines it).
    real_ops = {op for ops in call_ops.values() for op in ops}
    for cls in class_defs:
        for st in cls.node.body:
            if isinstance(st, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "SHAPE_CONFIG_KEYS"
                    for t in st.targets):
                for key in _key_strings(st.value):
                    if key not in out.class_names and key not in real_ops:
                        call_ops.setdefault(id(cls), set()).add(key)

    # classes defined inside test/helper functions
    nested_seen = {id(c) for c in class_defs}
    for mod in modules:
        for node in mod.tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(isinstance(n, ast.ClassDef) for n in ast.walk(node)):
                continue
            interp = Interp(created=[], created_classes=[])
            try:
                interp.call_function(FuncVal(node, mod), [], {}, mod)
            except (ReturnEx, BreakEx, ContinueEx, AbortEx):
                pass
            except Exception:
                pass
            for cls in interp.created_classes or []:
                if id(cls) not in nested_seen:
                    nested_seen.add(id(cls))
                    class_defs.append(cls)
                    out.class_names.add(cls.name)
            for cls, op in interp.created or []:
                call_ops.setdefault(id(cls), set()).add(op)

    probes: Dict[int, ClassProbe] = {}
    for cls in class_defs:
        out.class_objs.append(cls)
        probe = ClassProbe(cls)
        probes[id(cls)] = probe
        names = set(call_ops.get(id(cls), ()))
        names.update(_class_init_op_names(cls))
        if names:
            out.op_names_for_class[cls] = names
            for op in names:
                out.classes_for_op.setdefault(op, set()).add(cls)
        else:
            out.unmapped_classes.append(cls)

    # resolved shapes per class for its class-name key and per op
    class_resolved: Dict[int, List[list]] = {}
    for cls in out.class_objs:
        class_resolved[id(cls)] = _resolve_class_shapes(probes[id(cls)], out.core_yaml)

    test_sources = _collect_test_shape_sources(modules)
    _build_class_keys(out, class_resolved, test_sources)

    # add per-op class shapes; build op keys with schema-compatible primary
    op_class_resolved: Dict[str, Dict[int, List[list]]] = {}
    for op, classes in out.classes_for_op.items():
        op_class_resolved[op] = {}
        for cls in classes:
            op_class_resolved[op][id(cls)] = _resolve_op_shapes(
                probes[id(cls)], op, out.core_yaml)
    # temporary reuse class_objs / classes_for_op via _build_op_keys needs lookup
    # store resolved by class on a side map used by _build_op_keys below
    out._class_resolved_op = op_class_resolved  # type: ignore[attr-defined]
    _build_op_keys_resolved(out, class_resolved, op_class_resolved, test_sources,
                            include_profiles, probes)

    # final entries
    by_key: Dict[str, dict] = {}
    for key, entry in out.core_yaml.items():
        if entry.get("shape_desc"):
            by_key.setdefault(key, {})["shape_desc"] = entry["shape_desc"]
    for key, shapes in out.class_key_shapes.items():
        if not shapes:
            continue
        item = by_key.setdefault(key, {})
        item["shapes"] = _merge_shapes(item.get("shapes"), shapes)
    for key, shapes in out.op_shapes.items():
        if not shapes:
            continue
        item = by_key.setdefault(key, {})
        if item.get("shapes"):
            # op key and class key share a name: keep compatible shapes
            existing = item["shapes"]
            sigs = {_shape_sig(s) for s in existing}
            extra = [s for s in shapes if _shape_sig(s) in sigs]
            item["shapes"] = _merge_shapes(existing, extra)
        else:
            item["shapes"] = list(shapes)
    out.by_key = {k: v for k, v in by_key.items() if v.get("shapes")}
    return out


def _build_op_keys_resolved(out: RepoShapes, class_resolved: Dict[int, List[list]],
                            op_class_resolved: Dict[str, Dict[int, List[list]]],
                            test_sources, include_profiles: bool,
                            probes: Optional[Dict[int, ClassProbe]] = None) -> None:
    by_op: Dict[str, List[Tuple[ClassVal, List[list]]]] = {}
    for op, mapping in op_class_resolved.items():
        for cls in out.class_objs:
            if id(cls) in mapping:
                by_op.setdefault(op, []).append((cls, mapping[id(cls)]))
    test_by_op: Dict[str, List[Tuple[Optional[ClassVal], List[list]]]] = {}
    for op, cls, shapes in test_sources:
        if op:
            test_by_op.setdefault(op, []).append((cls, shapes))

    all_keys = set(out.core_yaml) | set(out.profile_yaml) | set(by_op) | set(test_by_op)
    for op in sorted(all_keys):
        core_entry = out.core_yaml.get(op)
        core_shapes = list(core_entry.get("shapes") or []) if core_entry else []
        profile_shapes = list((out.profile_yaml.get(op) or {}).get("shapes") or []) \
            if include_profiles else []
        extra_items = [(c, sh) for c, sh in test_by_op.get(op, []) if sh]
        extra_classes = {id(c) for c, _ in extra_items if c is not None}
        class_items = [
            (c, sh) for c, sh in by_op.get(op, [])
            if sh and c.name not in CLASS_ENTRY_FIRST
            and not (id(c) in extra_classes
                     and _is_generic_default(sh, _base_defaults_of(c)))
        ]

        shapes: List[list] = []
        primary_sigs: Set[tuple] = set()
        if core_shapes:
            shapes = list(core_shapes)
            primary_sigs = {_shape_sig(s) for s in shapes}
            ordered = sorted(class_items, key=lambda it: (it[0].module.path.name, it[0].name))
            for _c, sh in ordered:
                if {_shape_sig(s) for s in sh} & primary_sigs:
                    shapes = _merge_shapes(shapes, sh)
            for _c, sh in extra_items:
                if {_shape_sig(s) for s in sh} & primary_sigs:
                    shapes = _merge_shapes(shapes, sh)
            shapes = _merge_shapes(
                shapes, [s for s in profile_shapes if _shape_sig(s) in primary_sigs])
        else:
            primary = None
            if class_items:
                primary = max(
                    sorted(class_items, key=lambda it: (it[0].module.path.name, it[0].name)),
                    key=lambda it: len(it[1]))
            if primary is not None:
                shapes = list(primary[1])
                primary_sigs = {_shape_sig(s) for s in shapes}
                ordered = sorted(class_items, key=lambda it: (it[0].module.path.name, it[0].name))
                for c, sh in ordered:
                    if c is primary[0]:
                        continue
                    if {_shape_sig(s) for s in sh} & primary_sigs:
                        shapes = _merge_shapes(shapes, sh)
                        primary_sigs |= {_shape_sig(s) for s in sh}
                for _c, sh in extra_items:
                    if {_shape_sig(s) for s in sh} & primary_sigs:
                        shapes = _merge_shapes(shapes, sh)
                shapes = _merge_shapes(
                    shapes, [s for s in profile_shapes if _shape_sig(s) in primary_sigs])
            elif extra_items:
                primary = max(extra_items, key=lambda it: len(it[1]))
                shapes = list(primary[1])
                primary_sigs = {_shape_sig(s) for s in shapes}
                for _c, sh in extra_items:
                    if {_shape_sig(s) for s in sh} & primary_sigs:
                        shapes = _merge_shapes(shapes, sh)
                shapes = _merge_shapes(
                    shapes, [s for s in profile_shapes if _shape_sig(s) in primary_sigs])
            elif profile_shapes:
                shapes = list(profile_shapes)
        if shapes:
            out.op_shapes[op] = _merge_shapes(out.op_shapes.get(op), shapes)


def merge_repo_entries(repos: Dict[str, RepoShapes],
                       order: Sequence[str] = ("main", "vllm")) -> Dict[str, dict]:
    """Merge the per-repo key maps; incompatible same-name keys are repo-scoped."""
    labels = [l for l in order if l in repos]
    if len(labels) == 1:
        out = {}
        for key, entry in repos[labels[0]].by_key.items():
            out[key] = {"shapes": list(entry["shapes"])}
            if entry.get("shape_desc"):
                out[key]["shape_desc"] = entry["shape_desc"]
        return out
    first = repos[labels[0]]
    out: Dict[str, dict] = {}
    for key, entry in first.by_key.items():
        out[key] = {"shapes": list(entry["shapes"])}
        if entry.get("shape_desc"):
            out[key]["shape_desc"] = entry["shape_desc"]
    for label in labels[1:]:
        other = repos[label]
        for key, entry in other.by_key.items():
            shapes = entry["shapes"]
            if key not in out:
                item = {"shapes": list(shapes)}
                if entry.get("shape_desc"):
                    item["shape_desc"] = entry["shape_desc"]
                out[key] = item
                continue
            cur = out[key]["shapes"]
            keys_a = {_shape_key(s) for s in cur}
            keys_b = {_shape_key(s) for s in shapes}
            if keys_a != keys_b:
                scoped = f"{label}:{key}"
                item = {"shapes": list(shapes)}
                if entry.get("shape_desc"):
                    item["shape_desc"] = entry["shape_desc"]
                out[scoped] = item
            if entry.get("shape_desc") and "shape_desc" not in out[key]:
                out[key]["shape_desc"] = entry["shape_desc"]
    return out


def _shape_cost(shape) -> int:
    """Rough per-shape work estimate.

    Tensor dimensions are multiplied; bool flags, strings and float params
    (eps, ratios) are ignored. A shape that embeds nested shape lists (multiple
    tensors or (input_shape, normalized_shape, eps) configs) adds the nested
    tensors' costs, multiplied by any leading scalar dimensions."""
    def dim(value):
        if isinstance(value, bool) or isinstance(value, float) \
                or isinstance(value, str) or value is None:
            return 1
        if isinstance(value, int):
            return value if value > 0 else 0
        return 1

    if not isinstance(shape, (list, tuple)):
        return dim(shape)
    nested = [x for x in shape if isinstance(x, (list, tuple))]
    scalars = [x for x in shape if not isinstance(x, (list, tuple))]
    if nested:
        total = sum(_shape_cost(x) for x in nested)
        scale = 1
        for x in scalars:
            factor = dim(x)
            if factor == 0:
                return 0
            scale *= factor
        return total * scale
    out = 1
    for x in scalars:
        factor = dim(x)
        if factor == 0:
            return 0
        out *= factor
    return out


SINGLE_SHAPE_BUDGET = 2 ** 24


def pick_single_shape(shapes: Sequence[list], budget: int = SINGLE_SHAPE_BUDGET):
    """One representative, comparatively cheap shape from a key's shape list.

    Picks the largest shape whose estimated work is within `budget`; if every
    shape is larger, the smallest one. Deterministic: original order breaks ties,
    and zero-size shapes are avoided when any positive one exists."""
    if not shapes:
        return None
    scored = [(_shape_cost(s), i, s) for i, s in enumerate(shapes)]
    positive = [item for item in scored if item[0] > 0]
    pool = positive or scored
    under = [item for item in pool if item[0] <= budget]
    if under:
        return max(under, key=lambda item: (item[0], -item[1]))[2]
    return min(pool, key=lambda item: (item[0], item[1]))[2]
