#!/usr/bin/env python3
"""Rebuild the batch op inventory and rebuild the shape sets from the Gems repos.

Statically scans Python test files under each FlagGems repo's benchmark/
(skipping deprecated/ and framework harness files), including all files under
test_-prefixed subdirs such as test_FLA/ (op_file keeps the relative path minus
prefix and suffix, so run_pytest.py's `benchmark/test_${OP_FILE}.py` still
resolves; paths without the test_ prefix, e.g. models_benchmark/, are out of
scope):

- one inventory row per module-level test_* function: op (function name minus
  test_, run_pytest.py's OP) and op_file (file name minus test_ and .py,
  run_pytest.py's OP_FILE);
- marked_skip: the function carries an unconditional pytest.mark.skip, so it
  always SKIPs and the batch drops it by default;
- op_names: the op_names a test can construct: op_name= keyword arguments,
  positional strings of *Benchmark calls, upstream's derived `_backward`
  suffix, FlagGems-vllm baseline module OP_NAME constants, and SHAPE_CONFIG_KEYS
  entries; used to validate shape yaml keys;
- with --verify-collect, a pytest --collect-only run confirms each function is
  collectable (seen by the AST != collected by pytest: import failures and
  conditional definitions differ).

Outputs:
  ops/inventory_<label>.csv        # repo,op,op_file,file,marked_skip,collected,op_names
  --refresh-shapes rewrites that shape set from all shapes the repos define
  (shape_collect.py: core/model yaml, class tables, hardcoded lists, baseline
  grids, inline test assignments); --one-shape keeps one representative,
  bounded-cost shape per key. Stale keys move to <name>.unmatched.yaml next to it

Examples (scanning the two repos in REPOS by default):
  python python/gen_inventory.py --verify-collect
  # single-shape set: --one-shape keeps one representative, bounded-cost shape per key
  python python/gen_inventory.py --refresh-shapes shape/all_ops_single.yaml --one-shape
  python python/gen_inventory.py --refresh-shapes shape/all_ops_multi.yaml
"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import yaml

from shape_set import REPOS as SHAPE_REPOS, VENDORS, dump_shapes, resolve, split_key

PYTHON_DIR = Path(__file__).resolve().parent
ZL_BENCH = PYTHON_DIR.parent
OPS_DIR = ZL_BENCH / "ops"

# Repo label -> checkout. The label is the inventory's repo column and
# run_batch.py's [repo:]op prefix. Defaults are the checkouts next to this repo.
REPOS = {
    "main": Path(os.environ.get("FLAGGEMS_MAIN_DIR") or ZL_BENCH.parent / "FlagGems").resolve(),
    "vllm": Path(os.environ.get("FLAGGEMS_VLLM_DIR") or ZL_BENCH.parent / "FlagGems-vllm").resolve(),
}

INVENTORY_FIELDS = ["repo", "op", "op_file", "file", "marked_skip", "collected", "op_names"]

# Files under benchmark/ that unit-test the benchmark framework rather than an
# op (they PASS with zero result rows and would only skew the batch counts).
HARNESS_TEST_FILES = {"test_benchmark_case_api.py"}

# Some benchmarks define shape grids that their own input iterator filters or
# caps (or that must satisfy several tests sharing one op_name). The collector
# keeps every shape in the multi set; single-shape selection pins one
# representative shape from that repo-defined list when the generic cost pick
# would select a shape those tests skip.
SINGLE_SHAPE_PINS = {
    "compute_linear_combination": [(64, 64, 64)],
    "compute_linear_combination_out": [(64, 64, 64)],
    "one_hot": [(64, 64)],
    "squeeze": [(1, 7, 1, 32, 1)],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", action="append", default=None, metavar="LABEL=PATH",
                   help="repo to scan, repeatable (default: " +
                        ", ".join(f"{k}={v}" for k, v in REPOS.items()) + ")")
    p.add_argument("--verify-collect", action="store_true",
                   help="confirm each test function with pytest --collect-only (slow, "
                        "needs the full runtime environment; fills the collected column)")
    p.add_argument("--out-dir", type=Path, default=OPS_DIR,
                   help="inventory CSV output dir (default ops/)")
    p.add_argument("--refresh-shapes", type=Path, default=None, metavar="YAML",
                   help="rebuild this shape set in place from the shapes found in "
                        "the Gems repos (core/model yaml, classes, tests, baseline)")
    p.add_argument("--check-shapes", type=Path, action="append", default=None, metavar="YAML",
                   help="report keys of these shape sets that match no current op_name or "
                        "Benchmark class, or sit on the name of a test instead of its "
                        "op_name; such a key is silently ignored at run time (repeatable). "
                        "Rewrites nothing, not the inventory either unless --verify-collect "
                        "or --refresh-shapes is given too; exits 1 if it finds a problem")
    p.add_argument("--one-shape", action="store_true",
                   help="single-shape set: keep one representative, bounded-cost shape "
                        "per key")
    return p.parse_args()


def _resolve_repos(raw: Optional[List[str]]) -> List[Tuple[str, Path]]:
    """The repos to scan. A checkout without benchmark/ is an error, not an empty repo:
    scanning it would write an empty inventory over the committed one."""
    if raw:
        repos = []
        for item in raw:
            label, _, path = item.partition("=")
            if not path:
                raise SystemExit(f"--repo expects LABEL=PATH, got {item!r}")
            repos.append((label, Path(path)))
    else:
        repos = list(REPOS.items())
    missing = [f"{label}={path}" for label, path in repos if not (path / "benchmark").is_dir()]
    if missing:
        raise SystemExit(
            f"[gen] no benchmark/ in {', '.join(missing)}: set FLAGGEMS_MAIN_DIR / "
            "FLAGGEMS_VLLM_DIR to the checkouts, or pass --repo LABEL=PATH for the repos to scan")
    return repos


def _is_unconditional_skip(dec: ast.AST) -> bool:
    """pytest.mark.skip (not skipif), with or without a reason argument."""
    target = dec.func if isinstance(dec, ast.Call) else dec
    if not (isinstance(target, ast.Attribute) and target.attr == "skip"):
        return False
    mark = target.value
    return (isinstance(mark, ast.Attribute) and mark.attr == "mark"
            and isinstance(mark.value, ast.Name) and mark.value.id == "pytest")


def _op_names_in(node: ast.AST) -> Set[str]:
    """op_name string constants under node, in the upstream spellings:
    1. an op_name= keyword argument of any call;
    2. the first positional string of super().__init__ (FusedDeepseekV4...);
    3. positional string arguments of a *Benchmark instantiation
       (ScaledMMBenchmark("scaled_mm", ...), where the name is forwarded
       through a parameter and never reaches super() as a constant; a
       BackwardBenchmark("cat", "cat_backward") passes the forward name and
       the op_name as its first two strings).
    Benchmark.__init__ appends "_backward" to an op_name that carries
    is_backward=True and lacks it (addbmm -> addbmm_backward), so that
    derived name is recorded too.
    A false positive only keeps an unused key in the shape yaml."""
    names: Set[str] = set()
    str_consts: Dict[str, str] = {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 \
                and isinstance(sub.targets[0], ast.Name) \
                and isinstance(sub.value, ast.Constant) \
                and isinstance(sub.value.value, str):
            str_consts.setdefault(sub.targets[0].id, sub.value.value)

    def strings(expr: ast.AST) -> Set[str]:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return {expr.value}
        if isinstance(expr, ast.Name):
            val = str_consts.get(expr.id)
            return {val} if val else set()
        if isinstance(expr, ast.IfExp):
            return strings(expr.body) | strings(expr.orelse)
        return set()

    def add(name: Optional[str], backward: bool) -> None:
        if not name:
            return
        names.add(name)
        # Benchmark.__init__ appends "_backward" when the name does not contain
        # it anywhere ("acosh_backward_" already does).
        if backward and "_backward" not in name:
            names.add(name + "_backward")

    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        backward = any(
            kw.arg == "is_backward" and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in sub.keywords)
        for kw in sub.keywords:
            if kw.arg == "op_name":
                for name in strings(kw.value):
                    add(name, backward)
        func = sub.func
        is_super_init = (
            isinstance(func, ast.Attribute) and func.attr == "__init__"
            and isinstance(func.value, ast.Call)
            and isinstance(func.value.func, ast.Name)
            and func.value.func.id == "super")
        callee = func.id if isinstance(func, ast.Name) else (
            func.attr if isinstance(func, ast.Attribute) else "")
        if is_super_init:
            if sub.args:
                for name in strings(sub.args[0]):
                    add(name, backward)
        elif callee.endswith("Benchmark"):
            for arg in sub.args:
                for name in strings(arg):
                    add(name, backward)
    return names


def _baseline_op_names(root: Path) -> Dict[str, str]:
    """{module stem: OP_NAME constant} of the checkout's baseline/*.py modules.

    FlagGems-vllm tests such as test_top_k_per_row_decode.py take their op_name
    from the baseline module (`from baseline import top_k_per_row_decode` ->
    `op_name=top_k_per_row_decode.OP_NAME`), so the constant is not a literal in
    the test file. Reading the assignment keeps their shape keys recognized."""
    out: Dict[str, str] = {}
    base = root / "baseline"
    if not base.is_dir():
        return out
    for path in sorted(base.glob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name) \
                    and node.targets[0].id == "OP_NAME" \
                    and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                out[path.stem] = node.value.value
                break
    return out


def _baseline_imports(tree: ast.AST, baseline_names: Dict[str, str]) -> Set[str]:
    """op_names pulled in by `from baseline import <module>` imports in tree,
    including simple string derivations such as `workload.OP_NAME + "_fused"`."""
    found: Set[str] = set()
    aliases: Dict[str, str] = {}
    for sub in ast.walk(tree):
        if isinstance(sub, ast.ImportFrom) and (sub.module or "").split(".")[0] == "baseline":
            for alias in sub.names:
                name = baseline_names.get(alias.name)
                if name:
                    found.add(name)
                    aliases[alias.asname or alias.name] = name

    def string_value(node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Attribute) and node.attr == "OP_NAME" \
                and isinstance(node.value, ast.Name):
            return aliases.get(node.value.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = string_value(node.left)
            right = string_value(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    if aliases:
        for sub in ast.walk(tree):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                value = string_value(sub)
                if value is not None and value not in baseline_names.values():
                    found.add(value)
    return found


def _shape_config_keys_in(tree: ast.AST) -> Set[str]:
    """String constants of SHAPE_CONFIG_KEYS tuples (upstream's extra shape keys).

    A benchmark such as FlagGems-vllm's ParallelW8A8BlockMatmulBenchmark reads
    its shapes from the first key of SHAPE_CONFIG_KEYS that the yaml has, so
    those keys are legitimate shape-set entries even when they match no op_name."""
    def strings(node: ast.AST) -> Set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if isinstance(node, ast.IfExp):
            return strings(node.body) | strings(node.orelse)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            out: Set[str] = set()
            for e in node.elts:
                out |= strings(e)
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return strings(node.left) | strings(node.right)
        return set()

    keys: Set[str] = set()
    for sub in ast.walk(tree):
        if isinstance(sub, (ast.Assign, ast.AnnAssign)):
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            if not any(isinstance(t, ast.Name) and t.id.endswith("SHAPE_CONFIG_KEYS")
                       for t in targets) or sub.value is None:
                continue
            keys |= strings(sub.value)
    return keys


def scan_repo(label: str, root: Path) -> Tuple[List[Dict[str, str]], Set[str]]:
    """(inventory rows, every op_name in the repo)."""
    bench = root / "benchmark"
    baseline_names = _baseline_op_names(root)
    rows: List[Dict[str, str]] = []
    op_names_all: Set[str] = set()
    for path in sorted(bench.rglob("*.py")):
        rel = path.relative_to(bench)
        # Only test_-prefixed paths (top-level test_x.py and files under
        # test_XXX/ subdirs), so "benchmark/test_" + op_file + ".py" rebuilds
        # the path.
        if not str(rel).startswith("test_") or rel.name in HARNESS_TEST_FILES \
                or "deprecated" in rel.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError as exc:
            print(f"[gen] warning: cannot parse {path}, skipped: {exc}", file=sys.stderr)
            continue
        imported_ops = _baseline_imports(tree, baseline_names)
        op_names_all |= _op_names_in(tree) | imported_ops | _shape_config_keys_in(tree)
        op_file = str(rel)[len("test_"):-len(".py")]
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue
            marked = any(_is_unconditional_skip(d) for d in node.decorator_list)
            func_ops = sorted(_op_names_in(node) | imported_ops)
            rows.append({
                "repo": label,
                "op": node.name[len("test_"):],
                "op_file": op_file,
                "file": f"benchmark/{rel}",
                "marked_skip": "yes" if marked else "",
                "collected": "",
                "op_names": ";".join(func_ops),
            })
    return rows, op_names_all


def verify_collect(label: str, root: Path, rows: List[Dict[str, str]]) -> None:
    """Fill the collected column from a pytest --collect-only run."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "--continue-on-collection-errors", "benchmark/"],
        cwd=str(root), text=True, capture_output=True, timeout=1200,
    )
    collected_funcs: Set[Tuple[str, str]] = set()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if "::" not in line or not line.startswith("benchmark/"):
            continue
        file_part, _, rest = line.partition("::")
        func = rest.split("::")[0].split("[")[0]
        collected_funcs.add((file_part, func))
    if not collected_funcs:
        print(f"[gen] warning: {label} collected nothing (rc={proc.returncode}), "
              f"stderr tail: {proc.stderr[-500:]}", file=sys.stderr)
        return
    for row in rows:
        key = (row["file"], f"test_{row['op']}")
        row["collected"] = "yes" if key in collected_funcs else "no"
    n_missing = sum(1 for r in rows if r["collected"] == "no")
    if n_missing:
        print(f"[gen] {label}: {n_missing} functions seen by the AST but not collected "
              "by pytest (import failure / conditional definition): collected=no")


def carry_over_collected(out_dir: Path, label: str,
                         rows: List[Dict[str, str]]) -> None:
    """Without --verify-collect, carry the collected column over from the existing
    CSV so rewriting the inventory keeps the last verification."""
    path = out_dir / f"inventory_{label}.csv"
    if not path.is_file():
        return
    with path.open(newline="") as f:
        prev = {(r["op"], r["op_file"]): r.get("collected", "")
                for r in csv.DictReader(f)}
    for row in rows:
        row["collected"] = prev.get((row["op"], row["op_file"]), "")


def _inventory_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_inventory(out_dir: Path, label: str, rows: List[Dict[str, str]]) -> Path:
    out = out_dir / f"inventory_{label}.csv"
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INVENTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out)
    return out


def _core_shapes(repos: List[Tuple[str, Path]]) -> List[Tuple[str, dict]]:
    """[(repo label, its benchmark/core_shapes.yaml as a dict)], in repo order."""
    out = []
    for label, root in repos:
        core = root / "benchmark" / "core_shapes.yaml"
        if core.is_file():
            out.append((label, yaml.safe_load(core.read_text()) or {}))
    return out


def refresh_shapes(path: Path, valid_op_names: Set[str], repos: List[Tuple[str, Path]],
                   one_shape: bool = False,
                   names_by_repo: Optional[Dict[str, Set[str]]] = None,
                   repo_shapes=None) -> None:
    """Rewrite a shape set from the shapes the Gems repos actually define.

    Every shape source under benchmark/ is collected statically (see
    shape_collect.py): core_shapes.yaml, model(s)_shapes/*.yaml, class
    DEFAULT_SHAPES, set_shapes()/set_more_shapes()/get_input_iter()/__init__
    shape tables, dataclass test params, baseline grids and `.shapes = ...`
    assignments in test functions. Shapes are attributed to op_names, class
    names and SHAPE_CONFIG_KEYS keys; classes that share an op_name with an
    incompatible shape schema keep their own class-name entry (the runtime
    shape_override plugin resolves those by class key). Keys whose schema
    conflicts across the two repos are scoped `<repo>:<key>`.

    one_shape keeps one representative, bounded-cost shape per key
    (shape_collect.pick_single_shape) for the single-shape set. Stale keys that
    match no upstream shape name move to <name>.unmatched.yaml next to it.
    """
    import shape_collect as sc

    if repo_shapes is None:
        repo_shapes = {label: sc.collect_repo(label, root) for label, root in repos}
    labels = [label for label, _ in repos]
    merged = sc.merge_repo_entries(repo_shapes, order=labels)

    allowed = set(valid_op_names)
    if names_by_repo:
        for names in names_by_repo.values():
            allowed |= names
    for shapes in repo_shapes.values():
        allowed |= shapes.class_names | set(shapes.core_yaml) | set(shapes.profile_yaml)
    for _label, core in _core_shapes(repos):
        allowed |= set(core)

    data = yaml.safe_load(path.read_text()) or {}
    kept: Dict[str, dict] = {}
    dropped_invalid: Dict[str, dict] = {}
    for key, entry in merged.items():
        name = split_key(key)[1]
        if name not in allowed:
            dropped_invalid[key] = entry
            continue
        item = {"shapes": list(entry["shapes"])}
        desc = entry.get("shape_desc")
        if desc is None and isinstance(data.get(key), dict):
            desc = data[key].get("shape_desc")
        if desc is not None:
            item["shape_desc"] = desc
        if one_shape:
            picked = sc.pick_single_shape(item["shapes"])
            pin = SINGLE_SHAPE_PINS.get(name)
            if pin is not None:
                pin_list = [list(s) if isinstance(s, (list, tuple)) else s for s in pin]
                have = {sc._shape_key(s) for s in item["shapes"]}
                if any(sc._shape_key(s) in have for s in pin_list):
                    picked = pin_list[0]
            if picked is None:
                continue
            item["shapes"] = [picked]
        kept[key] = item

    merged_names = {split_key(k)[1] for k in merged}
    stale = {k: v for k, v in data.items()
             if k not in kept and split_key(k)[1] not in merged_names}
    replaced = sorted(k for k in data if k not in kept and split_key(k)[1] in merged_names)

    header = ("# Maintained by gen_inventory.py --refresh-shapes.\n"
              "# Top-level keys: FlagGems op_name, Benchmark class name or extra shape key\n"
              "# (SHAPE_CONFIG_KEYS / model profile); shapes are collected from the\n"
              "# Gems repos (core_shapes.yaml, model(s)_shapes/*.yaml and benchmark\n"
              "# classes/tests, including hardcoded lists and baseline grids).\n"
              "# A key may be scoped to a repo (`vllm:<name>`), a vendor\n"
              "# (`metax:<name>`) or both (`vllm@mthreads:<name>`); precedence plain <\n"
              "# repo < vendor < repo@vendor; see shape_set.py.\n"
              + ("# One representative, bounded-cost shape per key.\n"
                 if one_shape else "# All shapes found in the repos.\n"))
    path.write_text(header + dump_shapes(kept))
    if stale:
        unmatched = path.with_name(f"{path.stem}.unmatched.yaml")
        unmatched.write_text(
            f"# {len(stale)} keys of {path.name} match no name the repos define: map\n"
            "# renamed ops to their new name and move them back, delete the rest.\n"
            + dump_shapes(stale))
        print(f"[gen] shapes: kept {len(kept)}, moved out {len(stale)} -> {unmatched}")
    else:
        print(f"[gen] shapes: all {len(kept)} keys valid")
    if dropped_invalid:
        print(f"[gen] shapes: dropped {len(dropped_invalid)} key(s) with no matching name: "
              + ", ".join(sorted(dropped_invalid)[:10])
              + (" ..." if len(dropped_invalid) > 10 else ""))
    if replaced:
        print(f"[gen] shapes: {len(replaced)} superseded key(s): "
              + ", ".join(replaced[:10]) + (" ..." if len(replaced) > 10 else ""))
    scoped = sorted(k for k in kept if split_key(k)[0] is not None)
    if scoped:
        print(f"[gen] shapes: {len(scoped)} key(s) are scoped: {', '.join(scoped)}")
    total_shapes = sum(len(v.get("shapes") or []) for v in kept.values())
    print(f"[gen] shapes: {total_shapes} shape(s) over {len(kept)} keys"
          + (" (one per key)" if one_shape else ""))


def _benchmark_modules(repos: List[Tuple[str, Path]]):
    """(repo label, parsed module) of every Python file under the repos' benchmark/,
    except retired benchmarks (deprecated/) and framework harness tests."""
    for label, root in repos:
        bench = root / "benchmark"
        for path in sorted(bench.rglob("*.py")):
            rel = path.relative_to(bench)
            if "deprecated" in rel.parts or rel.name in HARNESS_TEST_FILES:
                continue
            try:
                yield label, ast.parse(path.read_text(errors="replace"))
            except SyntaxError:
                continue


def hardcoded_shape_users(repos: List[Tuple[str, Path]]) -> Dict[str, Set[str]]:
    """{Benchmark class that hardcodes its shapes: the op_names it is created with}.

    Such a class overrides set_shapes() without calling the base class, so it reads no
    key of its own accord: shape_override feeds it the entry of its op_name,
    and without one it runs its whole hardcoded list. The op_names are the op_name=
    keywords of the calls to the class, over both repos (they share most classes but
    not always the op_name).
    """
    hardcoded: Set[str] = set()
    users: Dict[str, Set[str]] = {}
    for _label, tree in _benchmark_modules(repos):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for f in node.body:
                    if isinstance(f, ast.FunctionDef) and f.name == "set_shapes" \
                            and "super().set_shapes" not in ast.unparse(f):
                        hardcoded.add(node.name)
            elif isinstance(node, ast.Call):
                func = node.func
                callee = func.id if isinstance(func, ast.Name) else (
                    func.attr if isinstance(func, ast.Attribute) else "")
                for kw in node.keywords:
                    if kw.arg == "op_name" and isinstance(kw.value, ast.Constant) \
                            and isinstance(kw.value.value, str):
                        users.setdefault(callee, set()).add(kw.value.value)
    return {cls: names for cls, names in users.items() if cls in hardcoded}


def scope_known_in(scope, scopes: Set[str]) -> bool:
    """Whether a shape-set scope is empty (plain key) or only valid repo/vendor tokens."""
    if scope is None:
        return True
    parts = [p for p in str(scope).split("@") if p]
    return bool(parts) and all(p in scopes for p in parts)


def check_shapes(paths: Sequence[Path], valid_op_names: Set[str], repos: List[Tuple[str, Path]],
                 tests: Sequence[Dict[str, str]] = ()) -> int:
    """Report what in these shape sets would not drive the benchmark it is meant for.

    Upstream renames an op_name now and then. A set still keyed on the old name
    matches nothing, upstream falls back to the benchmark's own hardcoded shapes
    and the run looks clean, so nothing but a check like this catches the drift.
    Counted as problems (the return value; the file is never rewritten):

    - a file that cannot be read as a mapping of keys;
    - a stale key: no current op_name, Benchmark class name (upstream's set_shapes
      falls back along the MRO) or core_shapes.yaml key;
    - a key on the name of a test whose benchmark uses another op_name and has no
      entry: `tests` are inventory rows, and the op_name is what the benchmark reads.

    Reported as a note, not counted: op_names without an entry that share a
    hardcoded-shape Benchmark class with an op_name that has one. In a set curated
    for a few benchmarks that is usually an omission (one repo's name for the
    benchmark was left out); in a whole-suite set it may be meant.
    """
    classes, core_keys = set(), set()
    for _label, tree in _benchmark_modules(repos):
        classes |= {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    for _label, root in repos:
        core = root / "benchmark" / "core_shapes.yaml"
        if core.is_file():
            core_keys |= set(yaml.safe_load(core.read_text()) or {})
        for dname in ("models_shapes", "model_shapes"):
            d = root / "benchmark" / dname
            if not d.is_dir():
                continue
            for path in sorted(d.glob("*.yaml")):
                try:
                    core_keys |= set(yaml.load(path.read_text(),
                                               Loader=yaml.CSafeLoader) or {})
                except Exception:
                    continue
    known = set(valid_op_names) | classes | core_keys
    users = hardcoded_shape_users(repos)
    problems = 0
    for path in paths:
        if not path.is_file():
            print(f"[gen] check-shapes: no {path}")
            problems += 1
            continue
        try:
            entries = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            print(f"[gen] check-shapes: {path} is not valid YAML: {str(exc).splitlines()[0]}")
            problems += 1
            continue
        if not isinstance(entries, dict):
            print(f"[gen] check-shapes: {path} is not a mapping of op_name -> entry; skipped")
            problems += 1
            continue
        # A key may be scoped to a repo, a vendor or both (shape_set.py).
        keys = [split_key(k) for k in entries]
        scopes = set(SHAPE_REPOS) | set(VENDORS) | {label for label, _ in repos}
        stale = sorted(str(k) for k, (scope, name) in zip(entries, keys, strict=True)
                       if name not in known or not scope_known_in(scope, scopes))
        detail = ": " + ", ".join(stale[:10]) + (" ..." if len(stale) > 10 else "") if stale else ""
        print(f"[gen] check-shapes: {path} {len(entries)} keys, {len(stale)} stale{detail}")
        problems += len(stale)
        def _view(entries, label):
            view = dict(resolve(entries, label))
            for vendor in VENDORS:
                view.update(resolve(entries, label, vendor))
            return view
        views = {label: _view(entries, label) for label in {r["repo"] for r in tests}}
        for row in tests:
            view = views[row["repo"]]
            names = [n for n in row.get("op_names", "").split(";") if n]
            if row["op"] in view and names and not any(n in view for n in names):
                print(f"[gen] check-shapes:   key {row['op']!r} is the name of a test of "
                      f"{row['repo']}, whose benchmark reads op_name {' / '.join(names)}: "
                      "no entry for that")
                problems += 1
        present = {name for _, name in keys}
        for cls, names in sorted(users.items()):
            have, miss = sorted(names & present), sorted(names - present)
            if have and miss:
                print(f"[gen] check-shapes:   note: {cls} hardcodes its shapes and is also "
                      f"created as {', '.join(miss)}, which has no entry like {', '.join(have)}")
    if problems:
        print(f"[gen] check-shapes: {problems} problem(s): a stale or misnamed key is ignored at "
              "run time; rename it to the current op_name or drop it")
    return problems


def main() -> None:
    args = parse_args()
    repos = _resolve_repos(args.repo)
    # Shape keys are valid against both repos together: with one of them left out, the
    # keys of its ops would look stale and --refresh-shapes would move them out.
    absent = sorted(set(REPOS) - {label for label, _ in repos})
    if absent and args.refresh_shapes:
        raise SystemExit(f"[gen] --refresh-shapes needs every repo ({', '.join(REPOS)}); "
                         f"not scanned: {', '.join(absent)}")
    # A check reads; it rewrites the inventory only together with a request to do so.
    check_only = bool(args.check_shapes) and not (args.refresh_shapes or args.verify_collect)
    if not check_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    all_op_names: Set[str] = set()
    tests: List[Dict[str, str]] = []
    names_by_repo: Dict[str, Set[str]] = {}  # op_names and Benchmark class names per repo
    for label, root in repos:
        rows, op_names = scan_repo(label, root)
        all_op_names |= op_names
        names_by_repo[label] = set(op_names)
        tests += rows
        if check_only:
            continue
        if args.verify_collect:
            verify_collect(label, root, rows)
        else:
            carry_over_collected(args.out_dir, label, rows)
        out = write_inventory(args.out_dir, label, rows)
        n_skip = sum(1 for r in rows if r["marked_skip"])
        print(f"[gen] {label}: {len(rows)} test functions -> {out} "
              f"({n_skip} with an unconditional skip mark)")

    problems = 0
    if args.check_shapes:
        # A repo that is not scanned still has its op_names in the committed inventory;
        # its class names and core_shapes keys are not known, so such keys read as stale.
        for label in absent:
            known = _inventory_rows(OPS_DIR / f"inventory_{label}.csv")
            tests += known
            all_op_names |= {n for r in known for n in r["op_names"].split(";") if n}
            print(f"[gen] check-shapes: {label} is not scanned: its op_names are taken from "
                  f"ops/inventory_{label}.csv, and keys that are a Benchmark class or a "
                  "core_shapes key of that repo alone will be reported as stale")
        problems = check_shapes(args.check_shapes, all_op_names, repos, tests)

    if args.refresh_shapes:
        for label, tree in _benchmark_modules(repos):
            names_by_repo[label] |= {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        refresh_shapes(args.refresh_shapes, all_op_names, repos, one_shape=args.one_shape,
                       names_by_repo=names_by_repo)

    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
