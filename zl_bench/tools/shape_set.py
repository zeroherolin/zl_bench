#!/usr/bin/env python3
"""Shape sets: which entry of a shape yaml applies to which repo and vendor.

A shape set is one yaml for both upstream repos and every device vendor, keyed by
op_name or Benchmark class name. The repos share most names, and now and then one
name with two meanings: fused_recurrent_gated_delta_rule takes a sequence length in
FlagGems and a case name in FlagGems-vllm, so whichever benchmark is handed the other
repo's entry fails to unpack it. Some shapes are vendor-specific as well (upstream
swaps in backend core_shapes.yaml for enflame/kunlunxin, and several benchmarks carry
per-vendor shapes). A key can therefore carry a scope before `:`:

    softmax:                                  # every repo and vendor
    vllm:fused_recurrent_gated_delta_rule:    # FlagGems-vllm only
    ascend:flash_mla_sparse_fwd:              # Ascend only
    vllm@mthreads:flash_mla_sparse_fwd_w8a8:  # FlagGems-vllm on MThreads only

A scope names a repo (main / vllm), a vendor (zl_bench.backends.SPECS, e.g. nvidia,
ascend, mthreads, metax, ...), or a repo@vendor pair. Precedence is plain < repo <
vendor < repo@vendor; a key scoped to another repo or vendor is left out for a run.

Upstream reads the file itself and knows nothing of scopes, so every run gets the set
resolved for its repo and vendor; scripts/run_pytest.sh writes it to
<run dir>/shapes.yaml:

    python -m zl_bench.tools.shape_set resolve <set.yaml> <repo checkout> <out.yaml> [vendor]

The vendor defaults to the detected backend when the set has vendor-scoped keys.
`python -m zl_bench.tools.shape_set label <repo checkout>` prints the repo's label,
main or vllm.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple

import yaml

from ..backends import SPECS as _VENDOR_SPECS

SCOPE = ":"
REPOS = ("main", "vllm")  # the repo labels a key can be scoped to (repo_label)
VENDORS = tuple(sorted(_VENDOR_SPECS))  # vendor names a key can be scoped to
# libyaml's loader where PyYAML was built with it: the all-ops sets take a tenth of the time
_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def split_key(key) -> Tuple[Optional[str], str]:
    """(repo scope or None, name) of a top-level key."""
    scope, sep, name = str(key).partition(SCOPE)
    return (scope, name) if sep else (None, str(key))


def _scope_parts(scope) -> Tuple[str, ...]:
    return tuple(part for part in str(scope).split("@") if part)


def _scope_known(scope) -> bool:
    parts = _scope_parts(scope)
    return bool(parts) and all(p in REPOS or p in VENDORS for p in parts)


def _scope_rank(scope) -> int:
    """Plain 0, repo-only 1, vendor-only 2, repo@vendor 3."""
    parts = _scope_parts(scope)
    has_repo = any(p in REPOS for p in parts)
    has_vendor = any(p in VENDORS for p in parts)
    return (1 if has_repo else 0) + (2 if has_vendor else 0)


def _scope_matches(scope, repo: str, vendor: Optional[str]) -> bool:
    if not _scope_known(scope):
        return False
    for part in _scope_parts(scope):
        if part in REPOS and part != repo:
            return False
        if part in VENDORS and part != vendor:
            return False
    return True


def resolve(entries: dict, repo: str, vendor: Optional[str] = None) -> dict:
    """The set as `repo` on `vendor` sees it: plain keys overridden by repo/vendor
    scoped keys (plain < repo < vendor < repo@vendor); keys scoped to another repo or
    vendor are left out. Without vendor, vendor-scoped keys apply to no run."""
    out = {key: val for key, val in entries.items() if split_key(key)[0] is None}
    for rank in (1, 2, 3):
        for key, val in entries.items():
            scope, name = split_key(key)
            if scope is not None and _scope_rank(scope) == rank \
                    and _scope_matches(scope, repo, vendor):
                out[name] = val
    return out


class _PlainDumper(yaml.SafeDumper):
    """Writes a list that occurs twice in full both times. PyYAML would emit an anchor
    and aliases instead (&id001 / *id001), numbered in dump order, so one added key
    renumbers the rest of the file and a shape reads as *id007."""

    def ignore_aliases(self, data):
        return True


def dump_shapes(data: dict) -> str:
    """A shape set as text: sorted keys, one shape per line."""
    return yaml.dump(data, Dumper=_PlainDumper, sort_keys=True, default_flow_style=None,
                     allow_unicode=True)


def write_resolved(src: Path, repo: str, dst: Path, vendor: Optional[str] = None) -> bool:
    """Write the set at src, resolved for repo and vendor, to dst. Returns whether
    anything was resolved; a set without scoped keys is copied as it is, comments
    included, and so is a file that cannot be read as a set (upstream then reports it
    in its own words). The vendor is detected only when the set has vendor-scoped keys.
    """
    try:
        entries = yaml.load(src.read_text(), Loader=_Loader)
    except (yaml.YAMLError, UnicodeDecodeError):
        entries = None
    if not isinstance(entries, dict) or all(split_key(k)[0] is None for k in entries):
        if not (dst.exists() and src.samefile(dst)):
            shutil.copyfile(src, dst)
        return False
    has_vendor_scope = any(
        split_key(k)[0] is not None
        and any(p in VENDORS for p in _scope_parts(split_key(k)[0]))
        for k in entries)
    if vendor is None and has_vendor_scope:
        from .. import backends
        vendor = backends.detect().vendor
    unknown = sorted(str(k) for k in entries
                     if split_key(k)[0] is not None and not _scope_known(split_key(k)[0]))
    if unknown:
        print(f"[shape-set] warning: {src.name} scopes {', '.join(unknown)} to an unknown "
              f"repo/vendor (repos: {' / '.join(REPOS)}; vendors: see zl_bench.backends.SPECS): "
              "such a key applies to no run", file=sys.stderr, flush=True)
    where = f"repo '{repo}'" + (f", vendor '{vendor}'" if vendor else "")
    dst.write_text(f"# {src.name} as the repo '{repo}' sees it: its scoped keys applied, the\n"
                   f"# other repo's left out (shape_set.py; {where}).\n"
                   + dump_shapes(resolve(entries, repo, vendor)))
    return True


def repo_label(repo_dir: Path) -> str:
    """The label of an upstream checkout, as used in scopes, the inventory and
    run_batch.py's [repo:]op: "vllm" for FlagGems-vllm (package flaggems_vllm), else
    "main". Told by the package the checkout ships, so it holds wherever it lives."""
    return "vllm" if (repo_dir / "src" / "flaggems_vllm").is_dir() else "main"


USAGE = """usage: python -m zl_bench.tools.shape_set resolve <set.yaml> <repo checkout> <out.yaml> [vendor]
   or: python -m zl_bench.tools.shape_set label <repo checkout>"""


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "label":
        print(repo_label(Path(sys.argv[2])))
        return
    if len(sys.argv) not in (5, 6) or sys.argv[1] != "resolve":
        raise SystemExit(USAGE)
    src, repo_dir, dst = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    vendor = sys.argv[5] if len(sys.argv) == 6 else None
    if not src.is_file():
        raise SystemExit(f"no shape file {src}")
    try:
        write_resolved(src, repo_label(repo_dir), dst, vendor)
    except OSError as exc:
        raise SystemExit(f"cannot write the shape set for the run: {exc}") from None


if __name__ == "__main__":
    main()
