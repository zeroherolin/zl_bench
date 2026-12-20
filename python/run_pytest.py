#!/usr/bin/env python3
"""Single-op benchmark entry, configured through environment variables.

Every setting can be overridden by its environment variable:
  OP=softmax OP_FILE=softmax SHAPE_FILE=my_shapes.yaml python python/run_pytest.py
Outputs land in runs/<op>_<timestamp>/: run.log, shapes.yaml,
autotune_records/, ir/, ttir/, rows.tsv.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parent
ROOT_DIR = PYTHON_DIR.parent

PLUGINS = (
    "parallel_warmup",
    "seed",
    "vendor_compat",
    "shape_override",
    "autotune_record",
    "graph_timing",
    "pretty_report",
    "ir_dump",
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _git_rev(path: Path) -> str:
    """Short revision of the checkout at path, with -dirty when tracked files differ."""
    if not path or not path.is_dir():
        return ""
    try:
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=False)
        if rev.returncode != 0:
            return ""
        out = rev.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=False)
        if dirty.returncode == 0 and dirty.stdout.strip():
            out += "-dirty"
        return out
    except OSError:
        return ""


def _triton_dir(env: dict) -> str:
    code = ('import importlib.util as u, os; s = u.find_spec("triton"); '
            'print(os.path.dirname(s.origin) if s and s.origin else "")')
    try:
        out = subprocess.run([sys.executable, "-c", code], env=env,
                             capture_output=True, text=True, check=False).stdout
        return out.strip()
    except OSError:
        return ""


# Upstream benchmarks with an optest baseline look for a recording under an
# external optest path. Some ship the recording beside the benchmark instead;
# point their env override at the checkout's copy unless the caller chose one.
_BASELINE_ENV = (
    ("FLAGGEMS_FNR_BASE_DATA", ("benchmark", "base_data", "fused_norm_rope_h100.json")),
)


def _baseline_env(flaggems_dir: Path, env: dict) -> None:
    for key, rel in _BASELINE_ENV:
        baseline = flaggems_dir.joinpath(*rel)
        if not env.get(key) and baseline.is_file():
            env[key] = str(baseline)


def _paint(enabled: bool, code: str, text: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if enabled else text


def _mode_args(bench_mode: str) -> list:
    """Upstream defaults to kernel. Leave the option out for kernel runs so a
    benchmark that requires operator timing can select it itself (e.g.
    triton_ihc_pre checks whether --mode was passed explicitly)."""
    return [] if bench_mode == "kernel" else ["--mode", bench_mode]


# Ops whose benchmark needs an NVIDIA baseline record through --base-data when
# the installed vLLM has no compatible native entry. The record ships with the
# checkout; MetaX already selects the same file automatically.
_BASELINE_ARGS = {
    "mamba_mixer2": ("benchmark", "base_data", "mamba_mixer2_h100.json"),
}


def _baseline_args(flaggems_dir: Path, op: str) -> list:
    rel = _BASELINE_ARGS.get(op)
    if not rel:
        return []
    baseline = flaggems_dir.joinpath(*rel)
    return ["--base-data", str(baseline)] if baseline.is_file() else []


def main() -> int:
    op = os.environ.get("OP", "mm")
    op_file = os.environ.get("OP_FILE", "mm")
    flaggems_dir = Path(
        os.environ.get("FLAGGEMS_DIR")
        or os.environ.get("FLAGGEMS_MAIN_DIR")
        or ROOT_DIR.parent / "FlagGems")
    shape_source = os.environ.get("SHAPE_FILE", "")
    use_flagtune = os.environ.get("USE_FLAGTUNE", "0")
    dtypes = os.environ.get("DTYPES", "")
    replay_from = os.environ.get("REPLAY_FROM", "")
    perf_color = os.environ.get("FLAGGEMS_PERF_COLOR", "")
    bench_mode = os.environ.get("BENCH_MODE", "kernel").strip() or "kernel"
    if bench_mode not in ("kernel", "cudagraph"):
        print(f"!!! BENCH_MODE={bench_mode!r}: expected kernel or cudagraph", file=sys.stderr)
        return 2

    if not shape_source:
        if replay_from and (Path(replay_from) / "shapes.yaml").is_file():
            shape_source = str(Path(replay_from) / "shapes.yaml")
        else:
            shape_source = str(ROOT_DIR / "shape" / "all_ops_multi.yaml")

    test_path = flaggems_dir / "benchmark" / f"test_{op_file}.py"
    if not test_path.is_file():
        print(f"!!! no benchmark file {test_path} (check OP_FILE / FLAGGEMS_DIR)", file=sys.stderr)
        return 2
    if not Path(shape_source).is_file():
        print(f"!!! no shape file {shape_source}", file=sys.stderr)
        return 2

    out_env = os.environ.get("OUT_DIR", "")
    if out_env:
        out_dir = Path(out_env)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"!!! cannot create output dir {out_dir}: {exc}", file=sys.stderr)
            return 1
    else:
        runs = ROOT_DIR / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        base = runs / f"{op}_{time.strftime('%Y%m%d-%H%M%S')}"
        out_dir = base
        n = 1
        while True:
            try:
                out_dir.mkdir()
                break
            except FileExistsError:
                n += 1
                if n > 99:
                    print(f"!!! cannot create an output dir ({base} and its suffixes are taken)",
                          file=sys.stderr)
                    return 1
                out_dir = Path(f"{base}-{n}")

    log_file = out_dir / "run.log"
    if not perf_color and sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        perf_color = "always"
    color = perf_color == "always"
    red = lambda text: _paint(color, "31", text)     # noqa: E731
    green = lambda text: _paint(color, "32", text)   # noqa: E731
    yellow = lambda text: _paint(color, "33", text)  # noqa: E731
    dim = lambda text: _paint(color, "2", text)      # noqa: E731
    bold = lambda text: _paint(color, "1", text)     # noqa: E731

    run_env = os.environ.copy()
    run_env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(PYTHON_DIR), run_env.get("PYTHONPATH")]))
    run_env["FLAGGEMS_PERF_COLOR"] = perf_color
    run_env["FLAGGEMS_PERF_CURRENT_OP"] = op
    run_env["PYTHONUNBUFFERED"] = "1"
    _baseline_env(flaggems_dir, run_env)

    # Resolve repo/vendor scopes into the run's shapes.yaml (shared by replay too).
    resolve = subprocess.run(
        [sys.executable, str(PYTHON_DIR / "shape_set.py"), "resolve",
         shape_source, str(flaggems_dir), str(out_dir / "shapes.yaml")],
        env=run_env, capture_output=True, text=True, check=False)
    shape_note = (resolve.stdout + resolve.stderr).strip()
    if resolve.returncode != 0:
        msg = f"!!! cannot prepare the shape set {shape_source}: {shape_note}"
        print(msg, file=sys.stderr)
        log_file.write_text(_ANSI_RE.sub("", msg) + "\n")
        return 2
    shape_file = str(out_dir / "shapes.yaml")

    # A reused OUT_DIR must not keep IR from an earlier attempt.
    for name in ("ir", "ttgir", "ttir"):
        shutil.rmtree(out_dir / name, ignore_errors=True)
    (out_dir / "rows.tsv").unlink(missing_ok=True)

    if replay_from:
        autotune_key, autotune_dir = (
            "FLAGGEMS_PERF_AUTOTUNE_REPLAY_DIR", str(Path(replay_from) / "autotune_records"))
        mode_desc = f"replay({replay_from})"
        if not (Path(autotune_dir) / f"{op}.json").is_file():
            print(yellow(f">>> warning: no {autotune_dir}/{op}.json; "
                         "replay falls back to live autotune"), file=sys.stderr)
    else:
        autotune_dir = str(out_dir / "autotune_records")
        Path(autotune_dir).mkdir(parents=True, exist_ok=True)
        autotune_key = "FLAGGEMS_PERF_AUTOTUNE_RECORD_DIR"
        mode_desc = "record"

    try:
        log_fh = open(log_file, "w", encoding="utf-8")
    except OSError as exc:
        print(f"!!! cannot write {log_file}: {exc}", file=sys.stderr)
        return 2

    def log_line(text: str, stream=None) -> None:
        clean = _ANSI_RE.sub("", text)
        log_fh.write(clean if clean.endswith("\n") else clean + "\n")
        log_fh.flush()
        if stream is not None:
            stream.write(text if text.endswith("\n") else text + "\n")
            stream.flush()

    try:
        log_line(bold(f">>> op={op}  mode={mode_desc}  bench_mode={bench_mode}  "
                      f"USE_FLAGTUNE={use_flagtune}"), sys.stdout)
        label = subprocess.run(
            [sys.executable, str(PYTHON_DIR / "shape_set.py"), "label", str(flaggems_dir)],
            env=run_env, capture_output=True, text=True, check=False).stdout.strip()
        log_line(dim(f">>> spec={label}:{op}@{op_file}"), sys.stdout)
        log_line(dim(f">>> out={out_dir}  shapes={shape_source}"), sys.stdout)
        if shape_note:
            log_line(yellow(f">>> {shape_note}"), sys.stdout)

        triton_dir = _triton_dir(run_env)
        triton_rev = _git_rev(Path(triton_dir)) if triton_dir else ""
        triton_line = triton_dir or "not found"
        if triton_rev:
            triton_line += f" (git {triton_rev})"
        log_line(dim(f">>> triton={triton_line}"), sys.stdout)
        repo_rev = _git_rev(flaggems_dir)
        repo_line = str(flaggems_dir) + (f" (git {repo_rev})" if repo_rev else "")
        log_line(dim(f">>> repo={repo_line}"), sys.stdout)
        compile_env = " ".join(
            f"{key}={value}" for key, value in sorted(run_env.items())
            if key.startswith(("FLAGTREE_", "TRITON_", "MLIR_")))
        if compile_env:
            log_line(dim(f">>> env: {compile_env}"), sys.stdout)

        cache_dir = out_dir / ".triton_cache"
        shutil.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        run_env["TRITON_CACHE_DIR"] = str(cache_dir)
        run_env["FLAGGEMS_PERF_IR_DUMP_DIR"] = str(out_dir)
        run_env[autotune_key] = autotune_dir
        run_env["USE_FLAGTUNE"] = use_flagtune

        dtype_args = []
        for dtype in dtypes.split():
            dtype_args += ["--dtypes", dtype]
        cmd = [sys.executable, "-u", "-m", "pytest", "-rsx",
               f"{test_path}::test_{op}", "-p", "no:cacheprovider", "-p", "no:capture"]
        for plugin in PLUGINS:
            cmd += ["-p", plugin]
        if color:
            cmd.append("--color=yes")
        cmd += ["--shape_file", shape_file, "--level", "core",
                *_mode_args(bench_mode), *_baseline_args(flaggems_dir, op), *dtype_args]

        status = 0
        proc = None
        try:
            proc = subprocess.Popen(cmd, env=run_env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fh.write(_ANSI_RE.sub("", line))
                log_fh.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            status = proc.wait()
        except KeyboardInterrupt:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            status = 130
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)

        if status == 0:
            log_line(green(f">>> done. outputs in {out_dir}"), sys.stdout)
        else:
            log_line(red(f">>> FAILED (pytest exit {status}). partial outputs in {out_dir}"),
                     sys.stdout)
        return status
    finally:
        log_fh.close()


if __name__ == "__main__":
    sys.exit(main())
