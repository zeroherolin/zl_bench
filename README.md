<div align="center">

# ZL_BENCH — Operator-level A/B benchmarking of Triton compiler changes on FlagGems

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Triton 3.6 (FlagTree)](https://img.shields.io/badge/Triton-3.6%20%28FlagTree%29-6E40C9)](https://github.com/flagos-ai/FlagTree)
[![Tested on: NVIDIA Hopper](https://img.shields.io/badge/tested%20on-NVIDIA%20Hopper-76B900?logo=nvidia&logoColor=white)](#requirements)
[![Built on FlagGems](https://img.shields.io/badge/built%20on-FlagGems-0969DA)](https://github.com/flagos-ai/FlagGems)
[![Built on FlagGems-vllm](https://img.shields.io/badge/built%20on-FlagGems--vllm-0969DA)](https://github.com/flagos-ai/FlagGems-vllm)
[![ShellCheck](https://img.shields.io/badge/shell-ShellCheck-4EAA25?logo=gnubash&logoColor=white)](https://www.shellcheck.net)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests)

**English** | [简体中文](README.zh-CN.md)

zl_bench is a set of pytest plugins and driver scripts for the benchmark suites of [FlagGems](https://github.com/flagos-ai/FlagGems) and [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm). It measures how a change to the [FlagTree](https://github.com/flagos-ai/FlagTree) Triton compiler affects operator performance, with the noise sources that usually swamp such a comparison under control.

</div>

## Contents

- [Features](#features)
- [Tested versions](#tested-versions)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Keeping up with upstream](#keeping-up-with-upstream)
- [FAQ](#faq)
- [Development](#development)
- [License](#license)

## Features

- **Same configs on both sides.** Record/replay pins the choices of Triton autotune and FlagGems libtuner, so an A/B measures the compiler change and not a different config. Without it, two runs of identical code can differ by around 10%.
- **Low-noise timing.** On backends whose device API exposes graph capture (CUDA/ROCm `CUDAGraph`, Ascend `NPUGraph`, ...), kernels are timed in a captured graph after an explicit warmup, keeping launch overhead and first-call compilation out of the numbers. Calls that cannot be captured fall back to `do_bench` and are marked in the log. Other backends keep the backend-aware `triton.testing.do_bench`, with launches still tracked.
- **IR for every measurement.** Each run keeps the backend's main IR (ttgir on GPU backends, ttadapter on Ascend, ...) that it actually used, per shape and with readable names, the ttir and compile options for offline recompilation, and which kernels each result row ran.
- **Compile-diff gate.** Recompile the recorded ttir with two compiler builds down to the backend's final binary (cubin, hsaco, mubin, npubin, ...) and A/B only the result rows whose kernels changed: one to two orders of magnitude faster than a full run.
- **Statistical A/B.** Both sides run interleaved on one device over repeated rounds; each row gets a verdict from a rank test and a sign test over the paired rounds, undecided rows get more rounds, and rows whose binary did not change serve as controls that measure the false-positive rate.
- **Batch screening.** Run the 2200+ benchmarks of both repos across visible devices, with timeouts, retries, resume and a per-row summary.
- **Authoritative shapes.** One yaml decides the shapes of every op, including benchmarks that hardcode theirs.

How it works: [docs/design.md](docs/design.md).

## Tested versions

zl_bench patches upstream internals, so it is tied to the upstream versions it was tested with. The table below lists the commits the plugins, inventory and shape sets were checked against; the [reference full run](#batch-runs) and `ops/dismiss.txt` were last screened at the previous revisions:

| Component | Commit | Date | Source |
|---|---|---|---|
| FlagGems | [`7832943bb3`](https://github.com/flagos-ai/FlagGems/commit/7832943bb3) | 2026-12-17 | `flagos-ai/FlagGems` master |
| FlagGems-vllm | [`8894e314`](https://github.com/flagos-ai/FlagGems-vllm/commit/8894e314) | 2026-12-17 | `flagos-ai/FlagGems-vllm` main |
| FlagTree | [`c6dac326c`](https://github.com/flagos-ai/FlagTree/commit/c6dac326c) | 2026-12-17 | `flagos-ai/FlagTree` main |

Environment: NVIDIA H20 (Hopper, driver 570.158.01), CUDA 13.0, PyTorch 2.11.0, Python 3.12, vLLM 0.20.2. With other upstream versions, rebuild the inventory and refresh the shape sets first ([Keeping up with upstream](#keeping-up-with-upstream)); each `run.log` records the backend, the Triton path and the git revisions of the compiler and the operator repo it ran with.

## Requirements

- A FlagTree-supported GPU; developed and tested on NVIDIA H20 (Hopper). Other vendors (Ascend, MThreads, MetaX, AMD/ROCm, ...) are prepared through `zl_bench/backends.py`: vendor detection, device visibility variables, compiler stage discovery, binary artifacts and launch metadata. The idle check is NVIDIA-only for now; see [Backends](docs/design.md#backends).
- Python 3.10+ and PyTorch
- A FlagTree build of Triton 3.6 (the plugins use `knobs.compilation.listener` and the kernel launch hooks)
- Checkouts of FlagGems and/or FlagGems-vllm

## Installation

Put zl_bench next to the FlagGems checkouts; if they live elsewhere, point `FLAGGEMS_MAIN_DIR` / `FLAGGEMS_VLLM_DIR` at them.

```
<workspace>/
├── zl_bench/
├── FlagGems/          # package flag_gems
└── FlagGems-vllm/     # package flaggems_vllm
```

```bash
cd <workspace>
pip install -r zl_bench/requirements.txt
pip install -e FlagGems --no-deps         # --no-deps leaves FlagTree's triton alone
pip install -e FlagGems-vllm --no-deps
```

The compiler under test is whatever `import triton` resolves to. To test a FlagTree build without installing it, prepend its `python/` dir: `PYTHONPATH=<FlagTree>/python`.

## Quick start

Check that the device is idle (`nvidia-smi` on NVIDIA), then benchmark one op:

```bash
cd zl_bench
OP=mm OP_FILE=mm DTYPES=bfloat16 SHAPE_FILE=shape/all_ops_single.yaml bash scripts/run_pytest.sh
```

```
>>> op=mm  mode=record  USE_FLAGTUNE=0
...
Operator: mm  (dtype=torch.bfloat16, mode=kernel, level=core)
Status     Torch Latency (ms)   Gems Latency (ms)   Gems Speedup         TFLOPS  Size Detail
--------------------------------------------------------------------------------------------
SUCCESS              0.003182            0.003061          1.040         36.998  [torch.Size([384, 384]), torch.Size([384, 384])]
>>> done. outputs in <zl_bench>/runs/mm_<timestamp>
```

The run dir holds the log, the autotune configs that were chosen and the IR ([Outputs](#outputs)). This was a **record** run: it tuned live, and two record runs are not comparable with each other. To compare compilers, follow [A/B comparison](#ab-comparison).

## Usage

### Selecting an op

A benchmark is `$FLAGGEMS_DIR/benchmark/test_<OP_FILE>.py::test_<OP>`: `OP` is the test function name without `test_`, `OP_FILE` the file name without `test_` and `.py` (subdirs such as `FLA/test_xxx` included). `ops/inventory_main.csv` and `ops/inventory_vllm.csv` list every op with its `op_file`.

```bash
OP=softmax OP_FILE=softmax bash scripts/run_pytest.sh                            # FlagGems
FLAGGEMS_DIR=../FlagGems-vllm OP=fused_marlin_moe_w4a16_mxfp4 \
  OP_FILE=fused_marlin_moe_w4a16_mxfp4 bash scripts/run_pytest.sh                # FlagGems-vllm
SHAPE_FILE=shape/all_ops_single.yaml bash scripts/run_pytest.sh                  # another shape set
```

Both repos have ops with the same name but different implementations; `FLAGGEMS_DIR` decides which one runs. Measurement is always one process on one device, which is what makes timings comparable; pick the device with the backend's visibility variable (`CUDA_VISIBLE_DEVICES` on NVIDIA, `ASCEND_RT_VISIBLE_DEVICES` on Ascend, `MUSA_VISIBLE_DEVICES` on MThreads, `MACA_VISIBLE_DEVICES` on MetaX, ...; the full table is in `zl_bench/backends.py`). The backend is detected the same way FlagGems/FlagGems-vllm detect it and logged at startup. The top of `run.log` records the triton path, the git revisions of the compiler and of the operator repo (`-dirty` when tracked files are modified) and the `FLAGTREE_*`/`TRITON_*`/`MLIR_*` variables, so the two sides of an A/B can be reconciled.

### A/B comparison

Record on the baseline compiler, then replay the recorded configs on the changed one:

```bash
# A: baseline compiler, records its autotune choices
PYTHONPATH=/path/FlagTree-base/python bash scripts/run_pytest.sh             # -> runs/<op>_<ts_A>/
# B: changed compiler, replays A's choices
PYTHONPATH=/path/FlagTree-dev/python REPLAY_FROM=$PWD/runs/<op>_<ts_A> bash scripts/run_pytest.sh
# Gems latency per row, ratio A/B (>1: B is faster)
python -m zl_bench.tools.ab_compare runs/<op>_<ts_A> runs/<op>_<ts_B>
```

This single comparison is a quick look. GPUs of one box differ systematically by a few percent (3–4% on an 8×H20 box) and single rows are noisy, so draw conclusions from [repeated rounds](#repeated-measures-ab).

- B must use `REPLAY_FROM`: two record runs tune independently and can pick different configs, a difference large enough to hide the change under test ([why](docs/design.md#why-replay)).
- B reuses A's archived `shapes.yaml` unless `SHAPE_FILE` is set, so refreshing the shape sets does not break old baselines.
- `USE_FLAGTUNE` must be the same on both sides.
- Point `REPLAY_FROM` at the original record: replay runs write no `autotune_records/`.
- For IR differences, diff `ir/<shape>/<kernel>/` of the two runs.

**Read the markers in `run.log`.** `AUTOTUNE_REPLAY_FALLBACK` means a recorded config was missing or failed to compile and that point was tuned live, so it no longer uses A's config (`zl_bench/tools/ab_compare.py` flags such ops `[replay_fallback]`). The reason says what was missing: the whole record (`record_missing`), every config of a kernel (`kernel_missing`, printed once per kernel) or one key (`key_missing`); with the `_no_evict` suffix the retry reused the bad config, so treat the point as unverified. `BENCHMARK_DIRECT_NO_GRAPH` marks points timed with plain `do_bench` because the call cannot be graph captured (`phase=host_sync`: it synchronizes with the host); both sides fall back alike, but those numbers are noisier, especially for sub-millisecond kernels ([details](docs/design.md#timing)). Older logs' `BENCHMARK_DIRECT_NO_CUDAGRAPH` is accepted too.

### Repeated-measures A/B

`zl_bench/tools/ab_run.py` replays one record (a run or batch dir made in record mode, usually with the A side's compiler) on two compiler setups for several rounds; `zl_bench/tools/ab_compare.py` turns the rounds into a verdict per result row.

```bash
# A side and B side: a PYTHONPATH each, or one build with a compile switch (--a-env / --b-env)
python -m zl_bench.tools.ab_run --record runs/<record> --ops softmax mm \
  --a-pythonpath /path/FlagTree-base/python --b-pythonpath /path/FlagTree-dev/python \
  --rounds 6 --until-decided --out runs/ab_dev
python -m zl_bench.tools.ab_compare runs/ab_dev -v --csv runs/ab_dev/rows.csv
```

- Each (op, round) runs A and B back to back on one device, A first in odd rounds and B first in even ones, so per-device bias and slow drift cancel. Items share one queue over all devices, longest first; every run is a fresh process, so rounds are independent samples. Each run gets the same handling as in a [batch](#batch-runs) (timeout, retries, idle-device check). `<out>/r<k>_a` and `r<k>_b` are laid out like batch dirs. Rerunning with the same `--out` and the same sides, record, `--dtypes` and `--shape-file` resumes: rounds that passed on both sides are kept, and a round with a failed or missing side is rerun on both, so that its two sides stay a pair on one device. Ctrl-C (or SIGTERM, or a closed terminal) stops the runs under way, exits with 130 and leaves the dir resumable; the round that was cut short counts for nothing until it is rerun.
- Verdict per row ([details](docs/design.md#statistics)), given at least `--min-rounds` (6) rounds: `faster` / `slower` when the medians differ by more than `--threshold` (0.5%) and one of two tests shows the difference: the two-sided Mann-Whitney test at p < `--alpha` (0.01), or the pairing, when every round points the same way and the sign test over the rounds is below `--alpha-paired` (0.05; six agreeing rounds are p = 0.031). `same` within the threshold, or at p ≥ `--clear` (0.1) when the pairing shows nothing; otherwise `undecided`. The two tests face different noise. The rank test pools the rounds, so the few percent between GPUs count against it: a 2% effect present in every round can sit at p = 0.2. The two sides of a round share a GPU, so a pair cancels it. The CSV carries `p`, `p_paired` and, for a faster/slower row, the test that showed it (`basis`: `rank` or `pairing`). `--until-decided` adds `--step` rounds to ops with undecided rows up to `--max-rounds` (14).
- `gap = median(A) / median(B) − 1`, positive when B is faster. It is the effect of the compiler change under the record's configs, not of each side at its own best ([why](docs/design.md#each-side-at-its-best)).
- With `--gate <ir_gate out>` (next section), rows whose kernels compiled to the same binary on both sides are controls: they cannot differ, so `zl_bench/tools/ab_compare.py` reports how many of them the rule calls faster or slower, the measured false-positive rate. A row the gate cleared is a control only if both sides also launched the same binaries in every round, which each run records; if they differ the row is **diverged** and counts as a result, and if a run could not tell, or had an `AUTOTUNE_REPLAY_FALLBACK` and recorded no binaries, it is unknown: the gate compared the recorded configs, not what such a run launched.
- **Recheck weak results on fresh rounds.** A row with a small or noisy gap was selected and judged on the same samples, which overstates it. `zl_bench/tools/ab_compare.py --recheck-list` writes the ops with such rows (|gap| < 2%, |gap| < 2× the samples' coefficient of variation, do_bench timing, a round in which a side failed after measuring the row, or a verdict only the pairing shows); `zl_bench/tools/ab_run.py --add-rounds 6` gives them new rounds numbered after the existing ones; `zl_bench/tools/ab_compare.py --confirm <first>-<last>` (the range `zl_bench/tools/ab_run.py` prints) judges every row on the other rounds and keeps a faster/slower row only if the new rounds alone reproduce it, one-sided at `--confirm-alpha` (0.05): by the rank test, or by every new round agreeing. A row that is not reproduced becomes `undecided`. Fewer than four new rounds cannot show anything at 0.05, and four that all agree while their samples overlap cannot either (the pairing needs five); such a row is reported as `too_few_rounds` and keeps its verdict, so add at least five. If the added rounds are interrupted or have failures, rerun with `--from-round <first>` (`zl_bench/tools/ab_run.py` prints the command): without it a rerun would start another range after the highest round so far.

  ```bash
  python -m zl_bench.tools.ab_compare runs/ab_dev --gate runs/gate_dev --recheck-list runs/ab_dev/recheck.txt
  python -m zl_bench.tools.ab_run <same sides, record, --dtypes and --shape-file> --out runs/ab_dev --ops-file runs/ab_dev/recheck.txt --add-rounds 6
  python -m zl_bench.tools.ab_compare runs/ab_dev --gate runs/gate_dev --confirm 15-20 --csv runs/ab_dev/rows.csv
  ```

  Run `--until-decided` before the recheck: once fresh rounds exist, analyze with `--confirm` so they stay separate.

### Compiler changes: gate first

After a FlagTree pass change most kernels still compile to the same binary, so a full A/B is slow and mostly measures noise. Gate first:

```bash
# 1. Record a baseline batch once, on the multi-shape set; every run dir keeps ttir/ and rows.tsv
PYTHONPATH=/path/FlagTree-base/python python -m zl_bench.tools.run_batch --all --shape-file shape/all_ops_multi.yaml \
  --dtypes "bfloat16 float16" --op-timeout 7200 --batch-dir runs/base_multi

# 2. Recompile the recorded ttir with both builds down to the final binary (no device, minutes)
python -m zl_bench.tools.ir_gate runs/base_multi --base /path/FlagTree-base/python --new /path/FlagTree-dev/python \
  --out runs/gate_dev
#    One build, two compile switches: same path for both, plus --base-env FLAGTREE_XXX=0 --new-env FLAGTREE_XXX=1

# 3. Repeated-measures A/B of the ops with a changed row, replaying the baseline configs
python -m zl_bench.tools.ab_run --record runs/base_multi --ops-file runs/gate_dev/changed_ops.txt \
  --a-pythonpath /path/FlagTree-base/python --b-pythonpath /path/FlagTree-dev/python \
  --dtypes "bfloat16 float16" --gate runs/gate_dev --until-decided --out runs/ab_dev
python -m zl_bench.tools.ab_compare runs/ab_dev --gate runs/gate_dev -v --csv runs/ab_dev/rows.csv
```

- Record on the multi-shape set. Kernel variants depend on the shape; a variant only a second shape uses is invisible in a single-shape record, so the gate can only clear what was recorded.
- The gate recompiles the variants the measurement used and compares the backend's final binary and the launch metadata (shared memory, warps, scratch memory, launch mode). The target (backend, arch, warp size) comes from the recorded metadata and the stage pipeline from the backend itself, so the same gate works for every FlagTree backend. A variant is unchanged if and only if both are identical: the measured kernel is then the same binary, so there is nothing to measure. The main IR decides neither way: a later stage can change the binary under an unchanged main IR, and a reordered main IR can end in the same binary. `variants.tsv` shows, per variant, the first stage that differs (in parentheses when the binary is the same nonetheless), whether the main IR (ttgir, ttadapter, ...) changed, was only reordered or stayed the same, and the main IR ops whose count changed. `--stage ir` stops after the main IR for a quicker first look, where any main IR difference counts as a change; without `--base` the recorded main IR is the baseline, which also limits the gate to `--stage ir`.
- `rows.tsv` of the gate marks each result row changed if a kernel it ran changed (from the run's own `rows.tsv`), so an op that only changed in one shape's kernel does not turn its other rows into results; those rows become controls. A row without kernels is cleared only if the run's rows account for every variant it used; otherwise it is unknown. Runs recorded without row tracking are judged per op. `changed_ops.txt` and `all_ops.txt` name ops the way `--ops` takes them; for a single-op record that needs the `spec=` line a current `scripts/run_pytest.sh` logs.
- What the gate clears is the recorded variants, compiled with the recorded options. Whether an A/B side launched those is checked on the runs themselves: every run records the binaries its rows launched (`rows.tsv`, column `binaries`: the final binary's code and the launch metadata, without line info), and `zl_bench/tools/ab_compare.py --gate` reports a row the gate cleared whose two sides ran different binaries as **diverged**, a result and not a control. That happens when an operator library sets a compile option only where the compiler has it (FlagGems-vllm does so for FlagTree's `pipeline_*` options, per kernel and as one more dimension of a tuning space), and after a replay fallback. `zl_bench/tools/ir_gate.py` warns when a build has compile options the record or the other build lacks. Then replay every recorded op once on both sides (`zl_bench/tools/ab_run.py --ops-file <gate>/all_ops.txt --rounds 1 --gate <gate> ...`), write the ops with diverged rows (`zl_bench/tools/ab_compare.py <ab> --gate <gate> --diverged-list <file>`), and run step 3 on both lists: `cat <gate>/changed_ops.txt <file> > ops.txt`, then `--ops-file ops.txt` (an op named in both is run once).
- A changed binary does not imply a performance change; step 3 decides. Check the generated assembly before trusting a big swing: assembler scheduling alone can make the same main IR twice as slow on another build (e.g. ptxas load batching on NVIDIA).

### Batch runs

`zl_bench/tools/run_batch.py` runs `scripts/run_pytest.sh` for each selected op, sharded across visible devices and serial within each device.

```bash
# Every collectable op of both repos, minus unconditional skips and ops/dismiss.txt
python -m zl_bench.tools.run_batch --all --gpus 0,1,2,3,4,5,6,7 --dtypes bfloat16
# A subset: main repo by default, vllm: prefix for the other; @op_file for same-named tests
python -m zl_bench.tools.run_batch --ops softmax vllm:fused_marlin_moe_w4a16_mxfp4 nextafter_@nextafter_
# Several shapes per op instead of one
python -m zl_bench.tools.run_batch --ops-file my_ops.txt --shape-file shape/all_ops_multi.yaml
# Resume: reuse PASS/SKIP, rerun FAIL/TIMEOUT
python -m zl_bench.tools.run_batch --all --batch-dir runs/batch_xxx --resume
# Replay an earlier batch per op (shapes also default to that batch's)
python -m zl_bench.tools.run_batch --ops-file my_ops.txt --replay-root runs/batch_xxx
# Extra environment for every op, e.g. a compiler switch
python -m zl_bench.tools.run_batch --ops-file my_ops.txt --env FLAGTREE_XXX=1
```

- Each op runs in its own process, so a device crash only loses that op, and `<batch>/<repo>/<op>/` has the same layout as a single-op run.
- `--op-timeout` (default 1800 s) kills a hung op and records `TIMEOUT` without retry. Test failures and signal kills are retried up to twice, stopping as soon as the same exit code repeats. A retry reuses the op's dir: the earlier attempt's log is kept as `run.attempt<n>.log`, its IR is replaced.
- With `--dtypes`, an op that rejects the dtype is rerun without the filter (`dtype_fallback`); any other failure without a SUCCESS row gets one last unfiltered run (`dtype_rescue`).
- Runtime skipif and xfail count as SKIP. Only PASS and SKIP are marked complete for `--resume`. A test that passes without printing a FlagGems result table (a correctness test, a benchmark with an output format of its own) is a FAIL: there is nothing for the tools to read.
- `ops_status.csv` has one row per op the batch dir holds (status, GPU, time, rows, notes) and is updated as ops finish; a resumed or later run of the same dir keeps the rows of the ops it does not run again. `summary.csv` has one row per result row, and `zl_bench/tools/batch_summary.py` rebuilds it for older batches. Read the notes column first: it counts `no_graph_rows`, `replay_fallback` and `graph_oom_retry`, and flags `shape_keys_unused` (the op did not measure the shape file's shapes) and `ir_dump_failed`; a PASS with one of these is not the measurement it looks like.
- Ctrl-C (or SIGTERM, or a closed terminal) stops the runs under way and exits with 130; `--batch-dir <dir> --resume` goes on from there. Under `nohup` the batch survives its terminal as usual.
- On NVIDIA, before an op starts its GPU must be idle: no process in `nvidia-smi`, and under 1 GiB in use (processes of other containers are not listed). A neighbour on the same GPU skews both timing and tuning, so the batch waits (`--busy-gpu wait`, the default; `warn` measures anyway and notes `gpu_busy`). GPU numbers follow `nvidia-smi` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`). Other vendors have no idle probe yet; the check is skipped with one warning.
- Batch numbers are a screen: devices running side by side couple through power and thermals. Confirm suspects with a [repeated-measures A/B](#repeated-measures-ab).

**Reference full run** (previous screen, 7×H20, `--dtypes bfloat16`, single-shape set): `--all` selected 1876 ops and took 5 h 55 min, 38 GPU-hours in all. PASS 1822, SKIP 54, and all 10241 result rows were SUCCESS. Every SKIP is upstream's: a skipif (a missing TransformerEngine or vLLM reference, another vendor or architecture, a launch that needs several ranks or GPUs) or an xfail. An op takes 46 s at the median (43 s without a retry, 79 s when it is rerun, mostly without the dtype filter), 112 s at the 90th percentile and up to 24 minutes (`convolution_double_backward`). The ops that fail for upstream or environment reasons, or print no FlagGems result table, are listed in `ops/dismiss.txt`. On the multi-shape set an op takes about a minute at the median and up to two hours in record mode (`chunk_gdn2`), so give it `--op-timeout 7200`. On the current inventory `--all` selects 2200 ops (1911 FlagGems, 289 FlagGems-vllm); rerun the screen after an upstream update to refresh these numbers.

### Faster sweeps on multiple devices

With many shapes, most of the wall time goes to the autotune sweep rather than the measurement. `PARALLEL_WARMUP_GPUS=N` runs the sweep on N devices and then measures serially on one device as usual:

```bash
PARALLEL_WARMUP_GPUS=8 SHAPE_FILE=shape/all_ops_multi.yaml bash scripts/run_pytest.sh
```

Outputs, replay and the result table are unchanged. Shards running side by side disturb each other, which can change which config wins; the log then warns:

```
WARNING 1 config key(s) got different winners across shards — parallel interference reached the sweep
```

With no conflicts the configs can be trusted; with many, rerun without `PARALLEL_WARMUP_GPUS` before drawing conclusions. The plugin does nothing under `REPLAY_FROM`, with fewer than two visible devices, or when no entry of the shape set has two shapes to split (the single-shape set) ([details](docs/design.md#parallel-sweep)).

## Configuration

`scripts/run_pytest.sh` is configured through environment variables; `zl_bench/tools/run_batch.py` sets them per op from its own flags (see `--help`). The upstream level and mode are fixed to `--level core --mode kernel`; edit the pytest command in `scripts/run_pytest.sh` to change them.

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `OP` | `mm` | test function name without `test_` |
| `OP_FILE` | `mm` | benchmark file name without `test_` and `.py` |
| `FLAGGEMS_DIR` | `$FLAGGEMS_MAIN_DIR`, else `../FlagGems` | repo of the op under test |
| `FLAGGEMS_MAIN_DIR` / `FLAGGEMS_VLLM_DIR` | `../FlagGems` / `../FlagGems-vllm` | the two checkouts, as used by `zl_bench/tools/run_batch.py` and `zl_bench/tools/gen_inventory.py` |
| `SHAPE_FILE` | record: `shape/all_ops_multi.yaml`; replay: `$REPLAY_FROM/shapes.yaml` | shape set; ops without an entry use upstream's default shapes |
| `DTYPES` | empty: upstream's dtype sweep | space-separated dtype whitelist, e.g. `"bfloat16 float16"` |
| `REPLAY_FROM` | empty: record mode | recorded run dir whose autotune choices to replay |
| `USE_FLAGTUNE` | `0` | `1` uses the FlagTune expanded tuning space (slow full search on first run); same value on both A/B sides |
| `PARALLEL_WARMUP_GPUS` | empty: serial | shard the autotune sweep across N (≥2) visible devices |
| `GRAPH_MAX_CALLS` | `1000` | most calls unrolled into one captured graph; `0` = no cap ([details](docs/design.md#graph-size)) |
| `OUT_DIR` | `runs/<op>_<timestamp>` | output dir |
| `FLAGGEMS_PERF_COLOR` | empty: auto by tty | `always`/`never` for terminal color; `run.log` is always plain |

### Shape sets

A shape set is a yaml whose top-level keys are op_names (the `op_name` given to upstream's `Benchmark`, usually equal to `OP`) or Benchmark class names:

```yaml
softmax:
  shapes:
    - [1024, 1024]
    - [64, 512, 512]
```

| File | Content |
|---|---|
| `shape/all_ops_single.yaml` | one curated shape per op; default of `zl_bench/tools/run_batch.py` |
| `shape/all_ops_multi.yaml` | several shapes per op; default of `scripts/run_pytest.sh` |

- Both `all_ops_*` sets include the keys of upstream's `core_shapes.yaml` (the single set keeps one shape of each). `--shape_file` replaces core_shapes rather than extending it, and without class-name keys such as `BlasBenchmark` the BLAS family would fall back to 1-D shapes and fail.
- The key is the benchmark's op_name, not the name of the test, and the two repos do not always agree on it: `test_flash_attn_varlen_opt_func` is `flash_attn_varlen_opt_func` in FlagGems and `flash_attn_varlen_func` in FlagGems-vllm. The `op_names` column of `ops/inventory_*.csv` has the key of most tests; where it is empty the op_name is not a literal in the test, so read the benchmark, or the `shapes of ...` line of a run.
- Where one name means two things, scope the key: `vllm:<name>` applies to FlagGems-vllm only, `ascend:<name>` to one vendor (the names in `zl_bench/backends.py`), `vllm@mthreads:<name>` to that repo on that vendor; precedence is plain < repo < vendor < repo@vendor. `fused_recurrent_gated_delta_rule` takes a sequence length in FlagGems and a case name in FlagGems-vllm, so the shared sets carry `vllm:fused_recurrent_gated_delta_rule` and no plain key. Upstream knows nothing of scopes: `scripts/run_pytest.sh` resolves the set for the repo under test and the detected vendor (`zl_bench/tools/shape_set.py`; the vendor is detected only when the set has vendor-scoped keys) into the run's `shapes.yaml`, which is also what a replay reuses. Upstream swaps in backend-specific core_shapes for some vendors (enflame, kunlunxin); add vendor-scoped entries when a backend needs different shapes.
- Ops without an entry run upstream's default shapes, or those of a class-name key that applies to them. For ops that hardcode their shapes that means all of them (16 large MoE shapes for marlin, minutes instead of seconds), so give new or renamed ops of that kind an entry in both sets. An op whose shapes are not what the generic `Benchmark` key holds needs one too: `hc_combine` reads five-element shapes and fails on the two-dimensional one that key hands it.
- Every run logs where its shapes came from (`shapes of <op_name>: 1 of the 1 of key '<key>'`), and prints `SHAPE_KEYS_UNUSED` when that cannot be what the shape file meant: no key applies to the op at all, the key sits on the test's name instead of the op_name, or the benchmark has an entry but measures shapes of its own. Falling back to a class-name key is not reported, so in the `all_ops_*` sets, which carry a `Benchmark` key, an op that hardcodes its shapes and has no entry shows only as the log line `shapes of <op_name>: its own N (class key 'Benchmark' not used)`.
- Benchmarks parameterized by cases that never read shapes (e.g. `scaled_mm_benchmark`) always run their built-in shapes ([details](docs/design.md#shape-override)).

### Plugins

`scripts/run_pytest.sh` loads its plugins from the `PLUGINS` array; comment out a line to disable one. What each plugin does and when to turn it off: [docs/design.md](docs/design.md#plugins).

## Outputs

```
runs/softmax_20260716-031752/
├── run.log              # full log with the result tables, ANSI stripped
├── shapes.yaml          # the shape set used
├── autotune_records/    # autotune configs chosen in record mode, read by REPLAY_FROM
│   └── softmax.json
├── rows.tsv             # per result row: shape, the kernels it ran (cache hashes) and their binaries
├── ir/                  # main IR of the variants actually used, per shape
│   ├── 1024x1024/softmax_kernel_inner/w4s3__bf16.ttgir   # .ttadapter on Ascend, ...
│   ├── index.tsv        # every compiled variant: shape, file, launches, constexprs, cache hash
│   └── naming.md        # legend of the abbreviated file names
└── ttir/<cache hash>/   # ttir and compile options of the variants used, input of zl_bench/tools/ir_gate.py
```

- Only variants used by the measurement are written; sweep losers appear in `index.tsv` only.
- File names list the constexprs that differ within a (shape, kernel) group, abbreviated (`BLOCK_SIZE_M` → `BSM`), then `w{warps}s{stages}`; ties are broken by dtype, argument specialization or hash ([details](docs/design.md#ir-dump)).
- Kernels launched outside input construction and measurement, such as module-level probes, go to `shape_unknown/`.
- `rows.tsv` follows the order of the result tables in `run.log`: row `i` of a table maps to the kernels its measurement launched (scope `timed`), which is how `zl_bench/tools/ir_gate.py` attributes changes to rows. A row for which nothing was launched in a timed function (a benchmark that times with its own harness, or a run without `zl_bench.plugins.graph_timing`) gets every kernel launched for its input (scope `row`). The `shape` column is the shape the benchmark's input iterator was at, or `input<i>` for the i-th input of an iterator that walks no shapes.
- The `binaries` column of `rows.tsv` identifies what those kernels are as binaries: one fingerprint per kernel over its name, the code of its final binary artifact (debug sections left out of ELF images) and the launch metadata; `-` for a row that launched no kernel, `?` where the run could not tell. Unlike the cache hash, which differs between any two compiler builds, it is equal when two builds emit the same binary, which is what `zl_bench/tools/ab_compare.py` compares between the sides of an A/B.
- The IR is written at process exit, also after a device error that ends the session; not when the process itself dies (a segfault, an abort, a timeout kill).

## Keeping up with upstream

1. Update both checkouts (for forks: `git fetch upstream && git merge --ff-only upstream/<branch>`).
2. Rebuild the inventory and refresh the shape sets:

   ```bash
   python -m zl_bench.tools.gen_inventory --verify-collect
   python -m zl_bench.tools.gen_inventory --refresh-shapes shape/all_ops_single.yaml --one-shape
   python -m zl_bench.tools.gen_inventory --refresh-shapes shape/all_ops_multi.yaml
   ```

   Check every shape set afterwards, the curated ones (anything other than `all_ops_*`) in particular, since `--refresh-shapes` never rewrites those; add a `--check-shapes <file>` for each set of your own. It exits with 1 on a problem and writes nothing:

   ```bash
   python -m zl_bench.tools.gen_inventory $(printf -- '--check-shapes %s ' shape/*.yaml)
   ```

   A key matching no current op_name is **silently ignored at run time**: upstream falls back to the benchmark's own hardcoded shapes, the run looks clean, and the numbers are for shapes you did not ask for. The check reports such keys, keys that sit on the name of a test whose benchmark reads another op_name, and as a note the op_names that share a hardcoded-shape Benchmark class with a key of the set but have none themselves (in a curated set usually one repo's name for the benchmark, left out). At run time the same drift shows as `SHAPE_KEYS_UNUSED` in a set without class-name keys; in the `all_ops_*` sets the op falls to the `Benchmark` key and only the log line `shapes of ...: its own N` tells, so run the check. A lost IR dump shows as `IR_DUMP_FAILED` / `ROWS_TSV_FAILED`. A batch carries these markers into the notes of `ops_status.csv`.

   `--refresh-shapes` keeps the op_name keys that still exist upstream and syncs the core_shapes keys. Keys of renamed ops move to `shape/<name>.unmatched.yaml`: map them to the new name (`grep -rn 'op_name=' $FLAGGEMS_DIR/benchmark/test_<op>.py`), move them back and delete the file.
3. Run a full screen. Rerun what fails with upstream's own pytest (`cd $FLAGGEMS_DIR && python -m pytest benchmark/test_<op_file>.py::test_<op> --level core --mode kernel`, no plugin and no shape file): a failure that is still there is upstream's or the environment's and goes into `ops/dismiss.txt` with the reason and date; one that is gone is the shape set's or a plugin's and is to be fixed here. Now and then rerun the dismissed ops with `--ops-file ops/dismiss.txt` and remove those that pass again.
4. Update [Tested versions](#tested-versions) and the reference full run to the commits you screened.

`ops/inventory_*.csv` has one row per test function: `repo`, `op`, `op_file`, `file`, `marked_skip` (unconditional `pytest.mark.skip`), `collected` (pytest collect check) and `op_names` (the op_names found in the test, including derived `_backward` names and baseline module `OP_NAME` constants; empty where the name is computed). Ops with `marked_skip=yes` or `collected=no` (e.g. FlagGems-vllm ops importable only on Ascend) are not part of `--all`.

## FAQ

- **The same op shows a different gap in another A/B.**

  Check whether the two used the same record. Each record tunes its own configs, and the effect of a compiler change can depend strongly on the config (several-fold for some ops). A gap is the effect under one record's configs; compare A/Bs only on the same record.

- **`zl_bench/tools/ab_compare.py` leaves rows undecided.**

  Either they have fewer than `--min-rounds` rounds, or their gap is above the threshold and neither test shows it yet: the rank test is between 0.01 and 0.1 and the rounds do not all point one way. A row that `--confirm` did not reproduce is undecided too. Run `zl_bench/tools/ab_run.py --until-decided` with a higher `--max-rounds`; rows that stay undecided are small or unstable effects.

- **My latency differs a lot from someone else's.**

  Check that the device is not shared (the vendor's device query, e.g. `nvidia-smi`), then whether they used graph timing: for small shapes such as M=1, launch overhead dominates and plain `do_bench` can read 2× or more; large shapes mostly agree.

- **Same shapes, nothing changed, yet two runs give different speedups.**

  Expected for two record runs: each sweeps again, and timing noise makes them pick different configs. Replay one from the other.

- **The first run of an op is very slow.**

  Either `USE_FLAGTUNE=1`, whose first run searches the whole FlagTune space (over ten minutes for marlin, with `run.log` sitting on the test name meanwhile), or a libtuner op sweeping for the first time (about 50 minutes for mm). Winners persist in the libtuner cache (`~/.flaggems/config_cache/` for FlagGems, `~/.flagdnn/config_cache/` for FlagGems-vllm; `FLAGGEMS_CACHE_DIR` moves both), after which the same shapes take seconds. With the default `USE_FLAGTUNE=0` one shape usually takes around ten seconds of measurement, on top of the fixed cost of a run (next entry); for many shapes use `PARALLEL_WARMUP_GPUS`. A third cause is an op that hardcodes its shapes and has no entry in the shape set: it runs all of them (`SHAPE_KEYS_UNUSED`, or `shapes of ...: its own` in the log).

- **Every op takes about 40 seconds, even a trivial one.**

  That is the fixed cost of a run in a fresh process, which keeps an op's crash, its tuning state and its Triton cache to itself. Most of it is importing the operator library: about 18 s for `flag_gems` and 23 s for `flaggems_vllm` on an H20 box. A batch adds about 3 s for the idle-device check.

- **Should I pass `--warmup` or `--iter`?**

  No. The warmup budget drives the explicit warmup before capture, and the 100 ms iteration budget is converted to a count from the kernel time.

- **A shape dir under `ir/` is missing files.**

  Check the `launches` column of `index.tsv`: variants that never ran outside the sweep for that shape are not written. Fallback markers in `run.log` explain unusual cases.

- **An op in a batch is SKIP.**

  The `SKIPPED [...]` lines at the end of its `run.log` give the reason, usually an upstream skipif (missing reference implementation, unsupported architecture).

## Development

```
zl_bench/
├── pyproject.toml / requirements.txt
├── README.md / README.zh-CN.md
├── scripts/run_pytest.sh           single-op entry
├── docs/                           design notes (English / 简体中文)
├── ops/                            op inventories and the batch exclusion list
├── shape/                          shape sets (repo/vendor scopes resolved per run)
├── tests/                          unit tests of the device-free logic
└── zl_bench/
    ├── backends.py                 vendor/device abstraction: detection, visibility, graph capability
    ├── binary_id.py                final-binary fingerprint (ELF sections minus debug info)
    ├── fg_benchmark.py             shared access to the upstream Benchmark classes
    ├── shape_scope.py              shape-label walk during input iteration
    ├── term_style.py               terminal colors and tags
    ├── timing_scope.py             marks the timed region for row tracking
    ├── plugins/                    pytest plugins loaded by scripts/run_pytest.sh
    │   ├── parallel_warmup.py      autotune sweep sharded across devices
    │   ├── seed.py                 reproducible inputs
    │   ├── shape_override.py       shape yaml authoritative
    │   ├── autotune_record.py      record/replay autotune configs
    │   ├── graph_timing.py         backend graph timing or backend do_bench
    │   ├── pretty_report.py        compact, colored result table
    │   └── ir_dump.py              IR, kernels per row and rows.tsv
    └── tools/                      command-line drivers
        ├── run_batch.py            batch entry
        ├── ab_run.py               repeated-measures A/B driver
        ├── ab_compare.py           per-row verdicts and gate comparison
        ├── ab_stats.py             verdict rule and Mann-Whitney test
        ├── ir_gate.py              compile-diff gate
        ├── gen_inventory.py        op inventory and shape-set refresh
        ├── shape_set.py            shape set scoping and resolution
        └── batch_summary.py        run.log parsing and summary.csv
```

```bash
pip install -r requirements.txt ruff
ruff check .
shellcheck scripts/run_pytest.sh
python -m pytest
```

CI (`.github/workflows/ci.yml`) runs these checks on Python 3.10 and 3.12. Measurements need a device and the upstream repos and are not part of CI; after changing a plugin, run a small batch that covers both repos, the special input paths and the do_bench fallback, and check that each run's `rows.tsv` has one line per result row:

```bash
python -m zl_bench.tools.run_batch --ops abs mm softmax conv1d_padding perf_unique2 vllm:fused_marlin_moe_w4a16_mxfp4 \
  vllm:flash_mla_sparse_fwd --dtypes bfloat16
```

## License

MIT — see [LICENSE](LICENSE).
