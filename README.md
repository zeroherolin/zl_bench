<div align="center">

# ZL_BENCH — Operator-level A/B benchmarking of Triton compiler changes on FlagGems

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Triton 3.6 (FlagTree)](https://img.shields.io/badge/Triton-3.6%20%28FlagTree%29-6E40C9)](https://github.com/flagos-ai/FlagTree)
[![Built on FlagGems](https://img.shields.io/badge/built%20on-FlagGems-0969DA)](https://github.com/flagos-ai/FlagGems)
[![Built on FlagGems-vllm](https://img.shields.io/badge/built%20on-FlagGems--vllm-0969DA)](https://github.com/flagos-ai/FlagGems-vllm)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](unittest)
[![Backend: NVIDIA Hopper](https://img.shields.io/badge/Backend-NVIDIA%20Hopper-76B900?logo=nvidia&logoColor=white)](#requirements--installation)
[![Backend: PPU ZW810E](https://img.shields.io/badge/Backend-PPU%20ZW810E-d95926)](#requirements--installation)
[![Backend: MTT S5000](https://img.shields.io/badge/Backend-MTT%20S5000-199e70)](#requirements--installation)
[![Backend: MetaX C550](https://img.shields.io/badge/Backend-MetaX%20C550-c98500)](#requirements--installation)
[![Backend: HCU BW1000 (pending)](https://img.shields.io/badge/Backend-HCU%20BW1000%20%28pending%29-9085e9)](#requirements--installation)

**English** | [简体中文](README.zh-CN.md)

zl_bench is a set of pytest plugins and drivers for the benchmark suites of [FlagGems](https://github.com/flagos-ai/FlagGems) and [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm). It measures how a change to the [FlagTree](https://github.com/flagos-ai/FlagTree) Triton compiler affects operator performance while keeping tuning, timing and compiler noise under control.

</div>

## Features

- **Same configs on both sides.** Record/replay pins Triton autotune and FlagGems libtuner choices.
- **Low-noise timing.** Uses the backend's graph capture after an explicit warmup where available and usable; otherwise keeps the backend-aware `do_bench` (MTT uses `do_bench` throughout because MUSA capture gets stuck on autograd/host-sync ops). Uncapturable calls fall back and are marked.
- **IR and compile-diff gate.** Each run records its main IR per shape and ttir for offline recompilation; `ir_gate.py` recompiles only the variants a compiler change touches.
- **Statistical A/B and batch screening.** Interleaved rounds with per-row verdicts, plus a resumable multi-device batch driver.
- **Authoritative shapes.** One yaml decides shapes for every benchmark, including ones that hardcode their own.
- **Per-platform operator lists.** `ops/hopper-common.txt`, `ops/ppu-common.txt`, `ops/ppu-spec.txt`, `ops/mthreads-common.txt`, `ops/mthreads-spec.txt`, `ops/metax-common.txt` and `ops/metax-spec.txt` separate the common benchmark path from PPU-, MTT- and MetaX-specific tests; shapes are shared across target platforms.

Design details and rationale: [docs/design.md](docs/design.md).

## Tested versions

zl_bench patches upstream internals and is tied to the versions it was checked against:

| Component | Commit | Date | Source |
|---|---|---|---|
| FlagGems | [`7832943bb3`](https://github.com/flagos-ai/FlagGems/commit/7832943bb3) | 2026-12-17 | `flagos-ai/FlagGems` master |
| FlagGems-vllm | [`8894e314`](https://github.com/flagos-ai/FlagGems-vllm/commit/8894e314) | 2026-12-17 | `flagos-ai/FlagGems-vllm` main |
| FlagTree | [`c6dac326c`](https://github.com/flagos-ai/FlagTree/commit/c6dac326c) | 2026-12-17 | `flagos-ai/FlagTree` main |

Environments used for validation: NVIDIA Hopper (`H20-3e`; CUDA 13.0, PyTorch 2.11.0, Python 3.12, vLLM 0.20.2), PPU ZW810E (PPU SDK 2.1.0, PyTorch 2.10.0+v0.1.0.ppu2.1.0, Python 3.12, vLLM 0.20.1+v0.1.0.ppu2.1.0), MTT S5000 (MUSA 4.3.5, PyTorch 2.7.1, torch_musa 2.7.1, Python 3.10, vLLM 0.20.3.dev0+gbc150f502) and MetaX C550 (MACA 3.7.0.38, PyTorch 2.8.0+metax3.7.0.7, Python 3.12, vLLM 0.20.0). Full single-shape screens ran on these environments; ops that fail on the pinned stack stay in `ops/dismiss.txt` (`vendor=nvidia` for vLLM 0.20.2 API gaps, `vendor=thead` for PPU/FlagTree/torch/vLLM limits, `vendor=mthreads` for MTT/FlagTree/torch_musa/vLLM limits, `vendor=metax` for MetaX/FlagTree/torch/vLLM limits) until rechecked. After an upstream update, refresh the inventory and shape sets ([Keeping up with upstream](#keeping-up-with-upstream)).

## Requirements & installation

- One of the five target platforms (`python/backends.py` knows only these). Validated platforms carry a `Backend:` badge above; the others are wired in `python/backends.py` and await on-machine validation:

| Platform | Upstream vendor key | Validation |
|---|---|---|
| NVIDIA Hopper | `nvidia` | validated on `H20-3e` |
| PPU ZW810E | `thead` | validated on PPU-ZW810E |
| MTT S5000 | `mthreads` | validated on MTT S5000 |
| MetaX C550 | `metax` | validated on MetaX C550 |
| HCU BW1000 | `hygon` | pending |

  The idle probe covers NVIDIA (`nvidia-smi`), PPU (`ppu-smi`), MTT (`mthreads-gmi`) and MetaX (`mx-smi`); Hygon warns once and proceeds.
- Python 3.10+, PyTorch, and a FlagTree build of Triton 3.6.
- Checkouts of FlagGems and/or FlagGems-vllm.

```
<workspace>/
├── zl_bench/
├── FlagGems/          # package flag_gems
└── FlagGems-vllm/     # package flaggems_vllm
```

```bash
cd <workspace>
pip install -r zl_bench/requirements.txt
pip install -e FlagGems --no-deps
pip install -e FlagGems-vllm --no-deps
```

To test an uninstalled FlagTree build, prepend its `python/` directory: `PYTHONPATH=<FlagTree>/python`.

## Quick start

Check that the device is idle (`nvidia-smi` on NVIDIA, `ppu-smi` on PPU, `mthreads-gmi` on MTT, `mx-smi` on MetaX), then run one op in record mode:

```bash
cd zl_bench
OP=mm OP_FILE=mm DTYPES=bfloat16 SHAPE_FILE=shape/all_ops_single.yaml python python/run_pytest.py
```

```
Operator: mm  (dtype=torch.bfloat16, mode=kernel, level=core)
Status     Torch Latency (ms)   Gems Latency (ms)   Gems Speedup         TFLOPS  Size Detail
--------------------------------------------------------------------------------------------
SUCCESS              0.003182            0.003061          1.040         36.998  [torch.Size([384, 384]), ...]
>>> done. outputs in runs/mm_<timestamp>
```

This was a **record** run. For compiler comparisons use replay or the A/B workflow below.

## Usage

### Single op

A benchmark is `$FLAGGEMS_DIR/benchmark/test_<OP_FILE>.py::test_<OP>`. `ops/inventory_main.csv` and `ops/inventory_vllm.csv` list every op and its `op_file`.

```bash
OP=softmax OP_FILE=softmax python python/run_pytest.py                         # FlagGems
FLAGGEMS_DIR=../FlagGems-vllm OP=fused_marlin_moe_w4a16_mxfp4 \
  OP_FILE=fused_marlin_moe_w4a16_mxfp4 python python/run_pytest.py             # FlagGems-vllm
SHAPE_FILE=shape/all_ops_single.yaml python python/run_pytest.py               # another shape set
```

Measurement is one process on one device. Select devices with the platform's visibility variable (`CUDA_VISIBLE_DEVICES` for NVIDIA/PPU, `MACA_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` for MetaX, `MUSA_VISIBLE_DEVICES` for MTT, `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` for Hygon; full table in `python/backends.py`). The top of `run.log` records the Triton path, git revisions and `FLAGTREE_*`/`TRITON_*`/`MLIR_*` variables; plugin startup lines record the backend.

### Compare compilers (A/B)

```bash
# A: baseline records autotune choices; B replays them
PYTHONPATH=/path/FlagTree-base/python python python/run_pytest.py
PYTHONPATH=/path/FlagTree-dev/python REPLAY_FROM=$PWD/runs/<op>_<ts_A> python python/run_pytest.py
python python/ab_compare.py runs/<op>_<ts_A> runs/<op>_<ts_B>

# Repeated measures: interleaved A/B rounds on one device, then verdicts
python python/ab_run.py --record runs/<record> --ops softmax mm \
  --a-pythonpath /path/FlagTree-base/python --b-pythonpath /path/FlagTree-dev/python \
  --rounds 6 --until-decided --out runs/ab_dev
python python/ab_compare.py runs/ab_dev -v --csv runs/ab_dev/rows.csv
```

- `REPLAY_FROM` is required for B; `USE_FLAGTUNE` must match on both sides. B reuses A's archived `shapes.yaml` unless `SHAPE_FILE` is set.
- For IR differences, diff `ir/<shape>/<kernel>/` of the two runs.
- Markers in `run.log`: `AUTOTUNE_REPLAY_FALLBACK` (a config was missing or failed to compile), `BENCHMARK_DIRECT_NO_GRAPH` (timed with plain `do_bench`; `phase=unsupported`, `host_sync` or `capture`). Details: [timing](docs/design.md#timing), [why replay](docs/design.md#why-replay).
- Weak rows can be rechecked on fresh rounds with `ab_compare.py --recheck-list`, `ab_run.py --add-rounds 6`, and `ab_compare.py --confirm <range>` ([statistics](docs/design.md#more-rounds-and-fresh-rounds)).

### Gate first for compiler changes

```bash
# 1. Record a baseline batch on the multi-shape set (keeps ttir/ and rows.tsv per op)
PYTHONPATH=/path/FlagTree-base/python python python/run_batch.py --all \
  --shape-file shape/all_ops_multi.yaml --dtypes "bfloat16 float16" \
  --op-timeout 7200 --batch-dir runs/base_multi

# 2. Recompile recorded ttir with both builds down to the backend's final binary
python python/ir_gate.py runs/base_multi \
  --base /path/FlagTree-base/python --new /path/FlagTree-dev/python --out runs/gate_dev

# 3. A/B only the ops with a changed row
python python/ab_run.py --record runs/base_multi --ops-file runs/gate_dev/changed_ops.txt \
  --a-pythonpath /path/FlagTree-base/python --b-pythonpath /path/FlagTree-dev/python \
  --dtypes "bfloat16 float16" --gate runs/gate_dev --until-decided --out runs/ab_dev
python python/ab_compare.py runs/ab_dev --gate runs/gate_dev -v --csv runs/ab_dev/rows.csv
```

- The gate compares the backend's final binary and launch metadata: a variant is unchanged only when both match. It reads the target from the recorded metadata and discovers stages from the backend. `--stage ir` stops after the main IR for a quick look; without `--base`, the recorded main IR is the baseline (and only `--stage ir` is possible).
- Record on the multi-shape set: the gate only clears variants the recording used. `rows.tsv` maps result rows to kernels; with `--gate`, cleared rows become controls and rows whose sides launched different binaries are **diverged** ([statistics](docs/design.md#controls-and-false-positives)).
- Check the generated assembly before trusting a large swing: assembler scheduling alone can make the same main IR much slower on another build.

### Batch runs

```bash
python python/run_batch.py --all --gpus 0,1,2,3,4,5,6,7 --dtypes bfloat16
python python/run_batch.py --op-list auto --gpus 0,1                       # nvidia: hopper-common; thead: ppu-common + ppu-spec; mthreads: mthreads-common + mthreads-spec; metax: metax-common + metax-spec
python python/run_batch.py --op-list ppu-common --op-list ppu-spec
python python/run_batch.py --op-list mthreads-common --op-list mthreads-spec
python python/run_batch.py --op-list metax-common --op-list metax-spec
python python/run_batch.py --ops softmax vllm:fused_marlin_moe_w4a16_mxfp4 nextafter_@nextafter_
python python/run_batch.py --ops-file my_ops.txt --shape-file shape/all_ops_multi.yaml
python python/run_batch.py --all --batch-dir runs/batch_xxx --resume
python python/run_batch.py --ops-file my_ops.txt --replay-root runs/batch_xxx
```

- Each op runs in its own process with its own dir. `--op-timeout` defaults to 1800 s; failures and signal kills retry up to twice; `--resume` reuses PASS/SKIP ops.
- With `--dtypes`, unsupported dtypes rerun without the filter; other failures without a SUCCESS row get one final unfiltered run.
- `ops_status.csv` notes count `no_graph_rows`, `replay_fallback`, `graph_oom_retry` and flag `shape_keys_unused` / `ir_dump_failed`.
- On NVIDIA, PPU, MTT and MetaX, an op waits until its GPU is idle (`--busy-gpu wait`); Hygon warns once and proceeds. Batch numbers are a screen: confirm suspects with repeated-measures A/B ([parallel sweep](docs/design.md#parallel-sweep)).
- Reference screen (7×H20, `bfloat16`): 1876 ops in 5 h 55 min (38 GPU-hours), PASS 1822 / SKIP 54; the current inventory selects 2200 ops with `--all` on NVIDIA (`hopper-common` list: 2141; PPU `auto`: 2044; MTT `auto`: 2010; MetaX `auto`: 1901).

### Parallel autotune sweep

```bash
PARALLEL_WARMUP_GPUS=8 SHAPE_FILE=shape/all_ops_multi.yaml python python/run_pytest.py
```

The sweep runs on N visible devices and the measurement remains serial on one device. Conflicts between shard winners are reported in the log; rerun without the variable before trusting results.

## Configuration

`python/run_pytest.py` reads environment variables; `python/run_batch.py` sets them per op. Upstream level is fixed to `--level core`. Mode defaults to upstream's kernel default (`--mode` is not passed, so a benchmark that cannot use a graph can choose operator itself, as `triton_ihc_pre` does); `BENCH_MODE=cudagraph` or a list entry (`mode=cudagraph`) passes `--mode cudagraph` explicitly.

| Variable | Default | Description |
|---|---|---|
| `OP` / `OP_FILE` | `mm` | test name without `test_` / benchmark file without `test_` and `.py` |
| `FLAGGEMS_DIR` | `$FLAGGEMS_MAIN_DIR`, else `../FlagGems` | operator repo under test |
| `FLAGGEMS_MAIN_DIR` / `FLAGGEMS_VLLM_DIR` | `../FlagGems` / `../FlagGems-vllm` | checkouts used by batch/inventory tools |
| `SHAPE_FILE` | `shape/all_ops_multi.yaml`; replay: replayed run's `shapes.yaml` | shape set |
| `DTYPES` | empty (upstream sweep) | space-separated dtype whitelist |
| `REPLAY_FROM` | empty (record mode) | run dir whose autotune choices to replay |
| `USE_FLAGTUNE` | `0` | `1` for the FlagTune expanded space; same on both A/B sides |
| `BENCH_MODE` | `kernel` | upstream mode: `kernel` (upstream default) or `cudagraph` (passed explicitly); a list entry may override it |
| `PARALLEL_WARMUP_GPUS` | empty (serial) | sweep shards across N ≥ 2 visible devices |
| `GRAPH_MAX_CALLS` | `1000` | max calls per captured graph; `0` = no cap |
| `OUT_DIR` | `runs/<op>_<timestamp>` | output directory |
| `FLAGGEMS_PERF_COLOR` | auto by tty | `always` / `never`; `run.log` is always plain |

### Operator lists

`ops/hopper-common.txt`, `ops/ppu-common.txt`, `ops/ppu-spec.txt`, `ops/mthreads-common.txt`, `ops/mthreads-spec.txt`, `ops/metax-common.txt` and `ops/metax-spec.txt` list the operator tests per platform path. Entries use the `--ops-file` format (`[repo:]op[@op_file]`); an entry may add `mode=cudagraph` (used by `main:metax_linear_tuning_policy@linear`). `--op-list NAME` (repeatable) selects a list from `ops/`, and `--op-list auto` picks the detected platform's lists: NVIDIA Hopper walks `hopper-common`; PPU ZW810E walks `ppu-common` plus `ppu-spec`; MTT S5000 walks `mthreads-common` plus `mthreads-spec`; MetaX C550 walks `metax-common` plus `metax-spec`. Shape sets are shared by all target platforms.

### Shape sets

`shape/all_ops_single.yaml` (one representative, bounded-cost shape per key; default of `run_batch.py`) and `shape/all_ops_multi.yaml` (all shapes the Gems repos define that can be collected statically; default of `run_pytest.py`) map op_names, Benchmark class names and extra shape keys to shapes. Both sets are shared by the two repos and all target platforms.

```yaml
softmax:
  shapes:
  - [1024, 1024]
  - [64, 512, 512]
```

- Sources are collected statically from FlagGems and FlagGems-vllm: `core_shapes.yaml`, `model(s)_shapes/*.yaml`, class/`set_shapes`/`set_more_shapes`/`get_input_iter`/`__init__` shape tables, `TestParam`/dataclass grids, baseline workload grids and `bench.shapes = ...` assignments in tests (including local variables passed to constructors). Shapes not found in the repos are not added; a class whose custom shape source cannot be resolved is left to its own benchmark rather than filled with inherited defaults. Per-case benchmarks (for example `MambaMixer2Benchmark`) retain their per-instance shape selection.
- Single-shape selection estimates work as the product of tensor dimensions (nested shapes sum tensors) and keeps the largest shape within `2**24` elements, or the smallest if every shape is larger. `SINGLE_SHAPE_PINS` in `gen_inventory.py` names a repo-defined shape for keys whose generic winner is filtered out by the test or cannot be unpacked.
- Keys may be scoped: `vllm:<name>`, `metax:<name>`, or `vllm@mthreads:<name>` (precedence plain < repo < vendor < repo@vendor). A key defined identically by both repos stays plain; a key whose shape list differs is repo-scoped (`vllm:<name>`). `run_pytest.py` resolves scopes into the run's archived `shapes.yaml`.
- Two classes sharing an op_name with incompatible shape schemas keep their own class-name entries; the override plugin takes the class key when its shape schema is disjoint from the op_name entry, and otherwise filters the op_name entry to shapes matching the benchmark's own schema. Benchmarks whose `set_shapes()` is a no-op are only given shapes matching the schema their test assigned; otherwise they keep those shapes.
- Logs report the shape source and print `SHAPE_KEYS_UNUSED` on a mismatch; `gen_inventory.py --check-shapes` validates sets offline. Details: [shape override](docs/design.md#shape-override).

Plugins are loaded by `python/run_pytest.py` as a `PLUGINS` list; each plugin and when to disable it is documented in [docs/design.md](docs/design.md#plugins).

## Outputs

```
runs/<op>_<timestamp>/
├── run.log              # full log with result tables, ANSI stripped
├── shapes.yaml          # resolved shape set used
├── autotune_records/    # recorded configs (record mode)
├── rows.tsv             # per row: shape, kernels (cache hashes), binary fingerprints
├── ir/                  # main IR of used variants, per shape, plus index.tsv/naming.md
└── ttir/<cache hash>/   # ttir + compile options used by ir_gate.py
```

- Only variants used by the measurement are written to `ir/`; sweep losers appear in `ir/index.tsv` only. File names abbreviate varying constexprs and end in `w{warps}s{stages}`.
- `rows.tsv` follows result-table order and maps each row to its kernels (`scope=timed` when timed by the graph/do_bench hook, else `row`); the `binaries` column fingerprints each kernel's final binary so `ab_compare.py --gate` can detect diverged rows.
- IR is dumped at process exit, also after a device error; a killed process leaves none. Details: [IR dump](docs/design.md#ir-dump).

## Keeping up with upstream

1. Update the FlagGems / FlagGems-vllm / FlagTree checkouts.
2. Rebuild inventory and refresh shape sets, then validate them:

   ```bash
   python python/gen_inventory.py --verify-collect
   python python/gen_inventory.py --refresh-shapes shape/all_ops_single.yaml --one-shape
   python python/gen_inventory.py --refresh-shapes shape/all_ops_multi.yaml
   python python/gen_inventory.py --check-shapes shape/all_ops_single.yaml \
     --check-shapes shape/all_ops_multi.yaml
   ```

   Renamed keys are moved to `shape/*.unmatched.yaml`; map them back or delete them.
3. Run a full screen; failures that persist under upstream's own pytest go to `ops/dismiss.txt` with the reason. Entries use the same `[repo:]op[@op_file]` format as the operator lists; a trailing `vendor=<platform>` (for example `main:glu@glu vendor=metax`) limits an entry to one platform, while entries without it apply to every platform. Update [Tested versions](#tested-versions) and the reference screen afterwards.

## FAQ

- **Different gaps in different A/B runs?** Compare on the same record; configs are tuned per record.
- **Rows stay `undecided`?** Run `ab_run.py --until-decided` with a higher `--max-rounds`; small or unstable effects stay undecided.
- **First run of an op is very slow?** `USE_FLAGTUNE=1` or a cold libtuner cache; winners persist in `~/.flaggems` or `~/.flagdnn` (`FLAGGEMS_CACHE_DIR` moves both).
- **~40 s per op?** Fixed process/import cost; keeps each op's crash, tuning state and Triton cache isolated.
- **A shape dir under `ir/` is missing files?** Check the `launches` column of `index.tsv`; unused sweep variants are not written.

## Development

```
zl_bench/
├── python/                   all Python source (plugins, tools, shared modules)
│   ├── run_pytest.py         single-op entry
│   ├── run_batch.py          batch entry
│   ├── ab_run.py             repeated-measures A/B driver
│   ├── ab_compare.py         A/B comparison, gate checks and reports
│   ├── ab_stats.py           statistical tests and per-row verdicts
│   ├── ir_gate.py            offline binary-diff gate
│   ├── gen_inventory.py      inventory and shape-set maintenance
│   ├── shape_collect.py      static shape collection from the Gems repos
│   ├── shape_set.py          repo/vendor shape-set resolution
│   ├── batch_summary.py      batch result summaries
│   ├── parallel_warmup.py    parallel autotune sweep
│   ├── seed.py               deterministic random seeds
│   ├── vendor_compat.py      PPU/MTT runtime and operator compatibility fixes
│   ├── mthreads_compat_kernels.py  MUSA kernel replacements (trap, frexp, binary GCD)
│   ├── shape_override.py     authoritative shape yaml
│   ├── autotune_record.py    record/replay autotune configs
│   ├── graph_timing.py       captured-graph timing and fallback
│   ├── pretty_report.py      readable result table
│   ├── ir_dump.py            IR, ttir and rows dump
│   ├── backends.py           target-platform abstraction
│   ├── binary_id.py          final-binary fingerprint
│   ├── fg_benchmark.py       shared upstream benchmark access
│   ├── shape_scope.py        input shape position tracking
│   ├── term_style.py         terminal color helpers
│   └── timing_scope.py       measured-region tracking
├── unittest/                 unit tests of the device-free logic
├── docs/                     design notes (English / 简体中文)
├── ops/                      inventories, exclusion list and per-platform operator lists
└── shape/                    shape sets
```

```bash
pip install -r requirements.txt ruff
ruff check .
python -m pytest
```

CI (`.github/workflows/ci.yml`) runs ruff and the unit tests on Python 3.10 and 3.12. Measurements need a device and upstream checkouts and are not part of CI.

## License

MIT — see [LICENSE](LICENSE).
