<div align="center">

# ZL_BENCH — 在 FlagGems 上对 Triton 编译器改动做算子级 A/B 性能测试

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Triton 3.6 (FlagTree)](https://img.shields.io/badge/Triton-3.6%20%28FlagTree%29-6E40C9)](https://github.com/flagos-ai/FlagTree)
[![Built on FlagGems](https://img.shields.io/badge/built%20on-FlagGems-0969DA)](https://github.com/flagos-ai/FlagGems)
[![Built on FlagGems-vllm](https://img.shields.io/badge/built%20on-FlagGems--vllm-0969DA)](https://github.com/flagos-ai/FlagGems-vllm)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](unittest)
[![Backend: NVIDIA Hopper](https://img.shields.io/badge/Backend-NVIDIA%20Hopper-76B900?logo=nvidia&logoColor=white)](#环境要求与安装)
[![Backend: PPU ZW810E](https://img.shields.io/badge/Backend-PPU%20ZW810E-d95926)](#环境要求与安装)
[![Backend: MTT S5000](https://img.shields.io/badge/Backend-MTT%20S5000-199e70)](#环境要求与安装)
[![Backend: MetaX C550](https://img.shields.io/badge/Backend-MetaX%20C550-c98500)](#环境要求与安装)
[![Backend: HCU BW1000 (pending)](https://img.shields.io/badge/Backend-HCU%20BW1000%20%28pending%29-9085e9)](#环境要求与安装)

[English](README.md) | **简体中文**

zl_bench 是面向 [FlagGems](https://github.com/flagos-ai/FlagGems) 与 [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm) benchmark 的 pytest 插件和驱动工具集，用于测量 [FlagTree](https://github.com/flagos-ai/FlagTree) Triton 编译器改动对算子性能的影响，并控制调优、计时和编译噪声。

</div>

## 功能特点

- **两侧使用相同 config。** record/replay 锁定 Triton autotune 与 FlagGems libtuner 的选择。
- **低噪声计时。** 后端设备 API 支持且可用时使用预热后的 graph capture，否则保留后端自适应 `do_bench`（MTT 的 MUSA capture 在 autograd/host-sync 算子上会卡死 allocator 状态，整体使用 `do_bench`）；无法 capture 的调用回退并打标记。
- **IR 与编译差异门控。** 每次运行按 shape 保存主 IR 和用于离线重编译的 ttir；`ir_gate.py` 只重编译编译器改动触及的变体。
- **统计 A/B 与批量筛查。** 同一设备上交替多轮测量并逐行判定；批量驱动支持分片、超时、重试和续跑。
- **shape 由 yaml 控制。** 一份 yaml 决定所有 benchmark 的 shape，包括写死 shape 的 benchmark。
- **按平台的算子列表。** `ops/hopper-common.txt`、`ops/ppu-common.txt`、`ops/ppu-spec.txt`、`ops/mthreads-common.txt`、`ops/mthreads-spec.txt`、`ops/metax-common.txt` 与 `ops/metax-spec.txt` 区分通用 benchmark 路径与 PPU、MTT S5000、MetaX C550 特化测试；shape 在各目标平台共用。

实现原理与设计细节见 [docs/design.zh-CN.md](docs/design.zh-CN.md)。

## 测试版本

zl_bench 会 monkeypatch 上游内部实现，与验证过的版本绑定：

| 组件 | Commit | 日期 | 来源 |
|---|---|---|---|
| FlagGems | [`7832943bb3`](https://github.com/flagos-ai/FlagGems/commit/7832943bb3) | 2026-12-17 | `flagos-ai/FlagGems` master |
| FlagGems-vllm | [`8894e314`](https://github.com/flagos-ai/FlagGems-vllm/commit/8894e314) | 2026-12-17 | `flagos-ai/FlagGems-vllm` main |
| FlagTree | [`c6dac326c`](https://github.com/flagos-ai/FlagTree/commit/c6dac326c) | 2026-12-17 | `flagos-ai/FlagTree` main |

验证环境：NVIDIA Hopper（`H20-3e`；CUDA 13.0、PyTorch 2.11.0、Python 3.12、vLLM 0.20.2）、PPU ZW810E（PPU SDK 2.1.0、PyTorch 2.10.0+v0.1.0.ppu2.1.0、Python 3.12、vLLM 0.20.1+v0.1.0.ppu2.1.0）、MTT S5000（MUSA 4.3.5、PyTorch 2.7.1、torch_musa 2.7.1、Python 3.10、vLLM 0.20.3.dev0+gbc150f502）与 MetaX C550（MACA 3.7.0.38、PyTorch 2.8.0+metax3.7.0.7、Python 3.12、vLLM 0.20.0）。这些环境都已完成全量单 shape 筛查；在固定版本栈上仍失败的算子保留在 `ops/dismiss.txt`（`vendor=nvidia` 对应 vLLM 0.20.2 接口缺口，`vendor=thead` 对应 PPU/FlagTree/torch/vLLM 限制，`vendor=mthreads` 对应 MTT/FlagTree/torch_musa/vLLM 限制，`vendor=metax` 对应 MetaX/FlagTree/torch/vLLM 限制），待条件变化后复核。换用上游版本后先刷新算子清单和 shape 集（见[跟进上游更新](#跟进上游更新)）。

## 环境要求与安装

- 五款目标平台之一（`python/backends.py` 只支持这些后端）。已验证的平台在顶部带有 `Backend:` 徽章；其余平台已接入 `python/backends.py`，等待上机验证：

| 平台 | 上游厂商键 | 验证状态 |
|---|---|---|
| NVIDIA Hopper | `nvidia` | 已在 `H20-3e` 验证 |
| PPU ZW810E | `thead` | 已在 `PPU-ZW810E` 验证 |
| MTT S5000 | `mthreads` | 已在 MTT S5000 验证 |
| MetaX C550 | `metax` | 已在 MetaX C550 验证 |
| HCU BW1000 | `hygon` | 待适配 |

  空闲探测支持 NVIDIA（`nvidia-smi`）、PPU（`ppu-smi`）、MTT（`mthreads-gmi`）与 MetaX（`mx-smi`）；Hygon 打印一次警告后继续。
- Python 3.10+、PyTorch，以及 FlagTree 构建的 Triton 3.6。
- FlagGems 和/或 FlagGems-vllm 源码。

```
<workspace>/
├── zl_bench/
├── FlagGems/          # 包名 flag_gems
└── FlagGems-vllm/     # 包名 flaggems_vllm
```

```bash
cd <workspace>
pip install -r zl_bench/requirements.txt
pip install -e FlagGems --no-deps
pip install -e FlagGems-vllm --no-deps
```

不安装 FlagTree 时，把它的 `python/` 目录放到最前：`PYTHONPATH=<FlagTree>/python`。

## 快速开始

先确认设备空闲（NVIDIA 上为 `nvidia-smi`，PPU 上为 `ppu-smi`，MTT 上为 `mthreads-gmi`，MetaX 上为 `mx-smi`），再以 record 模式跑一个算子：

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

这是 **record** 运行；比较编译器请使用下面的 replay 或 A/B 流程。

## 用法

### 单算子

benchmark 为 `$FLAGGEMS_DIR/benchmark/test_<OP_FILE>.py::test_<OP>`；`ops/inventory_main.csv` 与 `ops/inventory_vllm.csv` 列出全部算子及 `op_file`。

```bash
OP=softmax OP_FILE=softmax python python/run_pytest.py                         # FlagGems
FLAGGEMS_DIR=../FlagGems-vllm OP=fused_marlin_moe_w4a16_mxfp4 \
  OP_FILE=fused_marlin_moe_w4a16_mxfp4 python python/run_pytest.py             # FlagGems-vllm
SHAPE_FILE=shape/all_ops_single.yaml python python/run_pytest.py               # 换一个 shape 集
```

测量始终是单进程单设备。用平台对应的可见性变量选卡（NVIDIA/PPU 为 `CUDA_VISIBLE_DEVICES`，MetaX 为 `MACA_VISIBLE_DEVICES` 或 `CUDA_VISIBLE_DEVICES`，MTT 为 `MUSA_VISIBLE_DEVICES`，Hygon 为 `HIP_VISIBLE_DEVICES` 或 `CUDA_VISIBLE_DEVICES`；完整表见 `python/backends.py`）。`run.log` 开头记录 Triton 路径、git 版本及 `FLAGTREE_*`/`TRITON_*`/`MLIR_*` 变量，插件启动行记录后端。

### 编译器 A/B 对比

```bash
# A：基线记录 autotune 选择；B：replay 同一份选择
PYTHONPATH=/path/FlagTree-base/python python python/run_pytest.py
PYTHONPATH=/path/FlagTree-dev/python REPLAY_FROM=$PWD/runs/<op>_<ts_A> python python/run_pytest.py
python python/ab_compare.py runs/<op>_<ts_A> runs/<op>_<ts_B>

# 重复测量：同一设备交替多轮，再逐行判定
python python/ab_run.py --record runs/<record> --ops softmax mm \
  --a-pythonpath /path/FlagTree-base/python --b-pythonpath /path/FlagTree-dev/python \
  --rounds 6 --until-decided --out runs/ab_dev
python python/ab_compare.py runs/ab_dev -v --csv runs/ab_dev/rows.csv
```

- B 必须设置 `REPLAY_FROM`；两侧 `USE_FLAGTUNE` 必须一致。除非设置 `SHAPE_FILE`，B 复用 A 存档的 `shapes.yaml`。
- 对比 IR 直接 diff 两次运行的 `ir/<shape>/<kernel>/`。
- `run.log` 标记：`AUTOTUNE_REPLAY_FALLBACK`（config 缺失或编译失败）、`BENCHMARK_DIRECT_NO_GRAPH`（普通 `do_bench` 计时，`phase=unsupported`、`host_sync` 或 `capture`）。详见[计时](docs/design.zh-CN.md#计时)与[为什么要 replay](docs/design.zh-CN.md#为什么要-replay)。
- 证据弱的结果行可在新轮次复测：`ab_compare.py --recheck-list` → `ab_run.py --add-rounds 6` → `ab_compare.py --confirm <range>`（见[统计判定](docs/design.zh-CN.md#补轮与全新轮次)）。

### 编译器改动：先过门控

```bash
# 1. 在多 shape 集上记录基线批次（每个算子保留 ttir/ 与 rows.tsv）
PYTHONPATH=/path/FlagTree-base/python python python/run_batch.py --all \
  --shape-file shape/all_ops_multi.yaml --dtypes "bfloat16 float16" \
  --op-timeout 7200 --batch-dir runs/base_multi

# 2. 用两个构建把记录下的 ttir 重编译到后端最终二进制
python python/ir_gate.py runs/base_multi \
  --base /path/FlagTree-base/python --new /path/FlagTree-dev/python --out runs/gate_dev

# 3. 只对存在变化行的算子做 A/B
python python/ab_run.py --record runs/base_multi --ops-file runs/gate_dev/changed_ops.txt \
  --a-pythonpath /path/FlagTree-base/python --b-pythonpath /path/FlagTree-dev/python \
  --dtypes "bfloat16 float16" --gate runs/gate_dev --until-decided --out runs/ab_dev
python python/ab_compare.py runs/ab_dev --gate runs/gate_dev -v --csv runs/ab_dev/rows.csv
```

- 门控比较后端最终二进制和 launch 元数据，两者都相同才算未变；target 来自记录的 metadata，stage 流水线由后端给出。`--stage ir` 只比到主 IR，适合快速初看；不给 `--base` 时以记录的主 IR 为基线，且只能用 `--stage ir`。
- 必须在多 shape 集上记录：门控只放行记录到的变体。`rows.tsv` 把结果行映射到 kernel；加 `--gate` 后，放行且两侧二进制相同的行是对照组，两侧二进制不同的行为 **diverged**（见[对照组与误报](docs/design.zh-CN.md#对照组与误报)）。
- 大幅波动先检查生成的汇编：仅汇编器调度不同就可能让同一份主 IR 在另一个构建上变慢很多。

### 批量测试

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

- 每个算子独立进程、独立目录。`--op-timeout` 默认 1800 秒；失败和信号终止最多重试两次；`--resume` 复用 PASS/SKIP 算子。
- 使用 `--dtypes` 时，不支持的 dtype 会去掉过滤重跑；没有 SUCCESS 行的其他失败会做一次不限 dtype 的救援重跑。
- `ops_status.csv` 备注统计 `no_graph_rows`、`replay_fallback`、`graph_oom_retry`，并标记 `shape_keys_unused` / `ir_dump_failed`。
- NVIDIA、PPU、MTT 与 MetaX 上算子会等待其 GPU 空闲（`--busy-gpu wait`）；Hygon 警告一次后继续。批量数字只作筛查，可疑结果用重复测量 A/B 确认（见[多卡并行 sweep](docs/design.zh-CN.md#多卡并行-sweep)）。
- 参考筛查（7×H20，`bfloat16`）：1876 个算子，5 小时 55 分（38 GPU 小时），PASS 1822 / SKIP 54；当前清单在 NVIDIA 上 `--all` 选出 2200 个算子（`hopper-common` 列表 2141；PPU `auto` 2044；MTT `auto` 2010；MetaX `auto` 1901）。

### 多设备并行 autotune sweep

```bash
PARALLEL_WARMUP_GPUS=8 SHAPE_FILE=shape/all_ops_multi.yaml python python/run_pytest.py
```

sweep 在 N 张可见设备上并行，测量仍在一张设备上串行。分片 winner 冲突会在日志中报告；冲突多时去掉该变量重跑后再下结论。

## 配置

`python/run_pytest.py` 通过环境变量配置；`python/run_batch.py` 按算子在每个子进程中设置。上游 level 固定为 `--level core`。mode 默认使用上游的 kernel 默认值（不显式传 `--mode`，这样不能使用 graph 的 benchmark 可以自行选择 operator，例如 `triton_ihc_pre`）；`BENCH_MODE=cudagraph` 或算子列表条目（`mode=cudagraph`）会显式传入 `--mode cudagraph`。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `OP` / `OP_FILE` | `mm` | 测试函数名去掉 `test_` / benchmark 文件名去掉 `test_` 和 `.py` |
| `FLAGGEMS_DIR` | `$FLAGGEMS_MAIN_DIR`，否则 `../FlagGems` | 被测算子仓库 |
| `FLAGGEMS_MAIN_DIR` / `FLAGGEMS_VLLM_DIR` | `../FlagGems` / `../FlagGems-vllm` | 批量与清单工具使用的源码目录 |
| `SHAPE_FILE` | `shape/all_ops_multi.yaml`；replay 时为被 replay 运行的 `shapes.yaml` | shape 集 |
| `DTYPES` | 空（上游全量） | 空格分隔的 dtype 白名单 |
| `REPLAY_FROM` | 空（record 模式） | 要 replay 其 autotune 选择的运行目录 |
| `USE_FLAGTUNE` | `0` | `1` 使用 FlagTune 扩展空间；A/B 两侧须一致 |
| `BENCH_MODE` | `kernel` | 上游 mode：`kernel`（上游默认）或 `cudagraph`（显式传入）；算子列表条目可覆盖 |
| `PARALLEL_WARMUP_GPUS` | 空（串行） | sweep 分片到 N（≥2）张可见设备 |
| `GRAPH_MAX_CALLS` | `1000` | 单张捕获 graph 最多调用次数；`0` 不设上限 |
| `OUT_DIR` | `runs/<op>_<timestamp>` | 输出目录 |
| `FLAGGEMS_PERF_COLOR` | 按 tty 自动 | `always` / `never`；`run.log` 始终为纯文本 |

### 算子列表

`ops/hopper-common.txt`、`ops/ppu-common.txt`、`ops/ppu-spec.txt`、`ops/mthreads-common.txt`、`ops/mthreads-spec.txt`、`ops/metax-common.txt` 与 `ops/metax-spec.txt` 按平台的测试路径列出算子测试。条目格式与 `--ops-file` 相同（`[repo:]op[@op_file]`），可在行尾加 `mode=cudagraph`（`main:metax_linear_tuning_policy@linear` 使用）。`--op-list NAME`（可重复）从 `ops/` 中选择列表，`--op-list auto` 按探测到的平台选择：NVIDIA Hopper 走 `hopper-common`，PPU ZW810E 走 `ppu-common` 加 `ppu-spec`，MTT S5000 走 `mthreads-common` 加 `mthreads-spec`，MetaX C550 走 `metax-common` 加 `metax-spec`。shape 集在各目标平台共用。

### shape 集

`shape/all_ops_single.yaml`（每个键一个代表性、耗时受控的 shape，`run_batch.py` 默认）与 `shape/all_ops_multi.yaml`（Gems 仓库里能静态收集到的全部 shape，`run_pytest.py` 默认）顶层键为 op_name、Benchmark 类名或额外 shape 键；两个仓库和所有目标平台共用同一份集合。

```yaml
softmax:
  shapes:
  - [1024, 1024]
  - [64, 512, 512]
```

- shape 全部从 FlagGems 与 FlagGems-vllm 静态收集：`core_shapes.yaml`、`model(s)_shapes/*.yaml`、类属性/`set_shapes`/`set_more_shapes`/`get_input_iter`/`__init__` 中的 shape 表、`TestParam`/dataclass 网格、baseline workload 网格，以及测试函数里直接写的 `bench.shapes = ...`（包括传给构造函数的局部变量）。仓库里没有的 shape 不会加入；自定义 shape 来源无法解析的类保持其自身 benchmark 的 shape，不用继承的默认值填充。按 case 参数化的 benchmark（如 `MambaMixer2Benchmark`）保留逐实例选择 shape。
- single 集合按张量维数乘积估算工作量（嵌套 shape 按各张量求和），取不超过 `2**24` 的最大 shape；全部超出时取最小的。若通用选出的 shape 被测试过滤或无法解包，`gen_inventory.py` 的 `SINGLE_SHAPE_PINS` 会从仓库内已有 shape 中指定代表项。
- 键可加限定：`vllm:<name>`、`metax:<name>` 或 `vllm@mthreads:<name>`（优先级 普通 < 仓库 < 厂商 < 仓库@厂商）。两个仓库定义完全相同的键保持普通键；shape 列表不同的键按仓库限定（`vllm:<name>`）。`run_pytest.py` 解析后写入本次运行的 `shapes.yaml`。
- 共享同一 op_name 但 shape schema 互斥的两个类各自保留类名键；覆盖插件在类名键与 op_name 键 schema 互斥时优先类名键，否则按 benchmark 自身的 schema 筛选 op_name 条目；`set_shapes()` 是空操作的 benchmark 只会应用与其测试所设 schema 匹配的 shape，否则保留测试设置的 shape。
- 日志会打印 shape 来源，来源不符时打印 `SHAPE_KEYS_UNUSED`；可用 `gen_inventory.py --check-shapes` 离线校验。详见[shape 覆盖](docs/design.zh-CN.md#shape-覆盖)。

插件由 `python/run_pytest.py` 的 `PLUGINS` 列表加载；各插件作用及关闭时机见 [docs/design.zh-CN.md](docs/design.zh-CN.md#插件)。

## 输出

```
runs/<op>_<timestamp>/
├── run.log              # 完整日志（含结果表，已去 ANSI 颜色）
├── shapes.yaml          # 解析后的 shape 集
├── autotune_records/    # record 模式保存的 config
├── rows.tsv             # 每个结果行：shape、kernel（cache hash）与二进制指纹
├── ir/                  # 实际用到变体的主 IR，按 shape 分组；含 index.tsv/naming.md
└── ttir/<cache hash>/   # 供 ir_gate.py 重编译的 ttir 与编译参数
```

- 只写出测量实际用到的变体到 `ir/`；sweep 落选者只出现在 `ir/index.tsv`。文件名缩写变化的 constexpr，后接 `w{warps}s{stages}`。
- `rows.tsv` 与结果表顺序一致，记录每行的 kernel（计时钩子内启动的标 `timed`，否则 `row`）；`binaries` 列记录最终二进制指纹，供 `ab_compare.py --gate` 检测 diverged。
- IR 在进程退出时落盘，设备报错结束也会写出；进程被杀则不会。详见 [IR 落盘](docs/design.zh-CN.md#ir-落盘)。

## 跟进上游更新

1. 更新 FlagGems / FlagGems-vllm / FlagTree 源码。
2. 重建清单并刷新、校验 shape 集：

   ```bash
   python python/gen_inventory.py --verify-collect
   python python/gen_inventory.py --refresh-shapes shape/all_ops_single.yaml --one-shape
   python python/gen_inventory.py --refresh-shapes shape/all_ops_multi.yaml
   python python/gen_inventory.py --check-shapes shape/all_ops_single.yaml \
     --check-shapes shape/all_ops_multi.yaml
   ```

   改名的 key 会移到 `shape/*.unmatched.yaml`，人工映射回去或删除。
3. 重跑全量筛查；在上游自带 pytest 下仍失败的算子按原因记入 `ops/dismiss.txt`。条目格式与算子列表相同（`[repo:]op[@op_file]`），行尾加 `vendor=<平台>`（例如 `main:glu@glu vendor=metax`）表示仅对该平台生效，不加则对所有平台生效。之后更新[测试版本](#测试版本)和参考筛查数据。

## 常见问题

- **不同 A/B 里同一个算子差距不同？** 要在同一份 record 上比较；每次 record 会重新调优 config。
- **结果行一直是 `undecided`？** 用 `ab_run.py --until-decided` 并提高 `--max-rounds`；小而不稳定的差异会保持 undecided。
- **算子第一次运行很慢？** 可能是 `USE_FLAGTUNE=1` 或 libtuner 缓存冷；winner 保存在 `~/.flaggems` 或 `~/.flagdnn`（`FLAGGEMS_CACHE_DIR` 可同时改位置）。
- **每个算子约 40 秒？** 独立进程的固定导入开销，换来算子间崩溃、调优状态和 Triton 缓存隔离。
- **`ir/` 下某个 shape 目录少了文件？** 查 `index.tsv` 的 `launches` 列；未在 sweep 外运行过的变体不写出。

## 开发

```
zl_bench/
├── python/                   全部 Python 源码（插件、工具、共用模块）
│   ├── run_pytest.py         单算子入口
│   ├── run_batch.py          批量入口
│   ├── ab_run.py             重复测量 A/B 驱动
│   ├── ab_compare.py         A/B 对比、门控检查与报告
│   ├── ab_stats.py           统计检验与逐行判定
│   ├── ir_gate.py            离线二进制差异门控
│   ├── gen_inventory.py      算子清单与 shape 集维护
│   ├── shape_collect.py      从 Gems 仓库静态收集 shape
│   ├── shape_set.py          仓库/厂商 shape 集解析
│   ├── batch_summary.py      批量结果汇总
│   ├── parallel_warmup.py    并行 autotune sweep
│   ├── seed.py               固定随机种子
│   ├── vendor_compat.py      PPU/MTT 运行时与算子兼容修复
│   ├── mthreads_compat_kernels.py  MUSA kernel 替换（trap、frexp、binary GCD）
│   ├── shape_override.py     权威 shape yaml
│   ├── autotune_record.py    autotune 配置录制/回放
│   ├── graph_timing.py       graph 捕获计时与回退
│   ├── pretty_report.py      可读结果表
│   ├── ir_dump.py            IR、ttir 与 rows 落盘
│   ├── backends.py           目标平台抽象
│   ├── binary_id.py          最终二进制指纹
│   ├── fg_benchmark.py       共享上游 benchmark 访问
│   ├── shape_scope.py        输入 shape 位置跟踪
│   ├── term_style.py         终端配色辅助
│   └── timing_scope.py       被测区间标记
├── unittest/                 不依赖设备的单元测试
├── docs/                     设计说明（中英文）
├── ops/                      算子清单、排除清单与按平台的算子列表
└── shape/                    shape 集
```

```bash
pip install -r requirements.txt ruff
ruff check .
python -m pytest
```

CI（`.github/workflows/ci.yml`）在 Python 3.10 和 3.12 上运行 ruff 与单元测试；实际测量需要设备和上游仓库，不在 CI 中。

## 许可证

MIT — 见 [LICENSE](LICENSE)。
