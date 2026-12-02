# Inkling-2-Mini on NVIDIA DGX Spark (GB10) with tinygrad

English | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md)

![Inkling-2-Mini: redline first, turbo last](assets/banner.png)

![Inkling-2-Mini on one DGX Spark: lossless LM head + attention, same quality as TensorFold v3, 114.9 vs 109.8 tok/s at 4 streams](assets/hero.png)

### Inkling-2-Mini draws Japan

Six prompts, each asking for one self-contained animated HTML page, served 4 at a time on one DGX Spark by this runtime (`8a5ba2e`, lossless `bf16x` head + attention, FP8 KV, DFlash 2 on, `reasoning_effort=medium`). All six finished in 433 s wall (~124 tok/s across the box); per-request decode 37-58 tok/s, the 58 being the last request running alone.

![Six animated HTML pages drawn by Inkling-2-Mini on one DGX Spark: Fushimi Inari, Shinkansen, koi pond, Fuji + torii, Kinkaku-ji, Osaka Castle](assets/showcase.gif)

![The six pages with time and tok/s per page](assets/showcase.png)

Run [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (NVFP4 + MXFP8) with [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) speculative decoding on NVIDIA DGX Spark (GB10, `sm_121a`) using the [`frankekn/tinygrad`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10) (`inkling2-gb10`) branch.

- Full `262,144`-token context window with FP8 full-attention KV cache and cross-slot prefix checkpointing.
- Pure-Python runtime built on `tinygrad` + `numpy` + `jinja2` (no PyTorch, Triton, or CMake build required at inference time).
- OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`).

## Architecture Highlights

All engine changes live in 11 files on [`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10):

- **Lossless 12-bit `bf16x` Head & Attention (`CUDA_BF16X_HEAD=1`, `CUDA_BF16X_DENSE=1`, default since `8a5ba2e`)**: Packs the 200,058-row target LM head (`711.7 MB`, `0.772×` BF16) and all 24 layers / 48 visits of attention projections (`q/k/v/o/gate/rel`) losslessly (`0` bits lost vs BF16), served by `m16n8k16` decode GEMMs (3-warp wave-aligned `o_proj`) and a `128×128` SMEM-tiled `ldmatrix` prefill kernel (`0` PTX spills on `sm_121a`). Together with FP16 sliding-window KV (`40/48` visits FP16, `8/48` full-attention visits FP8), weight and KV precision is strictly higher than TensorFold v3 (per-tensor FP8 attention + `48/48` FP8 KV).
- **Blackwell (`sm_121a`) Custom CUDA Kernels (`tinygrad/llm/cuda_kernels.py`)**: Hardware `mma_fp4` for NVFP4 MoE (V3 `ro1_v3` tiles), hardware `mma_mxfp8` for fused MoE FP8 projections (including `B=2` `TILE_M=16` grouped TC kernels via `MOE_FP8_TM16=1`, `0.00e+00` bit-exact; plus optional dense FP8 via `CUDA_BF16X_DENSE=0` and extended small-output dense FP8 fusion `M <= 64, O <= 2304`), BF16 prefill residual stream (`PREFILL_BF16_RES=1`), 1-stage `cp.async.cg` FP8 global verify attention (`VER_ATTN_FP8_CPASYNC=1`, 4–5 CTAs/SM, with `B=8` wave-aligned split-K `VER_ATTN_S_B8=3` = `192` CTAs / 4 exact SM121 waves), `cuda_loop_ctrl_down` threshold fix (`BT >= 128`) to avoid CTA starvation at `B=8`, fallback BF16 MoE `gridDim.x/y` overflow fix (`95bba61`), FP16 sliding-window attention (SWA) Q128 prefill, vectorized conv/reduction kernels, and `0` PTX register spills across compiled kernels.
- **Multi-Batch CUDA Graph Replay (`tinygrad/llm/model.py`)**: Native `B=1..8` CUDA Graph replay via `TinyJit` / `cuGraphLaunch` with direct slot mapping (no padding up to `max_batch`); 8-way serving at `131,072`-token context uses `57.6 GiB` VRAM on GB10 (`48.1 GiB` free).
- **Lossless DFlash 2 Speculative Decoding (`tinygrad/llm/dflash2.py`, `tinygrad/llm/dflash2_hotvocab.py`)**: Shared-memory BF16 Tensor-Core FlashAttention (`DFLASH2_ATTN_TC=1`) with wave-aligned split-K (`CH=12/6/4/2` for `S=1/2/4/8`, `0` spills) cutting end-to-end draft step latency by `12.9%` to `34.7%` across `B=1..8`, exact GPU rejection sampling (`DFLASH2_REJECT=1`), startup-calibrated adaptive `{2, 4, 8}` verification depth (`DFLASH2_ADAPTIVE=1`), and a bundled MIT 64K hot-vocabulary draft head (`DFLASH_HOTVOCAB=1`; target model always verifies the full 200,058-token vocabulary).
- **Cross-Slot Prefix Cache & Chunked-Prefill Interleaving (`tinygrad/llm/serve.py`)**: Saves and restores full-attention FP8 KV, live-window SWA ring buffers, and drafter state across slots (`--prefix_cache_gb`), and interleaves incoming long-prompt prefill in `2,048`-token chunks between decode steps (`SERVE_INTERLEAVE_PREFILL=1`) to avoid multi-second decode stalls.

## Benchmarks on NVIDIA DGX Spark (GB10)

### Measurement Conditions

- **Hardware**: Single NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X, 273 GB/s), SM clock locked at `1,989 MHz` for thermal stability.
- **Software**: Ubuntu 24.04 (aarch64), CUDA Toolkit 13.0, Driver `580.178.04`, Python 3.12, `clang` 18.
- **Serving Config**: `max_context=262144`, `kv_cache=fp8`, `temperature=1.0`, official `incoai/Inkling-2-Mini-DFlash2` drafter, identical official weights.
- **Comparison Protocol**: Exclusive alternating clean-host runs (`drop_caches`, one server in RAM at a time), 3-round medians against TensorFold v3 (`df1a5ab`).

### Single-Stream (1-Way)

Measured on `c1dbb81` (FP8 head/attention baseline, equivalent to `CUDA_BF16X_HEAD=0 CUDA_BF16X_DENSE=0`, 3-round medians) and `8a5ba2e` (lossless 12-bit `bf16x` default, 1-round exclusive GB10 run) at `MAX_BATCH=2`, `PREFIX_CACHE_GB=12.0`, `CUDA_PREFILL_CHUNK=8192` vs TensorFold v3 (`--parallel 2`, 3-round medians):

| Workload | Metric | tinygrad `8a5ba2e` (`bf16x` default, 1r) | tinygrad `c1dbb81` (FP8 dense/head, 3r med) | TensorFold v3 (3r med) |
|---|---|---:|---:|---:|
| EN code (`c=384`) | Decode | **77.75 tok/s** | **77.78 tok/s** | 77.04 tok/s |
| EN code (`c=384`) | TTFT | **0.19 s** | **0.18 s** | 0.27 s |
| zh-TW (`c=384`) | Decode | 53.63 tok/s | **58.37 tok/s** | 54.75 tok/s |
| zh-TW (`c=384`) | TTFT | **0.21 s** | **0.20 s** | 0.29 s |
| 52K prompt (`p=51,877`) | Decode | **60.07 tok/s** | **55.67 tok/s** | 52.49 tok/s |
| 52K prompt (`p=51,877`) | Cold prefill | 12.02 s (4,314.8 tok/s) | 10.57 s (4,905.6 tok/s) | **10.31 s (5,029.7 tok/s)** |

### Concurrent Multi-Stream (2-Way and 4-Way)

Measured on an internal 12-fixture coding/PR review suite (not bundled in this repo), 0 errors (`c1dbb81`, `3cacbd0`, and TensorFold v3 are 3-round medians; `8a5ba2e` `bf16x` default is a 1-round exclusive GB10 run):

| Concurrency | Config | Metric | tinygrad | TensorFold v3 | Delta |
|---|---|---|---:|---:|---:|
| **2-way** (`bf16x` default) | `8a5ba2e` (`B=2`, 12 GiB cache, `chunk=8192`, lossless `bf16x` head+attn, 1r) vs TF `PARALLEL=2` | Aggregate gen (wall) | **85.9 tok/s** | 81.5 tok/s | **+5.4%** |
| | | Per-stream decode | **49.5 tok/s** | 47.2 tok/s | +4.9% |
| | | Prefill | **3,362.1 tok/s** | 2,653.9 tok/s | +26.7% |
| | | Cache hit rate | **79%** | 77% | +2 pp |
| | | Mean latency | **48.3 s** | 53.3 s | **-9.4%** |
| **2-way** (FP8 baseline) | `c1dbb81` (`B=2`, 12 GiB cache, `chunk=8192`, interleaved `2048`, 3r med) vs TF `PARALLEL=2` | Aggregate gen (wall) | **89.9 tok/s** | 81.5 tok/s | **+10.3%** |
| | | Per-stream decode | **51.0 tok/s** | 47.2 tok/s | +8.1% |
| | | Prefill | **3,513.7 tok/s** | 2,653.9 tok/s | +32.4% |
| | | Cache hit rate | **79%** | 77% | +2 pp |
| | | Mean latency | **46.2 s** | 53.3 s | -13.3% |
| **4-way** (`bf16x` default) | `8a5ba2e` (`B=4`, 12 GiB cache, `chunk=8192`, lossless `bf16x` head+attn, 1r) vs TF `PARALLEL=4` | Aggregate gen (wall) | **104.9 tok/s** | 101.5 tok/s | **+3.3%** |
| | | Per-stream decode | 31.5 tok/s | **32.4 tok/s** | -2.8% |
| | | Prefill | **3,256.1 tok/s** | 2,208.0 tok/s | **+47.5%** |
| | | Cache hit rate | 78% | — | — |
| | | Mean latency | 75.7 s | **72.4 s** | +4.6% |
| **4-way** (FP8 baseline) | `3cacbd0` (`B=4`, 4 GiB cache, `chunk=2048`, 3r med) vs TF `PARALLEL=4` | Aggregate gen (wall) | **114.3 tok/s** | 101.5 tok/s | **+12.6%** |
| | | Per-stream decode | **34.5 tok/s** | 32.4 tok/s | +6.5% |
| | | Prefill | **3,325.2 tok/s** | 2,208.0 tok/s | +50.6% |
| | | Mean latency | **65.7 s** | 72.4 s | -9.3% |

Note: 4-way FP8 baseline medians were measured on commit `3cacbd0` (prior to the `chunk=8192`, `PREFILL_BF16_RES`, `VER_ATTN_FP8_CPASYNC`, interleaved prefill, and `bf16x` updates).

### 8-Way Concurrency & Kernel Update (`166777c`)

Deterministic paired A/B (`166777c` new kernels ON vs OFF, `temperature=0.0`, lossless `bf16x` default, `max_context=131072`):

| Context & Batch | Draft step (`ms`, OFF -> ON) | Total step (`ms`, OFF -> ON) | Agg throughput (`tok/s`, OFF -> ON) |
|---|---:|---:|---:|
| `4K, B=1` | `3.94 -> 3.43` (`-12.9%`) | `54.43 -> 53.92` (`-0.9%`) | `75.7 -> 73.4` |
| `4K, B=2` | `4.62 -> 3.73` (`-19.3%`) | `73.09 -> 72.33` (`-1.0%`) | `133.0 -> 134.9` |
| `4K, B=4` | `5.85 -> 4.32` (`-26.2%`) | `99.48 -> 97.37` (`-2.1%`) | `177.3 -> 196.0` |
| `4K, B=8` | `9.42 -> 6.15` (`-34.7%`) | `136.25 -> 127.83` (`-6.2%`) | `254.0 -> 292.3` |
| `32K, B=1` | `3.99 -> 3.44` (`-13.8%`) | `59.80 -> 58.48` (`-2.2%`) | `104.3 -> 106.7` |
| `32K, B=2` | `4.59 -> 3.76` (`-18.1%`) | `79.42 -> 78.65` (`-1.0%`) | `131.5 -> 132.7` |
| `32K, B=4` | `5.88 -> 4.30` (`-26.9%`) | `107.98 -> 106.34` (`-1.5%`) | `154.8 -> 157.2` |
| `32K, B=8` | `9.41 -> 6.38` (`-32.2%`) | `156.82 -> 157.24` (`+0.3%`) | `207.4 -> 201.2` |

Note: `32K` `B=1/2/4` matched token SHAs identically across 25 steps; aggregate `tok/s` reflects both step latency and per-step draft acceptance count.

- **Prefill (`166777c` vs `8a5ba2e`, `bf16x` default)**: `4K` `5,371.3 tok/s` (`+1.06%`), `8K` `5,216.3 tok/s` (`+0.43%`), `32K` `4,715.4 tok/s` (`+0.33%`), `60K` `4,272.7 tok/s` (`+0.18%`).
- **Live HTTP 8-way vs 4-way (`MAX_BATCH=8`, `MAX_CONTEXT=131072`, `PREFIX_CACHE_GB=12.0`, 8 coding prompts x 256 completion tokens = 2,048 tokens)**: `concurrency=4` finished in `16.98 s` (`120.6 tok/s`, `3.213` accept/step) vs `concurrency=8` in **`11.41 s`** (**`-32.8%`** wall time, **`179.5 tok/s`**, **`+48.8%`** throughput, `3.238` accept/step, `0` errors).

### Correctness and Quality

- **Bit-exact checks**: `0/460,933,632` bit diffs on `bf16x` LM head round-trip (`711.69 MB`, `25,526` raw tiles); `32/32` DFlash 2 greedy bit-exact (`T=0`) for both Base and `--lora` across `B=1..8` (`15/15` streams `32/32` greedy bit-exact on `166777c` at `131K` context, both ON vs OFF and vs plain `B=1`); fallback BF16 MoE prefill (`CUDA_FP8_WEIGHTS=0`, `chunk=8192`) exact-match verified (`95bba61`); 100% bit-exact across sliding-window wraparound (`>1024`), chunked-prefill interleaving, and cross-slot prefix checkpoint restore; `0` PTX register spills across compiled kernels.
- **Softcapped KL audit (`cap=30.0`, `T=1.0`, vs FP32 GEMV / FP16 KV reference)**: Switching target LM head and all 48 attention visits from per-row FP8 (`c1dbb81`) to lossless `bf16x` (`8a5ba2e`) reduced Track A mean KL by **-36%** on `en_code` (`0.00475 -> 0.00302`), **-62%** on `zh_tw` (`0.00397 -> 0.00151`), and **-40%** on `pr_review` (`0.00407 -> 0.00243`).
- **Coding evaluation (matched 4-way vs 4-way paired 3-draw `x3`, 261 draws per arm)**: On an internal 87-fixture coding suite (`medium` reasoning, `temperature=1.0`, exclusive GB10 runs, direct loopback), Base `8a5ba2e` (`bf16x` default, `MAX_BATCH=4`, `PREFIX_CACHE_GB=12.0`, `concurrency=4`) matched TensorFold v3 (`parallel=4`, `concurrency=4`) statistically on quality (`162/183` vs `164/183`, `-1.09 pp` paired diff across 61 positive fixtures, 95% bootstrap CI `[-4.92, +2.73] pp`, two-sided permutation `p = 0.8061`; exact tie on `verdictMatchRate`, FP, and invalid) while beating TensorFold v3 on every matched 4-way speed metric (`-4.7%` wall time, `-4.6%` mean latency, `+4.6%` aggregate throughput, `+23.3%` prefill):

| Metric (matched 4-way `x3`, 261 draws) | tinygrad `8a5ba2e` (`bf16x`, `B=4, conc=4`) | TensorFold v3 (`parallel=4, conc=4`) | Delta |
|---|---:|---:|---:|
| Positive recall (`hits/183`) | 162/183 (88.52%) | 164/183 (89.62%) | -1.09 pp (`p = 0.8061`) |
| Per-draw positive recall | `54/61`, `53/61`, `55/61` | `56/61`, `53/61`, `55/61` | indistinguishable |
| Positive recall (excl. `pi` 600s timeout) | 162/182 (89.01%) | 164/182 (90.11%) | -1.10 pp |
| `mustFindHitRate` | 90.41% | 91.49% | -1.08 pp |
| False positive (`fps/72`) | **2/72 (2.78%)** | **2/72 (2.78%)** | **0.00 pp** (exact tie) |
| Invalid (`inv/261`) | **1/261 (0.38%)** *(1 `pi` timeout)* | **1/261 (0.38%)** *(1 `pi` timeout)* | **0** (exact tie) |
| `verdictMatchRate` | **93.87%** | **93.87%** | **0.00 pp** (exact tie) |
| Total wall time (261 draws) | **6,247 s** | 6,553 s | **-4.7%** (-306 s) |
| Mean latency per fixture | **95.5 s** | 100.1 s | **-4.6%** |
| Aggregate gen throughput (`gen/wall`) | **114.9 tok/s** *(717,482 tok)* | 109.8 tok/s *(719,463 tok)* | **+4.6%** |
| Per-stream decode | **30.9 tok/s** | 29.7 tok/s | **+4.0%** |
| Prefill throughput | **3,163.5 tok/s** | 2,565.6 tok/s | **+23.3%** |
| Prefix cache hit rate | **81.9%** | 77.4% | **+4.5 pp** |

Across all 61 positive fixtures in the matched 4-way `x3` run, one fixture favored tinygrad by `>= 2/3` (`holdout-pagination-round-down`: `3/3` vs `1/3`) and one favored TensorFold by `>= 2/3` (`go-backend-slop-swallow`: `0/3` vs `2/3`). In an additional `8a5ba2e` `B=2` (`conc=2`) `x3` run, tinygrad scored `164/183 (89.62%)` (`53, 56, 55 / 61`), `1/72 (1.39%)` FP, `65.7 s` mean latency (`380/427 = 88.99%` across all 7 `8a5ba2e` draws including the initial `x1` `54/61` run).

- **8-way `high`-effort stress testing (`166777c`, 522 consecutive draws across two `x3` runs at `MAX_BATCH=8`, `MAX_CONTEXT=131072`, `concurrency=8`, `0` server crashes/OOMs, `2.08M` generated tokens)**:
  - **Base `bf16x` (`high`, `B=8, conc=8`)**: `164/183 (89.62%)` recall, `91.58%` `mustFindHitRate` (highest measured), `100%` T1 / `93.52%` T2 / `77.78%` T3, `2/72 (2.78%)` FP, `0.0219` mean noise per positive, `156.7 tok/s` sustained aggregate throughput (`1,340,373` tokens in `8,552 s`, `3.23` accept/step). `4/261` draws hit the harness's 600 s single-attempt timeout because `high` reasoning emits ~1.9× more tokens than `medium` while 8-way concurrency lowers per-stream speed to `~21.6 tok/s`. Use `MAX_BATCH=2` or `4` for base `high` reasoning when per-request timeout budgets are tight; use `MAX_BATCH=8` for `medium` reasoning or LoRA-compressed workloads.
  - **`bf16x` + `pi-adapted` LoRA (`high`, `B=8, conc=8`)**: `161/183 (87.98%)` recall, `89.70%` `mustFindHitRate`, `2/72 (2.78%)` FP, `0/261` invalid/timeouts, `160.7 tok/s` sustained aggregate throughput (`737,810` tokens in `4,592 s` / `76.5 min`, `-46.3%` wall time vs base `high`, `3.49` accept/step).

## Prerequisites

- NVIDIA DGX Spark (GB10, `sm_121a`)
- CUDA Toolkit 13.0+ (`nvcc` on `PATH` or in `/usr/local/cuda/bin`)
- `clang` (used by `HCQ_RUNTIME_DEV=CPU:CLANG`)
- Python 3.11+
- ~45 GB free disk space (official HF checkpoint + converted NVFP4 GGUF + DFlash 2 drafter)

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/frankekn/inkling2-dgx-spark-tinygrad.git
cd inkling2-dgx-spark-tinygrad
./setup.sh
```

`setup.sh` creates `./.venv` and installs `numpy`, `jinja2`, and `tinygrad` from `frankekn/tinygrad@inkling2-gb10`.

### 2. Download Official Checkpoints (Apache 2.0)

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2
```

### 3. Losslessly Repack to NVFP4 GGUF

Use [`llama.cpp`](https://github.com/ggml-org/llama.cpp)'s converter (`--outtype auto` keeps native NVFP4/MXFP8/BF16/F32 tensors intact without re-quantizing):

```bash
python3 /path/to/llama.cpp/convert_hf_to_gguf.py \
  ./models/Inkling-2-Mini \
  --outtype auto \
  --outfile ./models/Inkling-2-Mini-NVFP4.gguf
```

### 4. Start the Server

Interactive 2-way default (`MAX_BATCH=2`, `PREFIX_CACHE_GB=12.0`, `CUDA_PREFILL_CHUNK=8192`, `127.0.0.1:8890`):

```bash
./serve.sh
```

Or run in the background (dedicated process group, waits for `/health`):

```bash
./serve.sh start
./serve.sh status
./serve.sh stop
```

For 4-way serving (use `PREFIX_CACHE_GB=4.0` if tighter RAM headroom is needed):

```bash
MAX_BATCH=4 PREFIX_CACHE_GB=12.0 CUDA_PREFILL_CHUNK=8192 ./serve.sh
```

For 8-way high-throughput serving (`~57.6 GiB` VRAM on GB10 with `~48.1 GiB` free; `~203 s` warmup for `B=1..8` CUDA Graphs, within `serve.sh`'s `WAIT_SECONDS=420` default):

```bash
MAX_BATCH=8 MAX_CONTEXT=131072 PREFIX_CACHE_GB=12.0 ./serve.sh
```

### Optional Agent-Efficiency LoRA (`LORA_DIR`)

Base weights remain the default. To reduce agent over-exploration and output verbosity with zero runtime overhead, you can optionally merge an attention-only LoRA such as [`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) (`51 MiB`, Apache 2.0) into the 96 BF16 attention projections (`q/k/v/o`) at load time while keeping all NVFP4/MXFP8 MoE experts intact (`b92c065`):

```bash
hf download harness-hub/Inkling-2-Mini-pi-adapted \
  adapter_config.json adapter_model.safetensors \
  --local-dir ./models/Inkling-2-Mini-pi-adapted

LORA_DIR=./models/Inkling-2-Mini-pi-adapted ./serve.sh
```

Measured on `b92c065` (`MAX_BATCH=2`, official DFlash 2 drafter, `32/32` greedy bit-exact):

| Suite (`pi` harness) | Effort | Metric | Base (`c1dbb81`) | + `pi-adapted` LoRA | Delta |
|---|---|---|---:|---:|---:|
| Internal 87-fixture coding suite (`x1`) | `medium` | Positive recall / FP / Invalid | `52/61` (`52/59` valid) / `0/24` / `2/87` | **`54/61` (`88.52%`)** / `1/24` / **`0/87`** | +2 pos, 0 invalid |
| | | Mean latency | `63.8 s` (`57.6 s` excl. timeout) | **`41.6 s`** *(vs TF `110.4 s`)* | **-34.8%** (-62.3% vs TF) |
| | | Total gen tokens / API calls | `236,939` / `638` | **`169,188`** / **`552`** | **-28.6%** / **-13.5%** |
| | | DFlash 2 acceptance (`tok/step`) | `3.30` | **`3.57`** | +8.2% |
| 2-way 12-fixture suite (`nf-speed2`) | `medium` | Mean latency / gen tokens | `46.2 s` / `25,904` | **`36.3 s`** / **`20,813`** | **-21.4%** / **-19.7%** |
| 2-way 12-fixture suite (`nf-speed2`) | `high` | Mean latency / gen tokens | `88.0 s` / `48,742` | **`50.8 s`** / **`28,614`** | **-42.3%** / **-41.3%** |

In the 8-way `high`-effort `x3` stress test on `166777c` (`bf16x`, `MAX_BATCH=8`, `concurrency=8`), adding `pi-adapted` LoRA cut wall time by `-46.3%` (`4,592 s` vs `8,552 s`) with `0/261` timeouts at `-1.64 pp` recall vs base `high` (`87.98%` vs `89.62%`).

### 5. Smoke Test

```bash
python3 scripts/smoke.py
```

Or query directly with `curl`:

```bash
curl -s http://127.0.0.1:8890/health
curl -s http://127.0.0.1:8890/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 64,
    "temperature": 1.0
  }'
```

## Configuration

### Launcher (`serve.sh`)

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `./models/Inkling-2-Mini-NVFP4.gguf` | Path to converted NVFP4 GGUF file |
| `DFLASH2_DIR` | `./models/Inkling-2-Mini-DFlash2` | DFlash 2 drafter HF directory (`""` disables speculative decoding) |
| `EAGLE_DIR` | *(empty)* | Optional TinyEagle drafter directory (overrides `DFLASH2_DIR`) |
| `LORA_DIR` | *(empty)* | Optional PEFT/vLLM attention LoRA adapter directory or safetensors merged at load time |
| `HOST` / `PORT` | `127.0.0.1` / `8890` | HTTP bind host and port |
| `MODEL_ALIAS` | `Inkling-2-Mini` | Model ID advertised on `/v1/models` |
| `MAX_CONTEXT` | `262144` | Context window per slot (use `131072` for `MAX_BATCH=8`) |
| `MAX_BATCH` | `2` | Maximum concurrent decode slots (`1..8`) |
| `KV_CACHE` | `fp8` | Full-attention KV precision (`fp8` or `fp16`) |
| `PREFIX_CACHE_GB` | `12.0` | Prefix checkpoint pool size in GiB (`0` disables) |
| `CUDA_PREFILL_CHUNK` | `8192` | Prefill chunk size in tokens |

### Engine Feature Flags

| Variable | Default | Description |
|---|---|---|
| `CUDA_BF16X_HEAD` | `1` | Lossless 12-bit `bf16x` target LM head (`0` reverts to per-row FP8) |
| `CUDA_BF16X_DENSE` | `1` | Lossless 12-bit `bf16x` attention projections `q/k/v/o/gate/rel` (`0` reverts to per-row FP8 for max prefill/decode throughput) |
| `PREFILL_BF16_RES` | `1` | BF16 prefill residual stream and fused prefill glue kernels (`B=1`, `T >= 128`) |
| `VER_ATTN_FP8_CPASYNC` | `1` | 1-stage raw-FP8 `cp.async.cg` global verify attention kernel (`4–5 CTAs/SM`, `0` spills) |
| `VER_ATTN_S_B8` | `3` | Split-K factor for `B=8` FP8 global verify attention (`192` CTAs = 4 exact SM121 waves) |
| `MOE_FP8_TM16` | `1` | `TILE_M=16` FP8 MoE grouped TC kernel for small batches `M <= 16` (`0` reverts to `TILE_M=64`) |
| `DFLASH2_ATTN_TC` | `1` | Shared-memory BF16 Tensor-Core FlashAttention for DFlash 2 drafter with wave-aligned split-K (`0` reverts to scalar ring attention) |
| `SERVE_INTERLEAVE_PREFILL` | `1` | Interleave long incoming prefills in chunks between active decode steps |
| `SERVE_INTERLEAVE_CHUNK` | `2048` | Token chunk size per interleaved prefill slice (`~0.4 s` per slice) |
| `SERVE_INTERLEAVE_DECODE_STEPS` | `1` | Active decode steps run between interleaved prefill chunks |
| `DFLASH_HOTVOCAB` | `1` | Restrict DFlash 2 draft proposals to the 64K hot vocabulary (target always verifies full 200,058 vocab) |
| `DFLASH2_ADAPTIVE` | `1` | Dynamically choose verification depth `{2, 4, 8}` using calibrated per-batch step latencies |
| `DFLASH2_REJECT` | `1` | Exact GPU rejection sampling for lossless `temperature > 0` speculative decoding |
| `DFLASH2_BV` | `0` | Opt-in Full-Vocab Block Verification (Sun et al., ICLR 2025) |
| `SPEC_LOOKUP` | `0` | Opt-in lossless hybrid prompt-lookup drafter |

## Known Limitations

- **Hardware scope**: Tuned specifically for NVIDIA GB10 (`sm_121a`) unified memory.
- **Cold long-prompt prefill**: 52K cold prefill takes `12.02 s` (`4,314.8 tok/s`) under the lossless `bf16x` default (`10.57 s` with `CUDA_BF16X_DENSE=0`) vs TensorFold v3 `10.31 s` (`5,029.7 tok/s`).
- **Interleaved prefill chunk pause**: Under staggered multi-stream arrivals, `SERVE_INTERLEAVE_PREFILL=1` bounds per-chunk decode interruption to `~0.4 s` (`2,048`-token slice) instead of blocking for the entire incoming prompt.
- **Startup warmup**: Packing `bf16x` weights, capturing CUDA Graphs, and calibrating speculative step latencies takes `~100 s` on `MAX_BATCH=2` and `~203 s` on `MAX_BATCH=8` (within `serve.sh`'s `WAIT_SECONDS=420` default).

## Credits and Licenses

- **This repository**: [MIT License](LICENSE).
- **[`tinygrad`](https://github.com/tinygrad/tinygrad)** and **[`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10)**: MIT License.
- **12-bit `bf16x` lossless tile format**: Following `pico` by Andy Shu (MIT License, Copyright (c) 2026 Andy Shu).
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**: Apache License 2.0 (Thinking Machines Lab, Inc.).
- **[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** / **[`z-lab/dflash`](https://github.com/z-lab/dflash)**: Apache License 2.0.
- **Optional agent-efficiency LoRA ([`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted))**: Apache License 2.0.
- **64K hot-vocabulary token list**: Derived from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (`inkling2-mini-hot-r2.json`, MIT License, Copyright (c) 2026 Zbigniew Majewski), following FR-Spec (Zhao et al., 2025).
- **Block Verification option (`DFLASH2_BV=1`)**: Based on Sun et al., ICLR 2025.
