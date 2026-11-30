# Inkling-2-Mini on NVIDIA DGX Spark (GB10) with tinygrad

![Inkling-2-Mini: hand-written kernels, per card](assets/banner.png)

![Inkling-2-Mini on one DGX Spark: 114.3 tok/s at 4 streams, +12.6% over TensorFold v3](assets/hero.png)

Run [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (NVFP4 + MXFP8) with [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) speculative decoding on NVIDIA DGX Spark (GB10, `sm_121a`) using the [`frankekn/tinygrad`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10) (`inkling2-gb10`) branch.

- Full `262,144`-token context window with FP8 full-attention KV cache and cross-slot prefix checkpointing.
- Pure-Python runtime built on `tinygrad` + `numpy` + `jinja2` (no PyTorch, Triton, or CMake build required at inference time).
- OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`).

## Architecture Highlights

All engine changes live in 11 files on [`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10):

- **Blackwell (`sm_121a`) Custom CUDA Kernels (`tinygrad/llm/cuda_kernels.py`)**: Hardware `mma_fp4` for NVFP4 MoE, hardware `mma_mxfp8` for dense FP8 projections and global Flash Prefill (`2 CTAs/SM`), FP16 sliding-window attention (SWA) Q128 prefill, vectorized conv/reduction kernels, and `0` PTX register spills across compiled kernels.
- **Multi-Batch CUDA Graph Replay (`tinygrad/llm/model.py`)**: Native `B=1..4` CUDA Graph replay via `TinyJit` / `cuGraphLaunch` with direct `B=2/3` slot mapping (no padding to `B=4`).
- **Lossless DFlash 2 Speculative Decoding (`tinygrad/llm/dflash2.py`, `tinygrad/llm/dflash2_hotvocab.py`)**: Exact GPU rejection sampling (`DFLASH2_REJECT=1`), startup-calibrated adaptive `{2, 4, 8}` verification depth (`DFLASH2_ADAPTIVE=1`), and a bundled MIT 64K hot-vocabulary draft head (`DFLASH_HOTVOCAB=1`; target model always verifies the full 200,058-token vocabulary).
- **Cross-Slot Prefix Cache (`tinygrad/llm/serve.py`)**: Saves and restores full-attention FP8 KV, live-window SWA ring buffers, and drafter state across slots within a configurable GPU memory budget (`--prefix_cache_gb`).

## Benchmarks on NVIDIA DGX Spark (GB10)

### Measurement Conditions

- **Hardware**: Single NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified LPDDR5X, 273 GB/s), SM clock locked at `1,989 MHz` for thermal stability.
- **Software**: Ubuntu 24.04 (aarch64), CUDA Toolkit 13.0, Driver `580.178.04`, Python 3.12, `clang` 18.
- **Serving Config**: `max_context=262144`, `kv_cache=fp8`, `temperature=1.0`, official `incoai/Inkling-2-Mini-DFlash2` drafter, identical official weights.
- **Comparison Protocol**: Exclusive alternating clean-host runs (`drop_caches`, one server in RAM at a time), 3-round medians against TensorFold v3 (`df1a5ab`).

### Single-Stream (1-Way)

Measured on `09c071e` (`MAX_BATCH=2`, `PREFIX_CACHE_GB=12.0`, `CUDA_PREFILL_CHUNK=8192`) vs TensorFold v3 (`--parallel 2`):

| Workload | Metric | tinygrad | TensorFold v3 | Delta |
|---|---|---:|---:|---:|
| EN code (`c=384`) | Decode | **77.68 tok/s** | 63.94 tok/s | **+21.5%** |
| EN code (`c=384`) | TTFT | **0.18 s** | 0.27 s | -33.3% |
| zh-TW (`c=384`) | Decode | **60.32 tok/s** | 55.36 tok/s | **+9.0%** |
| zh-TW (`c=384`) | TTFT | **0.22 s** | 0.29 s | -24.1% |
| 52K prompt (`p=51,877`) | Decode | **60.06 tok/s** | 58.36 tok/s | **+2.9%** |
| 52K prompt (`p=51,877`) | Cold prefill | 12.17 s (4,263.5 tok/s) | **10.31 s (5,033.0 tok/s)** | +1.86 s |

### Concurrent Multi-Stream (2-Way and 4-Way)

Measured on an internal 12-fixture coding/PR review suite (not bundled in this repo), 3-round medians, 0 errors:

| Concurrency | Config | Metric | tinygrad | TensorFold v3 | Delta |
|---|---|---|---:|---:|---:|
| **2-way** | `09c071e` (`B=2`, 12 GiB cache, `chunk=8192`) vs TF `PARALLEL=2` | Aggregate gen (wall) | **88.2 tok/s** | 82.6 tok/s | **+6.8%** |
| | | Per-stream decode | **50.5 tok/s** | 47.6 tok/s | +6.1% |
| | | Prefill | **3,451.0 tok/s** | 2,718.7 tok/s | +26.9% |
| | | Cache hit rate | **79%** | 75% | +4 pp |
| | | Mean latency | **49.3 s** | 52.2 s | -5.6% |
| **4-way** | `3cacbd0` (`B=4`, 4 GiB cache, `chunk=2048`) vs TF `PARALLEL=4` | Aggregate gen (wall) | **114.3 tok/s** | 101.5 tok/s | **+12.6%** |
| | | Per-stream decode | **34.5 tok/s** | 32.4 tok/s | +6.5% |
| | | Prefill | **3,325.2 tok/s** | 2,208.0 tok/s | +50.6% |
| | | Mean latency | **65.7 s** | 72.4 s | -9.3% |

Note: 4-way medians were measured on commit `3cacbd0` (prior to the `chunk=8192` and fp32 MoE `raw_out` updates in `09c071e`).

### Correctness and Quality

- **Bit-exact greedy checks (`T=0`)**: 100% bit-exact across `B=1..4`, sliding-window wraparound (`>1024`), and cross-slot prefix checkpoint restore; `0` PTX register spills across compiled kernels.
- **Coding evaluation**: On an internal 87-fixture coding suite (`medium` reasoning, `x1`), `tinygrad` scored `54/60 (90.00%)` (excluding 1 runner spawn timeout) vs TensorFold `55/61 (90.16%)`, with identical false-positive rate (`1/24`) and lower mean latency (`96.3 s` vs `110.4 s`, `-12.8%`).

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

For 4-way serving:

```bash
MAX_BATCH=4 PREFIX_CACHE_GB=4.0 CUDA_PREFILL_CHUNK=2048 ./serve.sh
```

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
| `HOST` / `PORT` | `127.0.0.1` / `8890` | HTTP bind host and port |
| `MODEL_ALIAS` | `Inkling-2-Mini` | Model ID advertised on `/v1/models` |
| `MAX_CONTEXT` | `262144` | Context window per slot |
| `MAX_BATCH` | `2` | Maximum concurrent decode slots (`1..4`) |
| `KV_CACHE` | `fp8` | Full-attention KV precision (`fp8` or `fp16`) |
| `PREFIX_CACHE_GB` | `12.0` | Prefix checkpoint pool size in GiB (`0` disables) |
| `CUDA_PREFILL_CHUNK` | `8192` | Prefill chunk size in tokens |

### Engine Feature Flags

| Variable | Default | Description |
|---|---|---|
| `DFLASH_HOTVOCAB` | `1` | Restrict DFlash 2 draft proposals to the 64K hot vocabulary (target always verifies full 200,058 vocab) |
| `DFLASH2_ADAPTIVE` | `1` | Dynamically choose verification depth `{2, 4, 8}` using calibrated per-batch step latencies |
| `DFLASH2_REJECT` | `1` | Exact GPU rejection sampling for lossless `temperature > 0` speculative decoding |
| `DFLASH2_BV` | `0` | Opt-in Full-Vocab Block Verification (Sun et al., ICLR 2025) |
| `SPEC_LOOKUP` | `0` | Opt-in lossless hybrid prompt-lookup drafter |

## Known Limitations

- **Hardware scope**: Tuned specifically for NVIDIA GB10 (`sm_121a`) unified memory.
- **Cold long-prompt prefill**: 52K cold prefill takes `12.17 s` vs TensorFold v3 `10.31 s`; the remaining gap is dominated by the FP32 prefill residual stream and glue kernels rather than Tensor Core GEMMs.
- **Non-preemptive prefill**: Under staggered 2-way arrivals, an incoming long prompt blocks decode on the active stream until prefill completes (measured `~809 ms` for 2.6K tokens and `~3.8 s` for 17.5K tokens).
- **Startup warmup**: Capturing `B=1..2` CUDA Graphs and calibrating speculative step latencies takes `~93 s` on `MAX_BATCH=2`.

## Credits and Licenses

- **This repository**: [MIT License](LICENSE).
- **[`tinygrad`](https://github.com/tinygrad/tinygrad)** and **[`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10)**: MIT License.
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**: Apache License 2.0 (Thinking Machines Lab, Inc.).
- **[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** / **[`z-lab/dflash`](https://github.com/z-lab/dflash)**: Apache License 2.0.
- **64K hot-vocabulary token list**: Derived from [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (`inkling2-mini-hot-r2.json`, MIT License, Copyright (c) 2026 Zbigniew Majewski), following FR-Spec (Zhao et al., 2025).
- **Block Verification option (`DFLASH2_BV=1`)**: Based on Sun et al., ICLR 2025.
