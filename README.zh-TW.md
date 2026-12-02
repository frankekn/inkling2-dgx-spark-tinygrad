# 在 NVIDIA DGX Spark (GB10) 上以 tinygrad 執行 Inkling-2-Mini

[English](README.md) | 繁體中文 | [日本語](README.ja.md)

![Inkling-2-Mini：先衝紅線，最後開渦輪](assets/banner.png)

![單台 DGX Spark 上的 Inkling-2-Mini：無損 LM head 與注意力層、與 TensorFold v3 同等品質、4 路併發 114.9 對 109.8 tok/s](assets/hero.png)

### Inkling-2-Mini 繪製日本

六個提示詞，各自要求產生一個獨立可執行的動畫 HTML 頁面，在單台 DGX Spark 上由本引擎以 4 路併發提供服務（`8a5ba2e`，無損 `bf16x` head 與注意力層、FP8 KV、開啟 DFlash 2、`reasoning_effort=medium`）。全部六頁於 433 s 總牆鐘時間內完成（整機約 ~124 tok/s）；單請求 decode 速度 37-58 tok/s，其中 58 tok/s 為最後一個請求單獨執行時測得。

![Inkling-2-Mini 在單台 DGX Spark 上繪製的六個動畫 HTML 頁面：伏見稻荷、新幹線、錦鯉池、富士山與鳥居、金閣寺、大阪城](assets/showcase.gif)

![六個頁面的耗時與各頁 tok/s](assets/showcase.png)

在 NVIDIA DGX Spark（GB10，`sm_121a`）上使用 [`frankekn/tinygrad`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10)（`inkling2-gb10`）分支執行 [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（NVFP4 + MXFP8），並搭配 [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) 投機解碼。

- 完整支援 `262,144`-token 上下文視窗、FP8 全注意力 KV 快取與跨 slot 前綴檢查點（prefix checkpointing）。
- 以 `tinygrad` + `numpy` + `jinja2` 建構的純 Python 推論引擎（推論時期無需 PyTorch、Triton 或 CMake 編譯）。
- 相容 OpenAI API 的 HTTP 伺服器（`/v1/chat/completions`、`/v1/models`、`/health`、`/metrics`）。

## 架構亮點

所有引擎改動均集中在 [`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10) 的 11 個檔案中：

- **無損 12-bit `bf16x` Head 與注意力層（`CUDA_BF16X_HEAD=1`、`CUDA_BF16X_DENSE=1`，自 `8a5ba2e` 起預設啟用）**：將 200,058 列的目標模型 LM head（`711.7 MB`，為 BF16 大小的 `0.772×`）與全部 24 層 / 48 次訪問的注意力投影（`q/k/v/o/gate/rel`）無損封裝（相對 BF16 遺失 `0` 位元），由 `m16n8k16` decode GEMM（3-warp wave 對齊 `o_proj`）與 `128×128` SMEM-tiled `ldmatrix` prefill kernel 執行（在 `sm_121a` 上 `0` PTX register spills）。搭配 FP16 滑動視窗 KV（`40/48` 次訪問為 FP16，`8/48` 次全注意力訪問為 FP8），權重與 KV 精度均嚴格高於 TensorFold v3（per-tensor FP8 注意力層 + `48/48` FP8 KV）。
- **Blackwell（`sm_121a`）客製 CUDA Kernels（`tinygrad/llm/cuda_kernels.py`）**：硬體 `mma_fp4` 供 NVFP4 MoE 使用（V3 `ro1_v3` tiles）、硬體 `mma_mxfp8` 供融合 MoE FP8 投影使用（包含 `B=2` 的 `TILE_M=16` grouped TC kernels，透過 `MOE_FP8_TM16=1` 啟用、`0.00e+00` 位元級一致；另可透過 `CUDA_BF16X_DENSE=0` 選用 dense FP8，並將小輸出 dense FP8 fusion 擴展至 `M <= 64, O <= 2304`）、BF16 prefill 殘差串流（`PREFILL_BF16_RES=1`）、單階段 `cp.async.cg` FP8 全域驗證注意力（`VER_ATTN_FP8_CPASYNC=1`，4–5 CTAs/SM，於 `B=8` 採用 wave 對齊 split-K `VER_ATTN_S_B8=3` = `192` CTAs / 4 個完整 SM121 wave）、`cuda_loop_ctrl_down` 門檻修正（`BT >= 128`）以消除 `B=8` 下的 CTA 飢餓、fallback BF16 MoE `gridDim.x/y` 溢位修正（`95bba61`）、FP16 滑動視窗注意力（SWA）Q128 prefill、向量化 conv/reduction kernels，且所有編譯後 kernel 均為 `0` PTX register spills。
- **多批次 CUDA Graph 重播（`tinygrad/llm/model.py`）**：透過 `TinyJit` / `cuGraphLaunch` 原生支援 `B=1..8` CUDA Graph 重播並直接對應 slot（不補齊至 `max_batch`）；在 GB10 上以 `131,072`-token 上下文執行 8 路併發僅佔 `57.6 GiB` VRAM（尚餘 `48.1 GiB` 可用）。
- **無損 DFlash 2 投機解碼（`tinygrad/llm/dflash2.py`、`tinygrad/llm/dflash2_hotvocab.py`）**：採用共享記憶體 BF16 Tensor-Core FlashAttention（`DFLASH2_ATTN_TC=1`）搭配 wave 對齊 split-K（`S=1/2/4/8` 對應 `CH=12/6/4/2`，`0` spills），在 `B=1..8` 間將端到端 draft step 延遲降低 `12.9%` 至 `34.7%`；搭配精確 GPU 拒絕取樣（`DFLASH2_REJECT=1`）、啟動校準自適應 `{2, 4, 8}` 驗證深度（`DFLASH2_ADAPTIVE=1`），以及內建 MIT 授權的 64K 熱門詞表 draft head（`DFLASH_HOTVOCAB=1`；目標模型始終驗證完整的 200,058 詞表）。
- **跨 Slot 前綴快取與分塊 Prefill 穿插排程（`tinygrad/llm/serve.py`）**：支援跨 slot 儲存與還原全注意力 FP8 KV、活躍視窗 SWA 環形緩衝區與 drafter 狀態（`--prefix_cache_gb`），並以每塊 `2,048` token 穿插於 decode 步驟之間執行長輸入 prefill（`SERVE_INTERLEAVE_PREFILL=1`），避免數秒等級的 decode 卡頓。

## NVIDIA DGX Spark (GB10) 基準測試

### 測試條件

- **硬體**：單台 NVIDIA DGX Spark（GB10 `sm_121a`，128 GiB 統一記憶體 LPDDR5X，273 GB/s），SM 時脈鎖定於 `1,989 MHz` 以維持溫控穩定。
- **軟體**：Ubuntu 24.04（aarch64）、CUDA Toolkit 13.0、驅動程式 `580.178.04`、Python 3.12、`clang` 18。
- **服務設定**：`max_context=262144`、`kv_cache=fp8`、`temperature=1.0`、官方 `incoai/Inkling-2-Mini-DFlash2` drafter，使用完全相同的官方權重。
- **對照協定**：獨佔式交替淨機實測（`drop_caches`，RAM 中同一時間僅駐留單一伺服器），採 3 輪中位數與 TensorFold v3（`df1a5ab`）對照。

### 單路（1-Way）

在 `MAX_BATCH=2`、`PREFIX_CACHE_GB=12.0`、`CUDA_PREFILL_CHUNK=8192` 下比較 `c1dbb81`（FP8 head/注意力基線，等同 `CUDA_BF16X_HEAD=0 CUDA_BF16X_DENSE=0`，3 輪中位數）與 `8a5ba2e`（無損 12-bit `bf16x` 預設值，1 輪獨佔 GB10 實測），對照 TensorFold v3（`--parallel 2`，3 輪中位數）：

| 工作負載 | 指標 | tinygrad `8a5ba2e`（`bf16x` 預設，1r） | tinygrad `c1dbb81`（FP8 dense/head，3r 中位數） | TensorFold v3（3r 中位數） |
|---|---|---:|---:|---:|
| EN code (`c=384`) | Decode | **77.75 tok/s** | **77.78 tok/s** | 77.04 tok/s |
| EN code (`c=384`) | TTFT | **0.19 s** | **0.18 s** | 0.27 s |
| zh-TW (`c=384`) | Decode | 53.63 tok/s | **58.37 tok/s** | 54.75 tok/s |
| zh-TW (`c=384`) | TTFT | **0.21 s** | **0.20 s** | 0.29 s |
| 52K prompt (`p=51,877`) | Decode | **60.07 tok/s** | **55.67 tok/s** | 52.49 tok/s |
| 52K prompt (`p=51,877`) | Cold prefill | 12.02 s (4,314.8 tok/s) | 10.57 s (4,905.6 tok/s) | **10.31 s (5,029.7 tok/s)** |

### 多路併發（2-Way 與 4-Way）

於內部 12 題程式碼 / PR 審查測試集實測（未附於本 repo），0 錯誤（`c1dbb81`、`3cacbd0` 與 TensorFold v3 為 3 輪中位數；`8a5ba2e` `bf16x` 預設值為 1 輪獨佔 GB10 實測）：

| 併發路數 | 設定 | 指標 | tinygrad | TensorFold v3 | 差異 |
|---|---|---|---:|---:|---:|
| **2-way**（`bf16x` 預設） | `8a5ba2e`（`B=2`、12 GiB 快取、`chunk=8192`、無損 `bf16x` head+attn，1r）對 TF `PARALLEL=2` | 整體生成吞吐（wall） | **85.9 tok/s** | 81.5 tok/s | **+5.4%** |
| | | 單路 decode | **49.5 tok/s** | 47.2 tok/s | +4.9% |
| | | Prefill | **3,362.1 tok/s** | 2,653.9 tok/s | +26.7% |
| | | 快取命中率 | **79%** | 77% | +2 pp |
| | | 平均延遲 | **48.3 s** | 53.3 s | **-9.4%** |
| **2-way**（FP8 基線） | `c1dbb81`（`B=2`、12 GiB 快取、`chunk=8192`、穿插 `2048`，3r 中位數）對 TF `PARALLEL=2` | 整體生成吞吐（wall） | **89.9 tok/s** | 81.5 tok/s | **+10.3%** |
| | | 單路 decode | **51.0 tok/s** | 47.2 tok/s | +8.1% |
| | | Prefill | **3,513.7 tok/s** | 2,653.9 tok/s | +32.4% |
| | | 快取命中率 | **79%** | 77% | +2 pp |
| | | 平均延遲 | **46.2 s** | 53.3 s | -13.3% |
| **4-way**（`bf16x` 預設） | `8a5ba2e`（`B=4`、12 GiB 快取、`chunk=8192`、無損 `bf16x` head+attn，1r）對 TF `PARALLEL=4` | 整體生成吞吐（wall） | **104.9 tok/s** | 101.5 tok/s | **+3.3%** |
| | | 單路 decode | 31.5 tok/s | **32.4 tok/s** | -2.8% |
| | | Prefill | **3,256.1 tok/s** | 2,208.0 tok/s | **+47.5%** |
| | | 快取命中率 | 78% | — | — |
| | | 平均延遲 | 75.7 s | **72.4 s** | +4.6% |
| **4-way**（FP8 基線） | `3cacbd0`（`B=4`、4 GiB 快取、`chunk=2048`，3r 中位數）對 TF `PARALLEL=4` | 整體生成吞吐（wall） | **114.3 tok/s** | 101.5 tok/s | **+12.6%** |
| | | 單路 decode | **34.5 tok/s** | 32.4 tok/s | +6.5% |
| | | Prefill | **3,325.2 tok/s** | 2,208.0 tok/s | +50.6% |
| | | 平均延遲 | **65.7 s** | 72.4 s | -9.3% |

註：4-way FP8 基線中位數測於 commit `3cacbd0`（早於 `chunk=8192`、`PREFILL_BF16_RES`、`VER_ATTN_FP8_CPASYNC`、穿插 prefill 與 `bf16x` 更新）。

### 8-Way 併發與 Kernel 更新（`166777c`）

確定性配對 A/B 實測（`166777c` 新 kernel 開啟對關閉，`temperature=0.0`，無損 `bf16x` 預設值，`max_context=131072`）：

| 上下文與批次 | Draft step（`ms`，OFF -> ON） | Total step（`ms`，OFF -> ON） | 整體吞吐（`tok/s`，OFF -> ON） |
|---|---:|---:|---:|
| `4K, B=1` | `3.94 -> 3.43` (`-12.9%`) | `54.43 -> 53.92` (`-0.9%`) | `75.7 -> 73.4` |
| `4K, B=2` | `4.62 -> 3.73` (`-19.3%`) | `73.09 -> 72.33` (`-1.0%`) | `133.0 -> 134.9` |
| `4K, B=4` | `5.85 -> 4.32` (`-26.2%`) | `99.48 -> 97.37` (`-2.1%`) | `177.3 -> 196.0` |
| `4K, B=8` | `9.42 -> 6.15` (`-34.7%`) | `136.25 -> 127.83` (`-6.2%`) | `254.0 -> 292.3` |
| `32K, B=1` | `3.99 -> 3.44` (`-13.8%`) | `59.80 -> 58.48` (`-2.2%`) | `104.3 -> 106.7` |
| `32K, B=2` | `4.59 -> 3.76` (`-18.1%`) | `79.42 -> 78.65` (`-1.0%`) | `131.5 -> 132.7` |
| `32K, B=4` | `5.88 -> 4.30` (`-26.9%`) | `107.98 -> 106.34` (`-1.5%`) | `154.8 -> 157.2` |
| `32K, B=8` | `9.41 -> 6.38` (`-32.2%`) | `156.82 -> 157.24` (`+0.3%`) | `207.4 -> 201.2` |

註：`32K` `B=1/2/4` 在 25 步內的 token SHA 完全一致；整體 `tok/s` 同時受單步延遲與每步 draft 接受數影響。

- **Prefill（`166777c` 對 `8a5ba2e`，`bf16x` 預設值）**：`4K` `5,371.3 tok/s`（`+1.06%`）、`8K` `5,216.3 tok/s`（`+0.43%`）、`32K` `4,715.4 tok/s`（`+0.33%`）、`60K` `4,272.7 tok/s`（`+0.18%`）。
- **Live HTTP 8 路對 4 路（`MAX_BATCH=8`、`MAX_CONTEXT=131072`、`PREFIX_CACHE_GB=12.0`，8 個程式題 × 256 生成 tokens = 2,048 tokens）**：`concurrency=4` 耗時 `16.98 s`（`120.6 tok/s`，`3.213` accept/step），對比 `concurrency=8` 耗時 **`11.41 s`**（牆鐘時間 **`-32.8%`**，**`179.5 tok/s`**，端到端吞吐 **`+48.8%`**，`3.238` accept/step，`0` 錯誤）。

### 正確性與品質

- **位元級一致檢查**：`bf16x` LM head 往返打包 `0/460,933,632` 位元差異（`711.69 MB`，`25,526` raw tiles）；DFlash 2 貪婪解碼（`T=0`）於 Base 與 `--lora` 在 `B=1..8` 全面達成 `32/32` 位元級一致（`166777c` 於 `131K` 上下文共 `15/15` 串流 `32/32` 貪婪位元級一致，ON 對 OFF 與對照純 `B=1` 皆一致）；fallback BF16 MoE prefill（`CUDA_FP8_WEIGHTS=0`、`chunk=8192`）精確比對通過（`95bba61`）；跨滑動視窗回繞（`>1024`）、分塊 prefill 穿插與跨 slot 前綴檢查點還原皆 100% 位元級一致；所有編譯後 kernel 均為 `0` PTX register spills。
- **Softcapped KL 稽核（`cap=30.0`、`T=1.0`，對照 FP32 GEMV / FP16 KV 參考值）**：將目標模型 LM head 與全部 48 次注意力層訪問由 per-row FP8（`c1dbb81`）切換至無損 `bf16x`（`8a5ba2e`）後，Track A 平均 KL 在 `en_code` 降低 **-36%**（`0.00475 -> 0.00302`）、`zh_tw` 降低 **-62%**（`0.00397 -> 0.00151`）、`pr_review` 降低 **-40%**（`0.00407 -> 0.00243`）。
- **程式評測（對等 4 路對 4 路配對 3 次抽樣 `x3`，每組 261 draws）**：於內部 87 題程式審查測試集（`medium` 思考強度、`temperature=1.0`、獨佔 GB10 實測、本機 loopback），Base `8a5ba2e`（`bf16x` 預設值、`MAX_BATCH=4`、`PREFIX_CACHE_GB=12.0`、`concurrency=4`）在品質上與 TensorFold v3（`parallel=4`、`concurrency=4`）統計無顯著差異（`162/183` 對 `164/183`，61 題正樣本配對差 `-1.09 pp`，95% bootstrap CI `[-4.92, +2.73] pp`，雙尾排列檢定 `p = 0.8061`；`verdictMatchRate`、FP 與 invalid 完全平手），且在每一項對等 4 路速度指標上領先 TensorFold v3（總牆鐘時間 `-4.7%`、平均延遲 `-4.6%`、整體吞吐 `+4.6%`、prefill `+23.3%`）：

| 指標（對等 4 路 `x3`，261 draws） | tinygrad `8a5ba2e`（`bf16x`，`B=4, conc=4`） | TensorFold v3（`parallel=4, conc=4`） | 差異 |
|---|---:|---:|---:|
| 正樣本召回率（`hits/183`） | 162/183 (88.52%) | 164/183 (89.62%) | -1.09 pp (`p = 0.8061`) |
| 單輪正樣本召回率 | `54/61`, `53/61`, `55/61` | `56/61`, `53/61`, `55/61` | 無顯著差異 |
| 正樣本召回率（排除 `pi` 600s 逾時） | 162/182 (89.01%) | 164/182 (90.11%) | -1.10 pp |
| `mustFindHitRate` | 90.41% | 91.49% | -1.08 pp |
| 誤報率（`fps/72`） | **2/72 (2.78%)** | **2/72 (2.78%)** | **0.00 pp**（完全平手） |
| 無效回應（`inv/261`） | **1/261 (0.38%)** *（1 次 `pi` 逾時）* | **1/261 (0.38%)** *（1 次 `pi` 逾時）* | **0**（完全平手） |
| `verdictMatchRate` | **93.87%** | **93.87%** | **0.00 pp**（完全平手） |
| 總牆鐘時間（261 draws） | **6,247 s** | 6,553 s | **-4.7%** (-306 s) |
| 每題平均延遲 | **95.5 s** | 100.1 s | **-4.6%** |
| 整體生成吞吐（`gen/wall`） | **114.9 tok/s** *（717,482 tok）* | 109.8 tok/s *（719,463 tok）* | **+4.6%** |
| 單路 decode | **30.9 tok/s** | 29.7 tok/s | **+4.0%** |
| Prefill 吞吐 | **3,163.5 tok/s** | 2,565.6 tok/s | **+23.3%** |
| 前綴快取命中率 | **81.9%** | 77.4% | **+4.5 pp** |

在對等 4 路 `x3` 測試的全部 61 題正樣本中，有一題 tinygrad 領先 `>= 2/3`（`holdout-pagination-round-down`：`3/3` 對 `1/3`），另有一題 TensorFold 領先 `>= 2/3`（`go-backend-slop-swallow`：`0/3` 對 `2/3`）。在額外的 `8a5ba2e` `B=2`（`conc=2`）`x3` 實測中，tinygrad 取得 `164/183 (89.62%)`（`53, 56, 55 / 61`）、`1/72 (1.39%)` FP、平均延遲 `65.7 s`（計入初始 `x1` `54/61` 在內，全部 7 輪 `8a5ba2e` 共 `380/427 = 88.99%`）。

- **8 路 `high` 強度壓力測試（`166777c`，兩輪 `x3` 共 522 次連續 draws，`MAX_BATCH=8`、`MAX_CONTEXT=131072`、`concurrency=8`，`0` 伺服器當機 / OOM，共生成 `2.08M` tokens）**：
  - **Base `bf16x`（`high`，`B=8, conc=8`）**：召回率 `164/183 (89.62%)`、`mustFindHitRate` `91.58%`（實測新高）、T1 `100%` / T2 `93.52%` / T3 `77.78%`、FP `2/72 (2.78%)`、每正樣本平均雜訊 `0.0219`、持續整體吞吐 `156.7 tok/s`（`8,552 s` 內生成 `1,340,373` tokens，`3.23` accept/step）。有 `4/261` draws 觸及評測框架單次 600 s 逾時限制，原因是 `high` 思考強度輸出量約為 `medium` 的 1.9 倍，同時 8 路併發使單路速度降至約 `~21.6 tok/s`。實務建議：使用 Base 權重搭配 `high` 思考且單請求逾時預算較緊時，建議採 `MAX_BATCH=2` 或 `4`；`MAX_BATCH=8` 最適合 `medium` 思考或搭配 LoRA 精簡輸出的工作負載。
  - **`bf16x` + `pi-adapted` LoRA（`high`，`B=8, conc=8`）**：召回率 `161/183 (87.98%)`、`mustFindHitRate` `89.70%`、FP `2/72 (2.78%)`、`0/261` 無效回應 / 逾時、持續整體吞吐 `160.7 tok/s`（`4,592 s` / `76.5 min` 內生成 `737,810` tokens，總牆鐘時間較 Base `high` 縮短 `-46.3%`，`3.49` accept/step）。

## 系統需求

- NVIDIA DGX Spark（GB10，`sm_121a`）
- CUDA Toolkit 13.0+（`nvcc` 位於 `PATH` 或 `/usr/local/cuda/bin`）
- `clang`（供 `HCQ_RUNTIME_DEV=CPU:CLANG` 使用）
- Python 3.11+
- 約 ~45 GB 可用磁碟空間（官方 HF 權重 + 轉換後的 NVFP4 GGUF + DFlash 2 drafter）

## 快速開始

### 1. Clone 與安裝

```bash
git clone https://github.com/frankekn/inkling2-dgx-spark-tinygrad.git
cd inkling2-dgx-spark-tinygrad
./setup.sh
```

`setup.sh` 會建立 `./.venv`，並安裝 `numpy`、`jinja2` 與來自 `frankekn/tinygrad@inkling2-gb10` 的 `tinygrad`。

### 2. 下載官方權重（Apache 2.0）

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2
```

### 3. 無損重打包為 NVFP4 GGUF

使用 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 的轉換腳本（`--outtype auto` 會保留原生 NVFP4/MXFP8/BF16/F32 張量，不重新量化）：

```bash
python3 /path/to/llama.cpp/convert_hf_to_gguf.py \
  ./models/Inkling-2-Mini \
  --outtype auto \
  --outfile ./models/Inkling-2-Mini-NVFP4.gguf
```

### 4. 啟動伺服器

互動式 2 路預設設定（`MAX_BATCH=2`、`PREFIX_CACHE_GB=12.0`、`CUDA_PREFILL_CHUNK=8192`、`127.0.0.1:8890`）：

```bash
./serve.sh
```

或在背景執行（獨立 process group，啟動時自動等待 `/health` 就緒）：

```bash
./serve.sh start
./serve.sh status
./serve.sh stop
```

4 路併發服務（若需要更多記憶體餘裕，可將 `PREFIX_CACHE_GB=4.0`）：

```bash
MAX_BATCH=4 PREFIX_CACHE_GB=12.0 CUDA_PREFILL_CHUNK=8192 ./serve.sh
```

8 路高吞吐服務（在 GB10 上約佔 `~57.6 GiB` VRAM、餘 `~48.1 GiB` 可用；暖機擷取 `B=1..8` CUDA Graphs 約需 `~203 s`，落在 `serve.sh` 預設的 `WAIT_SECONDS=420` 範圍內）：

```bash
MAX_BATCH=8 MAX_CONTEXT=131072 PREFIX_CACHE_GB=12.0 ./serve.sh
```

### 選用：Agent 效率 LoRA（`LORA_DIR`）

預設仍使用官方 Base 權重。若希望在零執行期開銷下減少 agent 過度探索與冗長輸出，可選配在載入時將僅作用於注意力層的 LoRA（例如 [`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)，`51 MiB`，Apache 2.0）合併至 96 個 BF16 注意力投影層（`q/k/v/o`），同時完整保留所有 NVFP4/MXFP8 MoE 專家權重（`b92c065`）：

```bash
hf download harness-hub/Inkling-2-Mini-pi-adapted \
  adapter_config.json adapter_model.safetensors \
  --local-dir ./models/Inkling-2-Mini-pi-adapted

LORA_DIR=./models/Inkling-2-Mini-pi-adapted ./serve.sh
```

測於 `b92c065`（`MAX_BATCH=2`、官方 DFlash 2 drafter、`32/32` 貪婪位元級一致）：

| 測試集（`pi` 框架） | 思考強度 | 指標 | Base（`c1dbb81`） | + `pi-adapted` LoRA | 差異 |
|---|---|---|---:|---:|---:|
| 內部 87 題程式測試集（`x1`） | `medium` | 正樣本召回率 / FP / 無效回應 | `52/61`（有效 `52/59`） / `0/24` / `2/87` | **`54/61` (`88.52%`)** / `1/24` / **`0/87`** | +2 正樣本，0 無效 |
| | | 平均延遲 | `63.8 s`（排除逾時 `57.6 s`） | **`41.6 s`** *（對 TF `110.4 s`）* | **-34.8%**（對 TF -62.3%） |
| | | 總生成 tokens / API 呼叫數 | `236,939` / `638` | **`169,188`** / **`552`** | **-28.6%** / **-13.5%** |
| | | DFlash 2 接受率（`tok/step`） | `3.30` | **`3.57`** | +8.2% |
| 2 路 12 題測試集（`nf-speed2`） | `medium` | 平均延遲 / 生成 tokens | `46.2 s` / `25,904` | **`36.3 s`** / **`20,813`** | **-21.4%** / **-19.7%** |
| 2 路 12 題測試集（`nf-speed2`） | `high` | 平均延遲 / 生成 tokens | `88.0 s` / `48,742` | **`50.8 s`** / **`28,614`** | **-42.3%** / **-41.3%** |

在 `166777c` 的 8 路 `high` 強度 `x3` 壓力測試（`bf16x`、`MAX_BATCH=8`、`concurrency=8`）中，掛載 `pi-adapted` LoRA 使總牆鐘時間縮短 `-46.3%`（`4,592 s` 對 `8,552 s`）且 `0/261` 逾時，召回率相對 Base `high` 為 `-1.64 pp`（`87.98%` 對 `89.62%`）。

### 5. 煙霧測試

```bash
python3 scripts/smoke.py
```

或直接以 `curl` 查詢：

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

## 設定參數

### 啟動腳本（`serve.sh`）

| 變數 | 預設值 | 說明 |
|---|---|---|
| `MODEL` | `./models/Inkling-2-Mini-NVFP4.gguf` | 轉換後的 NVFP4 GGUF 檔案路徑 |
| `DFLASH2_DIR` | `./models/Inkling-2-Mini-DFlash2` | DFlash 2 drafter HF 目錄（設為 `""` 可關閉投機解碼） |
| `EAGLE_DIR` | *（空）* | 選用 TinyEagle drafter 目錄（會覆蓋 `DFLASH2_DIR`） |
| `LORA_DIR` | *（空）* | 選用 PEFT/vLLM 注意力層 LoRA 目錄或 safetensors（載入時合併） |
| `HOST` / `PORT` | `127.0.0.1` / `8890` | HTTP 監聽位址與埠號 |
| `MODEL_ALIAS` | `Inkling-2-Mini` | `/v1/models` 對外宣告的模型 ID |
| `MAX_CONTEXT` | `262144` | 單一 slot 上下文視窗大小（`MAX_BATCH=8` 時請設為 `131072`） |
| `MAX_BATCH` | `2` | 最大同時解碼 slot 數（`1..8`） |
| `KV_CACHE` | `fp8` | 全注意力層 KV 精度（`fp8` 或 `fp16`） |
| `PREFIX_CACHE_GB` | `12.0` | 前綴檢查點快取池大小（單位 GiB，設為 `0` 關閉） |
| `CUDA_PREFILL_CHUNK` | `8192` | Prefill 分塊大小（單位 token） |

### 引擎功能旗標

| 變數 | 預設值 | 說明 |
|---|---|---|
| `CUDA_BF16X_HEAD` | `1` | 無損 12-bit `bf16x` 目標模型 LM head（設為 `0` 退回 per-row FP8） |
| `CUDA_BF16X_DENSE` | `1` | 無損 12-bit `bf16x` 注意力投影 `q/k/v/o/gate/rel`（設為 `0` 退回 per-row FP8 以換取最高 prefill/decode 吞吐） |
| `PREFILL_BF16_RES` | `1` | BF16 prefill 殘差串流與融合 prefill 銜接 kernels（`B=1`，`T >= 128`） |
| `VER_ATTN_FP8_CPASYNC` | `1` | 單階段原始 FP8 `cp.async.cg` 全域驗證注意力 kernel（`4–5 CTAs/SM`，`0` spills） |
| `VER_ATTN_S_B8` | `3` | `B=8` FP8 全域驗證注意力的 split-K 係數（`192` CTAs = 4 個完整 SM121 wave） |
| `MOE_FP8_TM16` | `1` | 小批次 `M <= 16` 使用 `TILE_M=16` FP8 MoE grouped TC kernel（設為 `0` 退回 `TILE_M=64`） |
| `DFLASH2_ATTN_TC` | `1` | DFlash 2 drafter 共享記憶體 BF16 Tensor-Core FlashAttention 搭配 wave 對齊 split-K（設為 `0` 退回純量環形注意力） |
| `SERVE_INTERLEAVE_PREFILL` | `1` | 將新進長 prompt 的 prefill 分塊穿插於活躍 decode 步驟間執行 |
| `SERVE_INTERLEAVE_CHUNK` | `2048` | 每次穿插 prefill 切片的 token 數（每片約 `~0.4 s`） |
| `SERVE_INTERLEAVE_DECODE_STEPS` | `1` | 兩次穿插 prefill 分塊之間執行的活躍 decode 步數 |
| `DFLASH_HOTVOCAB` | `1` | 將 DFlash 2 草稿提議限縮於 64K 熱門詞表（目標模型始終驗證完整 200,058 詞表） |
| `DFLASH2_ADAPTIVE` | `1` | 依啟動校準的各 batch 單步延遲動態選擇驗證深度 `{2, 4, 8}` |
| `DFLASH2_REJECT` | `1` | 精確 GPU 拒絕取樣，提供 `temperature > 0` 下的無損投機解碼 |
| `DFLASH2_BV` | `0` | 選用全詞表 Block Verification（Sun et al., ICLR 2025） |
| `SPEC_LOOKUP` | `0` | 選用無損混合 prompt-lookup drafter |

## 已知限制

- **硬體適用範圍**：專為 NVIDIA GB10（`sm_121a`）統一記憶體架構調校。
- **長輸入冷啟動 prefill**：在無損 `bf16x` 預設值下，52K 冷 prefill 耗時 `12.02 s`（`4,314.8 tok/s`；設為 `CUDA_BF16X_DENSE=0` 為 `10.57 s`），對比 TensorFold v3 為 `10.31 s`（`5,029.7 tok/s`）。
- **穿插 prefill 分塊停頓**：多路請求交錯抵達時，`SERVE_INTERLEAVE_PREFILL=1` 會將每次 decode 中斷壓在 `~0.4 s`（單片 `2,048` tokens），避免被整段新進 prompt 阻塞。
- **啟動暖機時間**：封裝 `bf16x` 權重、擷取 CUDA Graphs 與校準投機步長延遲，在 `MAX_BATCH=2` 約需 `~100 s`，在 `MAX_BATCH=8` 約需 `~203 s`（皆在 `serve.sh` 預設 `WAIT_SECONDS=420` 範圍內）。

## 致謝與授權

- **本專案**：[MIT License](LICENSE)。
- **[`tinygrad`](https://github.com/tinygrad/tinygrad)** 與 **[`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10)**：MIT License。
- **12-bit `bf16x` 無損 tile 格式**：參考 Andy Shu 的 `pico`（MIT License, Copyright (c) 2026 Andy Shu）。
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**：Apache License 2.0（Thinking Machines Lab, Inc.）。
- **[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** / **[`z-lab/dflash`](https://github.com/z-lab/dflash)**：Apache License 2.0。
- **選用 Agent 效率 LoRA（[`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)）**：Apache License 2.0。
- **64K 熱門詞表**：衍生自 [`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)（`inkling2-mini-hot-r2.json`，MIT License, Copyright (c) 2026 Zbigniew Majewski），依循 FR-Spec（Zhao et al., 2025）。
- **Block Verification 選項（`DFLASH2_BV=1`）**：基於 Sun et al., ICLR 2025。
