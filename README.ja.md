# NVIDIA DGX Spark (GB10) 上で tinygrad により Inkling-2-Mini を実行

[English](README.md) | [繁體中文](README.zh-TW.md) | 日本語

![Inkling-2-Mini: 先にレッドライン、最後にターボ](assets/banner.png)

![単一 DGX Spark 上の Inkling-2-Mini: ロスレス LM head + アテンション、TensorFold v3 と同等の品質、4 ストリーム同時実行で 114.9 対 109.8 tok/s](assets/hero.png)

### Inkling-2-Mini が描く日本

それぞれ 1 つの自己完結型アニメーション HTML ページを生成する 6 つのプロンプトを、単一の DGX Spark 上で本ランタイムにより 4 並列で処理しました（`8a5ba2e`、ロスレス `bf16x` head + アテンション、FP8 KV、DFlash 2 有効、`reasoning_effort=medium`）。6 ページすべてが合計 433 s の実時間（システム全体で約 ~124 tok/s）で完了し、リクエストあたりの decode 速度は 37-58 tok/s（58 tok/s は最後のリクエストが単独実行された際の数値）でした。

![単一 DGX Spark 上で Inkling-2-Mini が描いた 6 つのアニメーション HTML ページ: 伏見稲荷、新幹線、鯉の池、富士山と鳥居、金閣寺、大阪城](assets/showcase.gif)

![6 ページそれぞれの所要時間と tok/s](assets/showcase.png)

[`frankekn/tinygrad`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10)（`inkling2-gb10`）ブランチを用いて、NVIDIA DGX Spark（GB10、`sm_121a`）上で [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)（NVFP4 + MXFP8）と [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) 投機的デコードを実行します。

- `262,144` トークンのフルコンテキストウィンドウ、FP8 フルアテンション KV キャッシュ、スロット間プレフィックス・チェックポイント機能に対応。
- `tinygrad` + `numpy` + `jinja2` による純粋な Python ランタイム（推論時に PyTorch・Triton・CMake ビルド不要）。
- OpenAI 互換 HTTP サーバー（`/v1/chat/completions`、`/v1/models`、`/health`、`/metrics`）。

## アーキテクチャのハイライト

エンジン側の変更はすべて [`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10) の 11 ファイルに収まっています。

- **ロスレス 12-bit `bf16x` Head & アテンション（`CUDA_BF16X_HEAD=1`、`CUDA_BF16X_DENSE=1`、`8a5ba2e` 以降のデフォルト）**：200,058 行のターゲット LM head（`711.7 MB`、BF16 比 `0.772×`）および全 24 層 / 48 visit のアテンション射影（`q/k/v/o/gate/rel`）をロスレスでパック（BF16 からのビット欠損 `0`）。`m16n8k16` decode GEMM（3-warp wave 整列 `o_proj`）と `128×128` SMEM タイル `ldmatrix` prefill カーネルにより実行されます（`sm_121a` 上で PTX レジスタスピル `0`）。FP16 スライディングウィンドウ KV（`40/48` visit が FP16、`8/48` フルアテンション visit が FP8）と合わせ、重み・KV 精度ともに TensorFold v3（per-tensor FP8 アテンション + `48/48` FP8 KV）を厳密に上回ります。
- **Blackwell（`sm_121a`）カスタム CUDA カーネル（`tinygrad/llm/cuda_kernels.py`）**：NVFP4 MoE 向けハードウェア `mma_fp4`（V3 `ro1_v3` タイル）、融合 MoE FP8 射影向けハードウェア `mma_mxfp8`（`MOE_FP8_TM16=1` による `B=2` 向け `TILE_M=16` grouped TC カーネル、`0.00e+00` ビット完全一致、および `CUDA_BF16X_DENSE=0` による任意 dense FP8、さらに `M <= 64, O <= 2304` への小出力 dense FP8 融合拡張を含む）、BF16 prefill 残差ストリーム（`PREFILL_BF16_RES=1`）、1 ステージ `cp.async.cg` FP8 グローバル検証アテンション（`VER_ATTN_FP8_CPASYNC=1`、4–5 CTAs/SM、`B=8` では wave 整列 split-K `VER_ATTN_S_B8=3` = `192` CTAs / 4 フル SM121 wave）、`B=8` 時の CTA 飢餓を防ぐ `cuda_loop_ctrl_down` しきい値修正（`BT >= 128`）、フォールバック BF16 MoE の `gridDim.x/y` オーバーフロー修正（`95bba61`）、FP16 スライディングウィンドウ・アテンション（SWA）Q128 prefill、ベクトル化 conv/reduction カーネルを搭載し、全コンパイル済みカーネルで PTX レジスタスピル `0` を達成しています。
- **マルチバッチ CUDA Graph リプレイ（`tinygrad/llm/model.py`）**：`TinyJit` / `cuGraphLaunch` により `B=1..8` のネイティブ CUDA Graph リプレイを直接スロットマッピングで実行（`max_batch` へのパディング不要）。GB10 上で `131,072` トークン・コンテキストの 8 並列サービング時は VRAM `57.6 GiB` を使用します（空き `48.1 GiB`）。
- **ロスレス DFlash 2 投機的デコード（`tinygrad/llm/dflash2.py`、`tinygrad/llm/dflash2_hotvocab.py`）**：共有メモリ BF16 Tensor-Core FlashAttention（`DFLASH2_ATTN_TC=1`）と wave 整列 split-K（`S=1/2/4/8` に対し `CH=12/6/4/2`、スピル `0`）により、`B=1..8` 全体でエンドツーエンドの draft step レイテンシを `12.9%` 〜 `34.7%` 削減。厳密な GPU 棄却サンプリング（`DFLASH2_REJECT=1`）、起動時キャリブレーションによる適応型 `{2, 4, 8}` 検証深さ（`DFLASH2_ADAPTIVE=1`）、および MIT ライセンスの 64K ホット語彙ドラフトヘッドを同梱しています（`DFLASH_HOTVOCAB=1`；ターゲットモデルは常に全 200,058 語彙を検証）。
- **スロット間プレフィックスキャッシュとチャンク化 Prefill インターリーブ（`tinygrad/llm/serve.py`）**：フルアテンション FP8 KV、アクティブウィンドウ SWA リングバッファ、ドラフター状態をスロット間で保存・復元し（`--prefix_cache_gb`）、新規の長いプロンプトに対する prefill を `2,048` トークン単位のチャンクに分割して decode ステップ間へ挿入することで（`SERVE_INTERLEAVE_PREFILL=1`）、数秒規模の decode 停止を防ぎます。

## NVIDIA DGX Spark (GB10) ベンチマーク

### 測定条件

- **ハードウェア**：単一 NVIDIA DGX Spark（GB10 `sm_121a`、128 GiB ユニファイド LPDDR5X、273 GB/s）、熱的安定性のため SM クロックを `1,989 MHz` に固定。
- **ソフトウェア**：Ubuntu 24.04（aarch64）、CUDA Toolkit 13.0、ドライバ `580.178.04`、Python 3.12、`clang` 18。
- **サービング設定**：`max_context=262144`、`kv_cache=fp8`、`temperature=1.0`、公式 `incoai/Inkling-2-Mini-DFlash2` ドラフター、同一の公式重みを使用。
- **比較プロトコル**：排他的交互クリーンホスト計測（`drop_caches`、RAM 上に常駐するサーバーは常に 1 つのみ）、TensorFold v3（`df1a5ab`）との 3 ラウンド中央値比較。

### シングルストリーム（1-Way）

`MAX_BATCH=2`、`PREFIX_CACHE_GB=12.0`、`CUDA_PREFILL_CHUNK=8192` の条件で、`c1dbb81`（FP8 head/アテンションベースライン、`CUDA_BF16X_HEAD=0 CUDA_BF16X_DENSE=0` 相当、3 ラウンド中央値）と `8a5ba2e`（ロスレス 12-bit `bf16x` デフォルト、1 ラウンド排他 GB10 実行）を TensorFold v3（`--parallel 2`、3 ラウンド中央値）と比較した結果です。

| ワークロード | 指標 | tinygrad `8a5ba2e`（`bf16x` デフォルト、1r） | tinygrad `c1dbb81`（FP8 dense/head、3r 中央値） | TensorFold v3（3r 中央値） |
|---|---|---:|---:|---:|
| EN code (`c=384`) | Decode | **77.75 tok/s** | **77.78 tok/s** | 77.04 tok/s |
| EN code (`c=384`) | TTFT | **0.19 s** | **0.18 s** | 0.27 s |
| zh-TW (`c=384`) | Decode | 53.63 tok/s | **58.37 tok/s** | 54.75 tok/s |
| zh-TW (`c=384`) | TTFT | **0.21 s** | **0.20 s** | 0.29 s |
| 52K prompt (`p=51,877`) | Decode | **60.07 tok/s** | **55.67 tok/s** | 52.49 tok/s |
| 52K prompt (`p=51,877`) | Cold prefill | 12.02 s (4,314.8 tok/s) | 10.57 s (4,905.6 tok/s) | **10.31 s (5,029.7 tok/s)** |

### マルチストリーム同時実行（2-Way / 4-Way）

社内の 12 課題コーディング / PR レビュースイート（本リポジトリには非同梱）にてエラー 0 で計測（`c1dbb81`、`3cacbd0`、TensorFold v3 は 3 ラウンド中央値、`8a5ba2e` `bf16x` デフォルトは 1 ラウンド排他 GB10 実行）：

| 同時実行数 | 設定 | 指標 | tinygrad | TensorFold v3 | 差分 |
|---|---|---|---:|---:|---:|
| **2-way**（`bf16x` デフォルト） | `8a5ba2e`（`B=2`、12 GiB キャッシュ、`chunk=8192`、ロスレス `bf16x` head+attn、1r）対 TF `PARALLEL=2` | 合計生成スループット（実時間） | **85.9 tok/s** | 81.5 tok/s | **+5.4%** |
| | | ストリームあたり decode | **49.5 tok/s** | 47.2 tok/s | +4.9% |
| | | Prefill | **3,362.1 tok/s** | 2,653.9 tok/s | +26.7% |
| | | キャッシュヒット率 | **79%** | 77% | +2 pp |
| | | 平均レイテンシ | **48.3 s** | 53.3 s | **-9.4%** |
| **2-way**（FP8 ベースライン） | `c1dbb81`（`B=2`、12 GiB キャッシュ、`chunk=8192`、インターリーブ `2048`、3r 中央値）対 TF `PARALLEL=2` | 合計生成スループット（実時間） | **89.9 tok/s** | 81.5 tok/s | **+10.3%** |
| | | ストリームあたり decode | **51.0 tok/s** | 47.2 tok/s | +8.1% |
| | | Prefill | **3,513.7 tok/s** | 2,653.9 tok/s | +32.4% |
| | | キャッシュヒット率 | **79%** | 77% | +2 pp |
| | | 平均レイテンシ | **46.2 s** | 53.3 s | -13.3% |
| **4-way**（`bf16x` デフォルト） | `8a5ba2e`（`B=4`、12 GiB キャッシュ、`chunk=8192`、ロスレス `bf16x` head+attn、1r）対 TF `PARALLEL=4` | 合計生成スループット（実時間） | **104.9 tok/s** | 101.5 tok/s | **+3.3%** |
| | | ストリームあたり decode | 31.5 tok/s | **32.4 tok/s** | -2.8% |
| | | Prefill | **3,256.1 tok/s** | 2,208.0 tok/s | **+47.5%** |
| | | キャッシュヒット率 | 78% | — | — |
| | | 平均レイテンシ | 75.7 s | **72.4 s** | +4.6% |
| **4-way**（FP8 ベースライン） | `3cacbd0`（`B=4`、4 GiB キャッシュ、`chunk=2048`、3r 中央値）対 TF `PARALLEL=4` | 合計生成スループット（実時間） | **114.3 tok/s** | 101.5 tok/s | **+12.6%** |
| | | ストリームあたり decode | **34.5 tok/s** | 32.4 tok/s | +6.5% |
| | | Prefill | **3,325.2 tok/s** | 2,208.0 tok/s | +50.6% |
| | | 平均レイテンシ | **65.7 s** | 72.4 s | -9.3% |

注：4-way FP8 ベースライン中央値はコミット `3cacbd0` での計測値です（`chunk=8192`、`PREFILL_BF16_RES`、`VER_ATTN_FP8_CPASYNC`、インターリーブ prefill、`bf16x` 更新以前）。

### 8-Way 同時実行とカーネル更新（`166777c`）

決定的ペア A/B 計測（`166777c` 新カーネル ON 対 OFF、`temperature=0.0`、ロスレス `bf16x` デフォルト、`max_context=131072`）：

| コンテキスト & バッチ | Draft step（`ms`、OFF -> ON） | Total step（`ms`、OFF -> ON） | 合計スループット（`tok/s`、OFF -> ON） |
|---|---:|---:|---:|
| `4K, B=1` | `3.94 -> 3.43` (`-12.9%`) | `54.43 -> 53.92` (`-0.9%`) | `75.7 -> 73.4` |
| `4K, B=2` | `4.62 -> 3.73` (`-19.3%`) | `73.09 -> 72.33` (`-1.0%`) | `133.0 -> 134.9` |
| `4K, B=4` | `5.85 -> 4.32` (`-26.2%`) | `99.48 -> 97.37` (`-2.1%`) | `177.3 -> 196.0` |
| `4K, B=8` | `9.42 -> 6.15` (`-34.7%`) | `136.25 -> 127.83` (`-6.2%`) | `254.0 -> 292.3` |
| `32K, B=1` | `3.99 -> 3.44` (`-13.8%`) | `59.80 -> 58.48` (`-2.2%`) | `104.3 -> 106.7` |
| `32K, B=2` | `4.59 -> 3.76` (`-18.1%`) | `79.42 -> 78.65` (`-1.0%`) | `131.5 -> 132.7` |
| `32K, B=4` | `5.88 -> 4.30` (`-26.9%`) | `107.98 -> 106.34` (`-1.5%`) | `154.8 -> 157.2` |
| `32K, B=8` | `9.41 -> 6.38` (`-32.2%`) | `156.82 -> 157.24` (`+0.3%`) | `207.4 -> 201.2` |

注：`32K` `B=1/2/4` は 25 ステップ全体でトークン SHA が完全一致しました。合計 `tok/s` はステップレイテンシとステップあたりのドラフト受理数の双方を反映しています。

- **Prefill（`166777c` 対 `8a5ba2e`、`bf16x` デフォルト）**：`4K` `5,371.3 tok/s`（`+1.06%`）、`8K` `5,216.3 tok/s`（`+0.43%`）、`32K` `4,715.4 tok/s`（`+0.33%`）、`60K` `4,272.7 tok/s`（`+0.18%`）。
- **Live HTTP 8 並列対 4 並列（`MAX_BATCH=8`、`MAX_CONTEXT=131072`、`PREFIX_CACHE_GB=12.0`、8 コーディングプロンプト × 256 生成トークン = 2,048 トークン）**：`concurrency=4` は `16.98 s`（`120.6 tok/s`、`3.213` accept/step）で完了したのに対し、`concurrency=8` は **`11.41 s`**（実時間 **`-32.8%`**、**`179.5 tok/s`**、スループット **`+48.8%`**、`3.238` accept/step、エラー `0`）でした。

### 正確性と品質

- **ビット完全一致検証**：`bf16x` LM head のラウンドトリップでビット差分 `0/460,933,632`（`711.69 MB`、`25,526` raw タイル）。Base および `--lora` の双方で `B=1..8` における DFlash 2 グリーディデコード（`T=0`）が `32/32` ビット完全一致（`166777c`・`131K` コンテキストで `15/15` ストリームが ON 対 OFF・単独 `B=1` 対照ともに `32/32` 一致）。フォールバック BF16 MoE prefill（`CUDA_FP8_WEIGHTS=0`、`chunk=8192`）の完全一致を確認（`95bba61`）。スライディングウィンドウ折り返し（`>1024`）、チャンク化 prefill インターリーブ、スロット間プレフィックス復元も 100% ビット完全一致。全コンパイル済みカーネルで PTX レジスタスピル `0`。
- **Softcapped KL 監査（`cap=30.0`、`T=1.0`、FP32 GEMV / FP16 KV リファレンス比較）**：ターゲット LM head と全 48 アテンション visit を per-row FP8（`c1dbb81`）からロスレス `bf16x`（`8a5ba2e`）へ切り替えた結果、Track A 平均 KL が `en_code` で **-36%**（`0.00475 -> 0.00302`）、`zh_tw` で **-62%**（`0.00397 -> 0.00151`）、`pr_review` で **-40%**（`0.00407 -> 0.00243`）低減しました。
- **コーディング評価（同条件 4 並列対 4 並列のペア 3 回試行 `x3`、各群 261 draws）**：社内の 87 課題コーディングスイート（`medium` 推論強度、`temperature=1.0`、排他 GB10 実行、直接ループバック）において、Base `8a5ba2e`（`bf16x` デフォルト、`MAX_BATCH=4`、`PREFIX_CACHE_GB=12.0`、`concurrency=4`）は TensorFold v3（`parallel=4`、`concurrency=4`）と統計的に同等の品質を達成し（`162/183` 対 `164/183`、61 正例課題のペア差 `-1.09 pp`、95% ブートストラップ CI `[-4.92, +2.73] pp`、両側置換検定 `p = 0.8061`；`verdictMatchRate`・FP・invalid は完全同点）、同条件 4 並列のすべての速度指標で TensorFold v3 を上回りました（合計実時間 `-4.7%`、平均レイテンシ `-4.6%`、合計スループット `+4.6%`、prefill `+23.3%`）。

| 指標（同条件 4 並列 `x3`、261 draws） | tinygrad `8a5ba2e`（`bf16x`、`B=4, conc=4`） | TensorFold v3（`parallel=4, conc=4`） | 差分 |
|---|---:|---:|---:|
| 正例再現率（`hits/183`） | 162/183 (88.52%) | 164/183 (89.62%) | -1.09 pp (`p = 0.8061`) |
| 試行ごとの正例再現率 | `54/61`, `53/61`, `55/61` | `56/61`, `53/61`, `55/61` | 差なし |
| 正例再現率（`pi` 600s タイムアウト除外） | 162/182 (89.01%) | 164/182 (90.11%) | -1.10 pp |
| `mustFindHitRate` | 90.41% | 91.49% | -1.08 pp |
| 偽陽性率（`fps/72`） | **2/72 (2.78%)** | **2/72 (2.78%)** | **0.00 pp**（完全同点） |
| 無効応答（`inv/261`） | **1/261 (0.38%)** *（`pi` タイムアウト 1 件）* | **1/261 (0.38%)** *（`pi` タイムアウト 1 件）* | **0**（完全同点） |
| `verdictMatchRate` | **93.87%** | **93.87%** | **0.00 pp**（完全同点） |
| 合計実時間（261 draws） | **6,247 s** | 6,553 s | **-4.7%** (-306 s) |
| 課題あたり平均レイテンシ | **95.5 s** | 100.1 s | **-4.6%** |
| 合計生成スループット（`gen/wall`） | **114.9 tok/s** *（717,482 tok）* | 109.8 tok/s *（719,463 tok）* | **+4.6%** |
| ストリームあたり decode | **30.9 tok/s** | 29.7 tok/s | **+4.0%** |
| Prefill スループット | **3,163.5 tok/s** | 2,565.6 tok/s | **+23.3%** |
| プレフィックスキャッシュヒット率 | **81.9%** | 77.4% | **+4.5 pp** |

同条件 4 並列 `x3` 実行の全 61 正例課題のうち、`>= 2/3` 差で tinygrad が優位だった課題は 1 件（`holdout-pagination-round-down`：`3/3` 対 `1/3`）、TensorFold が優位だった課題も 1 件（`go-backend-slop-swallow`：`0/3` 対 `2/3`）でした。追加で実施した `8a5ba2e` `B=2`（`conc=2`）の `x3` 実行では、tinygrad は `164/183 (89.62%)`（`53, 56, 55 / 61`）、FP `1/72 (1.39%)`、平均レイテンシ `65.7 s` を記録しました（初回の `x1` `54/61` を含む全 7 試行の合計は `380/427 = 88.99%`）。

- **8 並列 `high` 推論ストレステスト（`166777c`、`MAX_BATCH=8`、`MAX_CONTEXT=131072`、`concurrency=8` での `x3` 実行 2 回・計 522 連続 draws、サーバークラッシュ / OOM `0` 件、総生成トークン数 `2.08M`）**：
  - **Base `bf16x`（`high`、`B=8, conc=8`）**：再現率 `164/183 (89.62%)`、`mustFindHitRate` `91.58%`（計測値最高）、T1 `100%` / T2 `93.52%` / T3 `77.78%`、FP `2/72 (2.78%)`、正例あたり平均ノイズ `0.0219`、持続合計スループット `156.7 tok/s`（`8,552 s` で `1,340,373` トークン生成、`3.23` accept/step）。`high` 推論では `medium` の約 1.9 倍のトークンを生成するうえ、8 並列によりストリームあたり速度が `~21.6 tok/s` に低下するため、`4/261` draws がハーネスの単一試行 600 s タイムアウトに到達しました。運用指針：リクエストごとのタイムアウト制約が厳しい Base 重み + `high` 推論には `MAX_BATCH=2` または `4` を推奨します。`MAX_BATCH=8` は `medium` 推論や LoRA 圧縮ワークロードに最適です。
  - **`bf16x` + `pi-adapted` LoRA（`high`、`B=8, conc=8`）**：再現率 `161/183 (87.98%)`、`mustFindHitRate` `89.70%`、FP `2/72 (2.78%)`、無効 / タイムアウト `0/261`、持続合計スループット `160.7 tok/s`（`4,592 s` / `76.5 min` で `737,810` トークン生成、Base `high` 比で実時間 `-46.3%`、`3.49` accept/step）。

## 前提条件

- NVIDIA DGX Spark（GB10、`sm_121a`）
- CUDA Toolkit 13.0 以上（`nvcc` が `PATH` または `/usr/local/cuda/bin` にあること）
- `clang`（`HCQ_RUNTIME_DEV=CPU:CLANG` で使用）
- Python 3.11 以上
- 約 ~45 GB の空きディスク容量（公式 HF チェックポイント + 変換後 NVFP4 GGUF + DFlash 2 ドラフター）

## クイックスタート

### 1. クローンとインストール

```bash
git clone https://github.com/frankekn/inkling2-dgx-spark-tinygrad.git
cd inkling2-dgx-spark-tinygrad
./setup.sh
```

`setup.sh` は `./.venv` を作成し、`numpy`、`jinja2`、および `frankekn/tinygrad@inkling2-gb10` から `tinygrad` をインストールします。

### 2. 公式チェックポイントのダウンロード（Apache 2.0）

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2
```

### 3. NVFP4 GGUF へのロスレス再パック

[`llama.cpp`](https://github.com/ggml-org/llama.cpp) の変換スクリプトを使用します（`--outtype auto` によりネイティブ NVFP4/MXFP8/BF16/F32 テンソルを再量子化せずに保持します）：

```bash
python3 /path/to/llama.cpp/convert_hf_to_gguf.py \
  ./models/Inkling-2-Mini \
  --outtype auto \
  --outfile ./models/Inkling-2-Mini-NVFP4.gguf
```

### 4. サーバーの起動

対話型 2 並列デフォルト（`MAX_BATCH=2`、`PREFIX_CACHE_GB=12.0`、`CUDA_PREFILL_CHUNK=8192`、`127.0.0.1:8890`）：

```bash
./serve.sh
```

バックグラウンドで起動する場合（専用プロセスグループで起動し、`/health` の応答を待機）：

```bash
./serve.sh start
./serve.sh status
./serve.sh stop
```

4 並列サービング（メモリに余裕を持たせたい場合は `PREFIX_CACHE_GB=4.0` を指定）：

```bash
MAX_BATCH=4 PREFIX_CACHE_GB=12.0 CUDA_PREFILL_CHUNK=8192 ./serve.sh
```

8 並列高スループットサービング（GB10 上で VRAM 約 `~57.6 GiB` 使用、空き約 `~48.1 GiB`；`B=1..8` CUDA Graph のウォームアップに約 `~203 s` かかり、`serve.sh` のデフォルト `WAIT_SECONDS=420` 内に収まります）：

```bash
MAX_BATCH=8 MAX_CONTEXT=131072 PREFIX_CACHE_GB=12.0 ./serve.sh
```

### オプション: エージェント効率化 LoRA（`LORA_DIR`）

デフォルトではベース重みを使用します。実行時オーバーヘッドゼロでエージェントの過剰な探索と冗長な出力を抑えたい場合、[`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)（`51 MiB`、Apache 2.0）のようなアテンション専用 LoRA をロード時に 96 個の BF16 アテンション射影（`q/k/v/o`）へマージできます（NVFP4/MXFP8 MoE エキスパートはそのまま保持、`b92c065`）：

```bash
hf download harness-hub/Inkling-2-Mini-pi-adapted \
  adapter_config.json adapter_model.safetensors \
  --local-dir ./models/Inkling-2-Mini-pi-adapted

LORA_DIR=./models/Inkling-2-Mini-pi-adapted ./serve.sh
```

`b92c065` での計測結果（`MAX_BATCH=2`、公式 DFlash 2 ドラフター、`32/32` グリーディビット完全一致）：

| スイート（`pi` ハーネス） | 推論強度 | 指標 | Base（`c1dbb81`） | + `pi-adapted` LoRA | 差分 |
|---|---|---|---:|---:|---:|
| 社内 87 課題コーディングスイート（`x1`） | `medium` | 正例再現率 / FP / 無効応答 | `52/61`（有効 `52/59`） / `0/24` / `2/87` | **`54/61` (`88.52%`)** / `1/24` / **`0/87`** | +2 正例、無効 0 |
| | | 平均レイテンシ | `63.8 s`（タイムアウト除外 `57.6 s`） | **`41.6 s`** *（TF `110.4 s` 比）* | **-34.8%**（TF 比 -62.3%） |
| | | 合計生成トークン / API 呼び出し数 | `236,939` / `638` | **`169,188`** / **`552`** | **-28.6%** / **-13.5%** |
| | | DFlash 2 受理数（`tok/step`） | `3.30` | **`3.57`** | +8.2% |
| 2 並列 12 課題スイート（`nf-speed2`） | `medium` | 平均レイテンシ / 生成トークン | `46.2 s` / `25,904` | **`36.3 s`** / **`20,813`** | **-21.4%** / **-19.7%** |
| 2 並列 12 課題スイート（`nf-speed2`） | `high` | 平均レイテンシ / 生成トークン | `88.0 s` / `48,742` | **`50.8 s`** / **`28,614`** | **-42.3%** / **-41.3%** |

`166777c` での 8 並列 `high` 推論 `x3` ストレステスト（`bf16x`、`MAX_BATCH=8`、`concurrency=8`）では、`pi-adapted` LoRA を適用することで実時間を `-46.3%` 短縮し（`4,592 s` 対 `8,552 s`）、タイムアウト `0/261`、Base `high` 比の再現率差 `-1.64 pp`（`87.98%` 対 `89.62%`）となりました。

### 5. スモークテスト

```bash
python3 scripts/smoke.py
```

または `curl` で直接問い合わせます：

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

## 設定

### ランチャー（`serve.sh`）

| 変数 | デフォルト | 説明 |
|---|---|---|
| `MODEL` | `./models/Inkling-2-Mini-NVFP4.gguf` | 変換済み NVFP4 GGUF ファイルへのパス |
| `DFLASH2_DIR` | `./models/Inkling-2-Mini-DFlash2` | DFlash 2 ドラフター HF ディレクトリ（`""` で投機的デコードを無効化） |
| `EAGLE_DIR` | *（空）* | オプションの TinyEagle ドラフターディレクトリ（`DFLASH2_DIR` を上書き） |
| `LORA_DIR` | *（空）* | ロード時にマージするオプションの PEFT/vLLM アテンション LoRA ディレクトリまたは safetensors |
| `HOST` / `PORT` | `127.0.0.1` / `8890` | HTTP バインドホストおよびポート |
| `MODEL_ALIAS` | `Inkling-2-Mini` | `/v1/models` で公開するモデル ID |
| `MAX_CONTEXT` | `262144` | スロットあたりのコンテキスト長（`MAX_BATCH=8` 時は `131072` を使用） |
| `MAX_BATCH` | `2` | 最大同時デコードスロット数（`1..8`） |
| `KV_CACHE` | `fp8` | フルアテンション KV 精度（`fp8` または `fp16`） |
| `PREFIX_CACHE_GB` | `12.0` | プレフィックスチェックポイントプールサイズ（GiB、`0` で無効化） |
| `CUDA_PREFILL_CHUNK` | `8192` | Prefill チャンクサイズ（トークン数） |

### エンジン機能フラグ

| 変数 | デフォルト | 説明 |
|---|---|---|
| `CUDA_BF16X_HEAD` | `1` | ロスレス 12-bit `bf16x` ターゲット LM head（`0` で per-row FP8 へフォールバック） |
| `CUDA_BF16X_DENSE` | `1` | ロスレス 12-bit `bf16x` アテンション射影 `q/k/v/o/gate/rel`（`0` で最大 prefill/decode スループット向けの per-row FP8 へ戻す） |
| `PREFILL_BF16_RES` | `1` | BF16 prefill 残差ストリームおよび融合 prefill グルーカーネル（`B=1`、`T >= 128`） |
| `VER_ATTN_FP8_CPASYNC` | `1` | 1 ステージ生 FP8 `cp.async.cg` グローバル検証アテンションカーネル（`4–5 CTAs/SM`、スピル `0`） |
| `VER_ATTN_S_B8` | `3` | `B=8` FP8 グローバル検証アテンションの split-K 係数（`192` CTAs = 4 フル SM121 wave） |
| `MOE_FP8_TM16` | `1` | 小バッチ `M <= 16` 向け `TILE_M=16` FP8 MoE grouped TC カーネル（`0` で `TILE_M=64` へ戻す） |
| `DFLASH2_ATTN_TC` | `1` | DFlash 2 ドラフター向け共有メモリ BF16 Tensor-Core FlashAttention + wave 整列 split-K（`0` でスカラーリングアテンションへ戻す） |
| `SERVE_INTERLEAVE_PREFILL` | `1` | 長い新規 prefill をチャンク分割してアクティブな decode ステップ間へインターリーブ実行 |
| `SERVE_INTERLEAVE_CHUNK` | `2048` | インターリーブ prefill 1 スライスあたりのトークン数（1 スライス約 `~0.4 s`） |
| `SERVE_INTERLEAVE_DECODE_STEPS` | `1` | インターリーブ prefill チャンク間に実行するアクティブ decode ステップ数 |
| `DFLASH_HOTVOCAB` | `1` | DFlash 2 のドラフト候補を 64K ホット語彙に限定（ターゲットは常に全 200,058 語彙を検証） |
| `DFLASH2_ADAPTIVE` | `1` | キャリブレーション済みのバッチ別ステップレイテンシに基づき検証深さ `{2, 4, 8}` を動的選択 |
| `DFLASH2_REJECT` | `1` | `temperature > 0` でのロスレス投機的デコードを実現する厳密 GPU 棄却サンプリング |
| `DFLASH2_BV` | `0` | オプションの全語彙 Block Verification（Sun et al., ICLR 2025） |
| `SPEC_LOOKUP` | `0` | オプションのロスレスハイブリッド prompt-lookup ドラフター |

## 既知の制限事項

- **対象ハードウェア**：NVIDIA GB10（`sm_121a`）ユニファイドメモリ専用に最適化されています。
- **長いプロンプトのコールド prefill**：ロスレス `bf16x` デフォルト時の 52K コールド prefill は `12.02 s`（`4,314.8 tok/s`、`CUDA_BF16X_DENSE=0` 時は `10.57 s`）で、TensorFold v3 の `10.31 s`（`5,029.7 tok/s`）よりやや長くなります。
- **インターリーブ prefill のチャンク中断**：複数ストリームが時間差で到着する際、`SERVE_INTERLEAVE_PREFILL=1` によりチャンクごとの decode 中断を約 `~0.4 s`（`2,048` トークン単位）に抑え、プロンプト全体での長時間ブロックを回避します。
- **起動ウォームアップ**：`bf16x` 重みのパック、CUDA Graph キャプチャ、投機的ステップレイテンシのキャリブレーションに、`MAX_BATCH=2` で約 `~100 s`、`MAX_BATCH=8` で約 `~203 s` かかります（`serve.sh` のデフォルト `WAIT_SECONDS=420` 範囲内）。

## クレジットとライセンス

- **本リポジトリ**：[MIT License](LICENSE)。
- **[`tinygrad`](https://github.com/tinygrad/tinygrad)** および **[`frankekn/tinygrad@inkling2-gb10`](https://github.com/frankekn/tinygrad/tree/inkling2-gb10)**：MIT License。
- **12-bit `bf16x` ロスレスタイル形式**：Andy Shu 氏による `pico` に準拠（MIT License, Copyright (c) 2026 Andy Shu）。
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**：Apache License 2.0（Thinking Machines Lab, Inc.）。
- **[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** / **[`z-lab/dflash`](https://github.com/z-lab/dflash)**：Apache License 2.0。
- **オプションのエージェント効率化 LoRA（[`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)）**：Apache License 2.0。
- **64K ホット語彙トークンリスト**：[`knapcio/Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark)（`inkling2-mini-hot-r2.json`、MIT License, Copyright (c) 2026 Zbigniew Majewski）由来、FR-Spec（Zhao et al., 2025）に準拠。
- **Block Verification オプション（`DFLASH2_BV=1`）**：Sun et al., ICLR 2025 に基づく実装。
