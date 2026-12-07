# Qwen4-35B-A3B PHOTON Inference Engine

![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20(Active%203B)-blue)
![Hardware](https://img.shields.io/badge/Target-8%20GiB%20VRAM%20%2F%2032%20GB%20RAM-green)
![Backend](https://img.shields.io/badge/Backend-ROCm%20HIPRTC%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-orange)
![Compression](https://img.shields.io/badge/Method-Fujitsu%20Kozuchi%20PHOTON-purple)

**`Qwen/Qwen4-35B-A3B`**（総パラメータ 35B / 活性 3B、40層ハイブリッド構造）に対して、富士通の階層型アーキテクチャ **Fujitsu Kozuchi PHOTON** を**重み非破壊・再学習なし**で推論時適用する高速・省メモリ推論エンジンです。

Windows 11 + AMD Radeon 780M（`gfx1103` / 8 GiB VRAM 統合 GPU 環境）での実用稼働を想定し、**58 種の HIPRTC カーネル**・**C99 ネイティブディスパッチャ**・**32GB DRAM ストリーミングロード**・**NVMe SSD PLE オフロード**・**MTP 投機的デコード**を統合しています。

> [!NOTE]
> 理論背景・富士通の一次情報・詳細な技術解説は [**PHOTON 技術レポート (`photon_technical_report.md`)**](./photon_technical_report.md) にまとめています。

---

## ハイライト（8 GiB VRAM 実機計測）

| 指標 | 成果（コミット `1393126` 検証済み） | 比較・補足 |
| :--- | :--- | :--- |
| **4K〜8K 長文デコード速度** | **`16.41〜18.35 tok/s`** | 従来 Full-KV（`4.62〜7.10 tok/s`）比 **2.31x〜3.97x** |
| **KV キャッシュ削減率** | **Read 量 `80.7〜93.6%` 削減** | 容量 **5.18x〜15.55x** 圧縮（8K 時 `161.2 → 26.5 MiB`） |
| **長文固有事実検索 (Needle)** | **`4/4` 全項目正答**（`18.08 tok/s`） | Hard-Anchor + NoPE 192D + Leaf 展開で `0/4 → 4/4`（`Full-KV` 比 1.66x 高速） |
| **4K MTP 投機的デコード** | **`L=3,991` で OOM 解消完走**（`16.17 tok/s`） | パッチ前の HIP OOM を解消（短文 JSON 最大 **`28.02 tok/s`**, `exact=True`） |

<details>
<summary>本エンジンの技術的な特長（クリックで展開）</summary>

- **10 層のみを非破壊 PHOTON 化**: 全 40 層のうち $O(1)$ メモリの **30 層 Gated DeltaNet** は無改変で維持し、KV が線形増大する **10 層 Qwen4MoeTextAttention** のみを Modern Hopfield 階層 KV キャッシュへ置換。
- **Needle 精度と省メモリの両立**: ブロック内の特異トークン 1 個を生保持する **Hard-Anchor Atom**、位置位相の影響を受けない **NoPE 192 次元ルーティング**、必要ブロックだけを展開する **Leaf 展開**により、KV 読み込みを 87.2% 削減したまま長文検索 `4/4` 正答を達成。
- **8 GiB VRAM OOM を防ぐ MTP 設計**: `prefill_chunk_size=256` によるチャンク分割に加え、`Qwen4MTPHead` プリフィルを **Zero-Expand GQA Tiled BMM** 化し、ROCm Math SDPA の一時メモリ展開による OOM を解消。
- **RDNA3 特化ランタイム**: 58 種の `hiprtc` JIT カーネル（`sudot4` INT8/Q3/Q4 GEMV、融合 GDN / HyperConnections / Shared Expert、PHOTON L2 ルーター）を C99 DLL（`qwen4_hip_dispatch.c`）から最小オーバーヘッドで連続実行（`C vs Python max_err=0.00000`）。

</details>

---

## 目次

- [クイックスタート](#クイックスタート)
- [実測ベンチマーク](#実測ベンチマーク)
- [アーキテクチャ図解](#アーキテクチャ図解)
- [Transformer の PHOTON 変換](#transformer-の-photon-変換)
- [リポジトリ構成](#リポジトリ構成)
- [CLI オプション](#cli-オプション)
- [参考文献](#参考文献)

---

## クイックスタート

### 動作要件

- **Python**: 3.10+
- **PyTorch**: AMD ROCm / NVIDIA CUDA / Apple MPS / CPU
- **ライブラリ**: `transformers >= 5.26.0`（`Qwen4MoeForConditionalGeneration` 対応版）、`safetensors`
- **ROCm Windows 高速化時（任意）**: ROCm ランタイム同梱の `hiprtc*.dll` / `amdhip64*.dll`、C99 ディスパッチャをビルドする場合は Visual Studio 2022 `cl.exe`

### 1. 動作確認（モデルダウンロード不要・ミニ Qwen4）

```bash
python qwen4_35b_photon_engine_v2.py --self_test_mini_qwen4 --low_ram_32gb
```

### 2. 長文・検索精度重視ベンチマーク（PHOTON Leaf 展開）

```bash
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B \
  --mode benchmark \
  --low_ram_32gb --hip_turbo --moe_q3 --dense_q4 \
  --prefill_chunk_size 256 \
  --open_to_leaf --open_leaf_blocks 12 --open_l2_ratio 0.35 --photon_beta 12.0 \
  --max_new_tokens 128
```

### 3. 対話モード（Chat REPL ＋ MTP 投機的デコード）

```bash
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B \
  --mode chat \
  --low_ram_32gb --hip_turbo --moe_q3 --dense_q4 \
  --speculative --use_mtp \
  --prefill_chunk_size 256
```

> [!TIP]
> **用途別のモード選択ガイド**
> - **短文チャット・定型出力・コード補完の最速化**: `--speculative --use_mtp`（圧縮専用モード、`c_disp=True` で最大 `28 tok/s`）
> - **長文内の固有名詞・数値検索 (Needle) 重視**: `--open_to_leaf --open_leaf_blocks 12 --open_l2_ratio 0.35`（Read 削減 87.2% かつ `4/4` 正答、`18.08 tok/s`）

---

## 実測ベンチマーク

測定環境: Windows 11 WDDM / AMD Radeon 780M（`gfx1103`, 8 GiB VRAM 統合 GPU）/ 32 GB RAM / `Qwen4-35B-A3B` Stage 4A 構成。

### 実験 1: Attention カーネル単体スケーリング（10 Attention 層相当）

| コンテキスト長 | Full-KV 容量 | PHOTON 容量（圧縮比） | KV Read 削減率 | Full → PHOTON（10L） | 速度比 | Needle Cos |
| ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 512 | 10.00 MiB | 2.85 MiB (`3.51x`) | 78.52% | `7.83 → 3.09 ms` | **2.53x** | 0.98880 |
| 1,024 | 20.00 MiB | 4.41 MiB (`4.53x`) | 86.52% | `13.01 → 3.10 ms` | **4.20x** | 0.99232 |
| 2,048 | 40.00 MiB | 7.54 MiB (`5.31x`) | 90.53% | `19.89 → 3.35 ms` | **5.93x** | 0.99567 |
| 4,096 | 80.00 MiB | 13.79 MiB (`5.80x`) | 92.53% | `36.41 → 5.74 ms` | **6.35x** | 0.99623 |
| 8,192 | 160.00 MiB | 26.29 MiB (`6.09x`) | 93.53% | `70.38 → 10.91 ms` | **6.45x** | 0.99777 |
| 16,384 | 320.00 MiB | 51.29 MiB (`6.24x`) | **94.03%** | `144.38 → 21.60 ms` | **6.68x** | **0.99766** |

### 実験 2: 実モデル長文スケーリング & 4K `PHOTON+MTP1` 完走検証

| 条件 | Full-KV（Exact） | PHOTON（パッチ適用後） | Read 削減・補足 |
| :--- | :--- | :--- | :--- |
| `L=512` (STD) | `20.07 tok/s` (`7,983.9 MiB`) | **`21.49 tok/s`** (`7,972.6 MiB`) | Read 削減 `80.70%` (`5.18x`) |
| `L=2,048` (STD) | `15.30 tok/s` (`8,018.7 MiB`) | **`18.84 tok/s`** (`7,977.4 MiB`) | Read 削減 `90.76%` (`10.83x`) |
| `L=4,096` (STD) | `4.62 tok/s` (`8,069.4 MiB`) | **`18.35 tok/s`（3.97x）** (`7,988.7 MiB`) | Read 削減 **`92.62%`** (`13.55x`) |
| `L=8,192` (STD) | `7.10 tok/s` (`8,158.0 MiB`) | **`16.41 tok/s`（2.31x）** (`7,996.5 MiB`) | Read 削減 **`93.57%`** (`15.55x`) |
| `L=3,991` **PHOTON+MTP1** | — | **`16.17 tok/s`**（OOM 解消・完走） | `acc=63.2%`, `avg=1.62`, Read `5.98 MiB`（`92.45%` 削減） |
| 5問 MTP 一致 (`bench_stage3_mtp`) | — | **全 5 問 `exact=True`** | JP / Code / Math / JSON / LongJP（JSON **`28.02 tok/s`**, `acc=100.0%`） |

### 実験 3: 長文記憶・検索品質比較（Needle `3,732 tok` / Summary `3,696 tok`）

| モード | パッチ前 Needle Q2 | パッチ後 Needle Q2 (`max_new=220`) | Summary Q1 速度・Read 削減 |
| :--- | :---: | :--- | :--- |
| `Full-KV Exact` | `3/4` | `4/4`（`10.87 tok/s`, Read `74.96 MiB`） | `10.04 tok/s`, Read `73.73 MiB` |
| `PHOTON（圧縮専用）` | `0/4` | `0/4`（`18.36 tok/s`, Read 削減 `92.6%`） | **`18.74 tok/s`**, Read 削減 `92.5%` |
| **`PHOTON（Leaf展開）`** | `0/4` (`open_l2=0.25, leaf=8`) | **`4/4` 全項目正答**（**`18.08 tok/s`**, Read `9.71 MiB`） | `8.16 tok/s`, Read 削減 **`87.2%`** (`open_l2=0.35, leaf=12`) |

<details>
<summary>カーネル・数値一致・単体テスト詳細（全項目パス）</summary>

- **HIP カーネル & C99 ディスパッチ (`qwen4_hip_kernels.py`)**:
  - `[gdn_recur_norm]`: `out_err=0.00391`（パッチ前の `5.78` を解消）
  - `[attn_photon_40st]`: `max_err=0.00049`（`Exact & L2->L1->Exact+Flush`）
  - `[C99 dispatch]`: `C vs Python max_err=0.00000`（`T=1/2`）
- **MTP Zero-Expand GQA Tiled BMM 対 SDPA 数値一致**: `max_err=0.003906`, `cos=0.999990`（`q_len=256, past_len=512`）

</details>

---

## アーキテクチャ図解

### 1. 全体システム構成（Hybrid 40 層 × Dual-Pool メモリ階層）

40 層のうち線形再帰層（30 層）を無改変のまま維持し、残る Attention 層（10 層）のみを階層 KV 化して C99 + HIPRTC ランタイムで駆動します。

```mermaid
flowchart TB
    subgraph INPUT["1. 入力・前処理"]
        Prompt["長文プロンプト / Chunked Prefill 256 tok"]
        PLE["20.5B N-gram PLE / NVMe SSD mmap + L1 LRU"]
    end

    subgraph DECODER["2. Qwen4-35B-A3B 40層ハイブリッドデコーダ"]
        GDN["30層 Gated DeltaNet / O1状態・無改変維持"]
        PHOTON["10層 Qwen4MoeTextAttention / PHOTON 階層 KV 置換"]
        MOE["256 Expert MoE Active 8+1 & 4-stream HC"]
        GDN --> MOE
        PHOTON --> MOE
    end

    subgraph DECODE["3. 出力・投機的デコード"]
        MTP["MTP Head / Zero-Expand GQA Tiled BMM + Rollback"]
        OUT["ストリーミング出力 / 最大 28.02 tok/s"]
        MTP --> OUT
    end

    subgraph RUNTIME["4. 実行ランタイム / ROCm・CUDA・CPU"]
        C99["qwen4_hip_dispatch.c / C99 DLL ディスパッチャ"]
        HIP["qwen4_hip_kernels.py / 58種 HIPRTC + sudot4"]
        VRAM["VRAM Pool 8 GiB / 活性層・KV・融合バッファ"]
        ZCRAM["Zero-Copy Host RAM / MoE Q3・INT4 重み"]
        C99 --> HIP
        HIP --> VRAM
        HIP --> ZCRAM
    end

    Prompt --> GDN
    Prompt --> PHOTON
    PLE --> GDN
    PLE --> PHOTON
    MOE --> MTP
    DECODER -. "ネイティブ発火" .-> C99

    classDef inCls fill:#e8f1ff,stroke:#3b82f6,color:#0f172a
    classDef gdnCls fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef phCls fill:#ecfdf5,stroke:#10b981,color:#064e3b
    classDef rtCls fill:#fff7ed,stroke:#f97316,color:#431407
    classDef outCls fill:#f5f3ff,stroke:#8b5cf6,color:#2e1065

    class Prompt,PLE inCls
    class GDN,MOE gdnCls
    class PHOTON phCls
    class C99,HIP,VRAM,ZCRAM rtCls
    class MTP,OUT outCls
```

### 2. PHOTON 階層型 KV キャッシュ & Top-Down ルーティング

直近トークン（Sink 8 + Recent 64）は非圧縮のまま保持し、窓外は **Hard-Anchor 1 個＋要約 1 個**へ圧縮して L1/L2 階層に格納します。読み出し時は **NoPE 192 次元**で上位グループのみを辿り、未展開 L2 と展開ブロックを**単一 Softmax** へ合流させます。

```mermaid
flowchart TB
    TOK["過去トークン列 (K, V)"] --> EXACT["Exact 領域 / Sink 8 + Recent 64 tok (非圧縮)"]
    TOK --> BLK["窓外ブロック / 16 tok 単位で圧縮"]

    subgraph COMP["Needle-Aware Hopfield 圧縮 (16 -> 2 Atoms)"]
        BLK --> HA["Hard-Anchor Atom 1個 / 特異トークンを生保持"]
        BLK --> MH["Summary Atom 1個 / 残余トークンを重み付き集約"]
    end

    HA --> L1["L1 ブロック階層 (16 tok 単位)"]
    MH --> L1
    L1 --> L2["L2 粗粒度階層 (4ブロック = 64 tok 単位)"]

    Q["デコード Query (T=1)"] --> NOPE["NoPE 192次元抽出 / RoPE位相打ち消し回避"]
    NOPE --> R2["Top-Down L2 ルーター (上位 open_l2_ratio=0.35)"]

    R2 -- "非選択グループ" --> SM["単一 Softmax 一括読み取り (Single Softmax Readout)"]
    R2 -- "選択グループ" --> R1["L1 選別 & Leaf 展開 (最大 open_leaf_blocks=12)"]

    L2 -. "粗粒度サマリ" .-> R2
    EXACT --> SM
    R1 --> SM
    SM --> ATTN["Attention 出力 / Needle 4/4 正答・KV Read 87.2〜93.6% 削減"]

    classDef exCls fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef cmpCls fill:#fef3c7,stroke:#d97706,color:#451a03
    classDef rtCls fill:#ecfdf5,stroke:#10b981,color:#064e3b
    classDef outCls fill:#f5f3ff,stroke:#8b5cf6,color:#2e1065

    class TOK,EXACT exCls
    class BLK,HA,MH,L1,L2 cmpCls
    class Q,NOPE,R2,R1 rtCls
    class SM,ATTN outCls
```

### 3. 8 GiB VRAM 環境における Full-KV vs PHOTON のメモリ挙動

```mermaid
flowchart TB
    subgraph FULL["従来 Full-KV (4K〜8K 長文)"]
        F1["KV容量: 81.2〜161.2 MiB / 毎トークン全スキャン"] --> F2["8 GiB VRAM 上限超過 / WDDM 共有メモリへスピル"]
        F2 --> F3["速度急落: 4.62〜7.10 tok/s"]
    end

    subgraph PH["PHOTON 階層 KV (4K〜8K 長文 / パッチ後)"]
        P1["HierKV: 14.0〜26.5 MiB / Read 6.0〜10.4 MiB"] --> P2["8 GiB VRAM 枠内に収容 / スピル回避 & 4K MTP 完走"]
        P2 --> P3["高速維持: 16.41〜18.35 tok/s (2.31x〜3.97x)"]
    end

    classDef badCls fill:#fee2e2,stroke:#ef4444,color:#7f1d1d
    classDef goodCls fill:#dcfce7,stroke:#16a34a,color:#14532d

    class F1,F2,F3 badCls
    class P1,P2,P3 goodCls
```

---

## Transformer の PHOTON 変換

**学習済みモデルの重みを 1 ビットも改変・再学習せず**、Attention 層の KV 管理だけを差し替えて少量データで逆温度 $\beta_l$ をキャリブレーションすることで PHOTON 化できます。

```mermaid
flowchart LR
    S1["Step 1: 対象10層を抽出 / 重み無改変"] --> S2["Step 2: 階層 KV のみ置換"]
    S2 --> S3["Step 3: 逆温度 beta_l を較正 / photon_calib.json"]
    S3 --> S4["Step 4: PHOTON 高速推論 / --load_calib"]

    classDef stCls fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef goCls fill:#ecfdf5,stroke:#10b981,color:#064e3b

    class S1,S2,S3 stCls
    class S4 goCls
```

1. **Step 1 — 対象 Attention 層の特定**: `Qwen4-35B-A3B` では 30 層の Gated DeltaNet・MoE・HyperConnections・PLE・Vision 層を改変せず、**10 層の `Qwen4MoeTextAttention` のみ**を抽出します。
2. **Step 2 — 階層 KV 置換**: `convert_qwen4_to_photon(model, cfg)` が `q_proj`/`k_proj`/`v_proj`/`o_proj` の重みを保持したまま `forward` を階層キャッシュ読み出しへ差し替えます。
3. **Step 3 — 少量キャリブレーション**: `calibrate_qwen4_photon(...)` で Full-KV Exact 出力との誤差が最小になるよう各層の Hopfield 逆温度 $\beta_l$ を自動最適化し、`photon_calib.json` へ保存します。
4. **Step 4 — 変換設定での推論**: `--load_calib photon_calib.json` を指定して推論エンジンを起動します。

```bash
# 1. キャリブレーション実行（重み無改変のまま各層の beta_l を最適化）
python qwen4_35b_photon_converter.py \
  --model Qwen/Qwen4-35B-A3B --dtype bfloat16 --calibrate --save_calib photon_calib.json

# 2. 保存した設定を主力エンジンへ読み込んで推論
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B --load_calib photon_calib.json \
  --mode chat --low_ram_32gb --hip_turbo --moe_q3 --dense_q4 --open_to_leaf --prefill_chunk_size 256
```

<details>
<summary>他の Transformer モデル（Qwen / Llama / Gemma 等）へ応用する際の調整ポイント</summary>

| 確認・調整項目 | `Qwen4-35B-A3B` での値 | 他モデルへ応用する際の実装指針 |
| :--- | :--- | :--- |
| **対象 Attention クラス** | `Qwen4MoeTextAttention`（40層中10層） | 標準 Decoder Attention（`LlamaAttention`, `Qwen2Attention`, `GemmaAttention` 等）を検出し、Linear Attention / Vision 層は除外する |
| **GQA ヘッド構成** | `Q=16`, `KV=2`, `head_dim=256` | `num_attention_heads`, `num_key_value_heads`, `head_dim` を `config.json` から取得し、GQA グループ比率を一致させる |
| **RoPE / NoPE 次元範囲** | `partial_rotary_factor=0.25`（先頭 64D が RoPE、残り 192D が NoPE） | 部分 RoPE モデルは NoPE 次元ルーティングが有効。全次元 RoPE モデル（Llama 等）は `--no_nope_routing` 相当、または Pre-RoPE キーでルーティングする |
| **キャッシュ結合・リセット** | `DynamicCache` バイパス＋リングバッファ | プリフィル（`q_len > 1`）とデコード（`q_len == 1`）を分離し、新規会話時に階層キャッシュを確実に初期化する |

</details>

---

## リポジトリ構成

| ファイル | 行数 | 役割 |
| :--- | ---: | :--- |
| [`qwen4_35b_photon_engine_v2.py`](./qwen4_35b_photon_engine_v2.py) | 5,431 | **主力統合推論エンジン（v3）**。Group-First INT4 / Q3 MoE、PHOTON 階層 KV、32GB ストリーミングロード、SSD PLE、MTP 投機的デコード、ベンチマーク＆対話 CLI |
| [`qwen4_hip_kernels.py`](./qwen4_hip_kernels.py) | 10,788 | **AMD ROCm 向け 58 種 HIPRTC JIT カーネル群**。`sudot4` INT8/Q3/Q4 GEMV、融合 GDN / HC / SE、PHOTON L2 ルーター、Dual-Pool Zero-Copy ランタイム |
| [`qwen4_hip_dispatch.c`](./qwen4_hip_dispatch.c) | 747 | **C99 ネイティブ HIP ディスパッチャ**（`T=1` デコード / `T=2` MTP 検証）。VS2022 `cl.exe` でフリースタンディング DLL 化 |
| [`apply_photon_needle_patch.py`](./apply_photon_needle_patch.py) | 779 | Needle 精度改善（Hard-Anchor + NoPE + `beta=12.0`）および 4K チャンクプリフィル MTP OOM 対策パッチ（コミット `1393126` にて本体へ反映・検証済み） |
| [`qwen4_35b_photon_converter.py`](./qwen4_35b_photon_converter.py) | 643 | 10 層 Attention 向け Hopfield 逆温度 $\beta_l$ 自動キャリブレーション＆変換スクリプト（CUDA / MPS / CPU 対応） |
| [`qwen4_35b_photon_engine.py`](./qwen4_35b_photon_engine.py) | 751 | 軽量版 PHOTON 推論エンジン（`DynamicCache` バイパス + `--offload_ple_cpu` + カスタムループ） |
| [`photon_technical_report.md`](./photon_technical_report.md) | 245 | PHOTON の理論背景・富士通公式発表（一次情報）・変換手順・検証結果の技術リファレンス |

---

## CLI オプション

主力エンジン [`qwen4_35b_photon_engine_v2.py`](./qwen4_35b_photon_engine_v2.py) の主なオプションです。

### 基本・メモリ最適化

| オプション | デフォルト | 説明 |
| :--- | :---: | :--- |
| `--low_ram_32gb` | `False` | 32GB DRAM 向けゼロ OOM ストリーミングロード＋PLE SSD オフロードを有効化 |
| `--prefill_chunk_size` | `256` | 長文プリフィル時のチャンク分割サイズ（4K〜8K での HIP OOM 回避、`0` で無効） |

### 高速化・量子化・投機的デコード

| オプション | デフォルト | 説明 |
| :--- | :---: | :--- |
| `--hip_turbo` / `--no_hip_turbo` | 自動 | AMD ROCm カスタム HIPRTC カーネル群・Dual-Pool ランタイムの使用切替 |
| `--moe_q3` / `--dense_q4` | `False` | MoE の Q3_G128_ASYM 量子化・Dense 層の Q4_G32_ASYM 量子化を有効化 |
| `--speculative` / `--use_mtp` | `False` | 投機的デコードおよび MTP（Multi-Token Prediction）ヘッドを有効化 |

### PHOTON 階層圧縮・Needle 検索チューニング

| オプション | デフォルト | 説明 |
| :--- | :---: | :--- |
| `--open_to_leaf` | `False` | 選択ブロックの Leaf 展開を有効化（長文詳細再現・Needle 検索 `4/4` 正答向け） |
| `--open_leaf_blocks` | `12` | トップダウン・ルーターで展開する Leaf ブロック数（`12 = 192 tok`） |
| `--open_l2_ratio` | `0.35` | L2 粗粒度階層で通過させるブロック比率 |
| `--photon_beta` | `12.0` | Modern Hopfield 圧縮の逆温度パラメータ（`num_atoms >= 3` または `--no_hard_anchor` 時に有効） |
| `--no_hard_anchor` | `False` | Hard-Anchor Atom を無効化（比較検証用） |
| `--no_nope_routing` | `False` | NoPE 192 次元ルーティングを無効化し全次元ルーティングへフォールバック |

---

## 参考文献

- **本リポジトリの技術詳細**: [PHOTON 技術レポート (`photon_technical_report.md`)](./photon_technical_report.md)
- **富士通 プレスリリース（2026年12月4日）**: [計算資源制約を打破するAIアーキテクチャ「Fujitsu Kozuchi PHOTON」とモデル変換技術でTransformerのLLMを10倍高速化](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02)
- **富士通 研究技術トピックス（2026年6月24日）**: [Transformerと比較し、GPU当たり最大475倍の出力トークン数を持つ新アーキテクチャを開発](https://global.fujitsu/ja-JP/technology/research/article/topics/202606-photon-architecture)
- **富士通公式解説動画**: [Fujitsu Kozuchi PHOTON（日本語）](https://www.youtube.com/watch?v=yn5zTHnoN7k) / [Fujitsu Kozuchi PHOTON（英語）](https://www.youtube.com/watch?v=K5Vxk0MWhQM) / [Fujitsu Kozuchi PHOTON 35B A3B](https://www.youtube.com/watch?v=NaLTUgHpBsc)
- **原論文（ACL 2026）**: Ichikawa et al., *“PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation”* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))
- **ベースモデル**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
