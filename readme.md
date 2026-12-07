# Qwen4-35B-A3B PHOTON Inference Engine

**Qwen/Qwen4-35B-A3B**（総パラメータ 35B / 活性 3B、40層ハイブリッド構造）に対して、富士通の階層型アーキテクチャ **Fujitsu Kozuchi PHOTON**（Modern Hopfield 重み付きアトム階層 + トップダウン・ルーター + 単一 Softmax 読み取り）を**重み非破壊・再学習なし**で推論時適用する高速・省メモリ推論エンジンです。

Windows 11 + AMD ROCm（Radeon 780M `gfx1103` / 8 GiB VRAM 統合GPU環境を含む）での実用稼働を想定し、**58種のカスタム HIPRTC カーネル**、**C99 ネイティブディスパッチャ**、**Dual-Pool VRAM + Zero-Copy Host RAM**、**32GB DRAM ストリーミングローダー + NVMe SSD PLE オフロード**、**MTP 投機的デコード**を統合しています。

---

## 主な特徴

- **重み非破壊の PHOTON 変換（10層のみ階層化）**: `Qwen4-35B-A3B` 全40層のうち、元々 $O(1)$ メモリの **30層 Gated DeltaNet** は無改変で維持し、KVキャッシュが肥大化する **10層 Qwen4MoeTextAttention** のみを Modern Hopfield 階層 KV キャッシュへ置換。
- **8 GiB VRAM 環境で 4K〜8K 長文 16.4〜18.4 tok/s（Full-KV 比 2.3x〜4.0x）**: KV キャッシュ読み込み量を **80.7〜93.6% 削減（5.2x〜15.6x 圧縮）**し、4K〜8K トークンでの WDDM 共有メモリ溢れ（VRAM スピル）を回避。
- **Needle 4/4 全項目正答 & 4K MTP OOM 解消（コミット `1393126` 検証済み）**:
  - **Hard-Anchor Atom + シャープ温度（`beta=12.0`）+ NoPE 192次元ルーティング**により、約 3,732 tok 文書の窓外固有事実検索（Needle-in-a-Haystack）で **`0/4 → 4/4` 全問正答**（`18.08 tok/s`、KV Read **87.2% 削減**、`Full-KV Exact` `10.87 tok/s` 比 **1.66倍**）を達成。
  - **チャンクプリフィル（`prefill_chunk_size=256`）+ Zero-Expand GQA Tiled BMM** により、パッチ前に OOM していた **4K `PHOTON+MTP1`（`L=3,991`）が完走**（`16.17 tok/s`, `acc=63.2%`, `avg=1.62`, Read `5.98 MiB` / **92.45% 削減**）。
  - 5プロンプト MTP 一致検証（JP / Code / Math / JSON / LongJP）で全問 **`exact=True`**（JSON 最大 **`28.02 tok/s`**, `acc=100.0%`）。
- **RDNA3 / ROCm 特化カーネル & C99 ディスパッチャ**: `hiprtc` JIT コンパイルによる 58 種のネイティブカーネル（`sudot4` INT8/Q3/Q4 GEMV、融合 GDN / HyperConnections / Shared Expert / PHOTON ルーター）を、フリースタンディング C99 DLL（`qwen4_hip_dispatch.c`）から最小オーバーヘッドで連続発火（`C vs Python max_err=0.00000`）。

---

## アーキテクチャ図解

### 1. 全体システム構成（Hybrid 40層 × Dual-Pool メモリ階層）

```mermaid
flowchart TB
    subgraph INPUT["入力・前処理"]
        Prompt["長文プロンプト (Chunked Prefill: 256 tok)"]
        PLE["20.5B N-gram PLE テーブル (NVMe SSD mmap + L1 LRU キャッシュ)"]
    end

    subgraph MODEL["Qwen4-35B-A3B 40層ハイブリッド構造 (35B / Active 3B)"]
        GDN["30層: Gated DeltaNet (線形Attention / O(1)状態・無改変)"]
        PHOTON["10層: Qwen4MoeTextAttention -> PHOTON 階層KVキャッシュ (80-94% Read削減)"]
        MOE["256 Expert MoE (Active 8 + Shared 1 / Q3_G128 or Group-First INT4)"]
        HC["4-stream HyperConnections (融合HIPカーネル)"]
    end

    subgraph RUNTIME["実行ランタイム (Windows / Linux ROCm・CUDA・CPU)"]
        C99["qwen4_hip_dispatch.c (C99 ネイティブディスパッチャ / ~590 launches)"]
        HIP["qwen4_hip_kernels.py (58種 HIPRTC JIT カーネル / RDNA3 sudot4)"]
        VRAM["VRAM Pool (8 GiB: 活性層・KV・融合バッファ)"]
        ZCRAM["Zero-Copy Host RAM (MoE Q3/INT4 重みプール)"]
    end

    subgraph DECODE["高速デコード出力"]
        MTP["MTP 投機的デコード (Zero-Expand GQA Tiled BMM + Copy-on-Flush Rollback)"]
        OUT["トークンストリーミング出力 (最大 28.02 tok/s)"]
    end

    Prompt --> GDN
    PLE --> GDN
    GDN --> PHOTON
    PHOTON --> MOE
    MOE --> HC
    HC --> MTP
    MTP --> OUT

    C99 --> HIP
    HIP --> VRAM
    HIP --> ZCRAM
    MODEL -. "ネイティブ発火" .-> C99
```

### 2. PHOTON 階層型 KV キャッシュ & Top-Down ルーティングの仕組み

従来 Transformer は 1 トークン生成するたびに過去の全 KV を水平スキャンしますが、本エンジンの PHOTON 層は**直近精密ウィンドウ＋多段階 Modern Hopfield アトム階層**をトップダウン探索し、**単一 Softmax** で一括読み取りします。

```mermaid
flowchart LR
    TOK["過去トークン列 (K, V)"] --> WIN["直近精密ウィンドウ (64 tok / 非圧縮Exact KV)"]
    TOK --> BLK["窓外ブロック (16 tok 単位)"]

    subgraph COMP["Modern Hopfield 圧縮 (16 -> 2 Atoms)"]
        BLK --> HA["Hard-Anchor Atom (最も特異なトークンを保持)"]
        BLK --> MH["Weighted Hopfield Atom (鋭い温度 beta=12.0 で集約)"]
    end

    HA --> L1["L1 ブロック階層"]
    MH --> L1
    L1 --> L2["L2 粗粒度サマリ階層"]

    Q["デコード時 Query (T=1)"] --> NOPE["NoPE 192次元抽出 (RoPE位相打ち消し回避)"]
    NOPE --> R2["Top-Down L2 ルーター (open_l2_ratio=0.35)"]
    R2 --> R1["L1 選別 & 選択的 Leaf 展開 (open_leaf_blocks=12)"]

    WIN --> SM["単一 Softmax 一括読み取り (Single Softmax Readout)"]
    L2 --> SM
    R1 --> SM
    SM --> ATTN["Attention 出力 (Needle 4/4 正答・KV Read 87-94% 削減)"]
```

### 3. 8 GiB VRAM 環境における Full-KV vs PHOTON の挙動比較

```mermaid
flowchart LR
    subgraph FULL["従来 Full-KV (4K〜8K 長文)"]
        F1["KV容量: 81〜161 MiB"] --> F2["8 GiB VRAM 上限超過 (WDDM 共有メモリへスピル)"]
        F2 --> F3["速度急落: 4.62〜7.10 tok/s"]
    end

    subgraph PH["PHOTON 階層 KV (4K〜8K 長文 / パッチ適用後)"]
        P1["実KV容量: 13.96〜26.46 MiB (Read 6.0〜10.4 MiB/tok)"] --> P2["8 GiB VRAM 枠内に収容維持 (スピル回避・4K MTP完走)"]
        P2 --> P3["高速維持: 16.41〜18.35 tok/s (Full-KV比 2.3x〜4.0x)"]
    end
```

---

## 既存 Transformer を PHOTON に変換する方法（重み非破壊・キャリブレーション変換）

Fujitsu Kozuchi PHOTON の大きな特長は、**学習済み Transformer の重みを1ビットも破壊・再学習せず、Attention 層の KV 管理と読み出しだけを差し替えてキャリブレーションするだけで PHOTON 化できる**点にあります。

```mermaid
flowchart LR
    M0["学習済み Transformer (重み無改変)"] --> S1["Step 1: 対象 Attention 層の特定 (標準Self-Attention層のみ抽出)"]
    S1 --> S2["Step 2: 階層 KV 置換 (convert_qwen4_to_photon / Recent + L1/L2 Hopfield)"]
    S2 --> S3["Step 3: 少量データでキャリブレーション (calibrate_qwen4_photon -> photon_calib.json)"]
    S3 --> S4["Step 4: 高速推論実行 (--load_calib photon_calib.json で Top-Down + Single Softmax)"]
```

### 変換の 4 ステップ

1. **Step 1: 変換対象となる Attention 層の特定**
   - 既存モデルのうち、コンテキスト長に応じて KV キャッシュが線形増大する**標準 Self-Attention 層**のみを対象とします。
   - `Qwen4-35B-A3B` の場合、全40層のうち 30層の `Gated DeltaNet`（線形Attention・$O(1)$状態）、256 Expert MoE、4-stream HyperConnections、20.5B N-gram PLE、Vision Tower は一切改変せず、**10層の `Qwen4MoeTextAttention` のみ**を変換対象にします。
2. **Step 2: KV キャッシュの階層化置換（重みは完全保持）**
   - `qwen4_35b_photon_converter.py` の `convert_qwen4_to_photon(model, cfg)` により、対象 Attention 層の計算関数を `qwen4_hopfield_photon_attention` へフック置換します。
   - モデルの重み（`q_proj`, `k_proj`, `v_proj`, `o_proj` 等）はそのまま保持し、過去の Key / Value の保持・読み出し方式だけを「直近精密ウィンドウ（64 tok）＋ Modern Hopfield 重み付きアトム階層（L1/L2）」へ切り替えます。
3. **Step 3: 少量データによる逆温度 $\beta_l$ のキャリブレーション**
   - `calibrate_qwen4_photon(model, hooked, calib_ids)` を実行し、少量のキャリブレーション用テキストを用いて、**変換前（Full-KV Exact）の Attention 出力と PHOTON 階層読み出し出力の誤差が最小になるよう、各 Attention 層ごとの Hopfield 逆温度 $\beta_l$ を自動調整**します。
   - 調整結果は軽量な JSON ファイル（`photon_calib.json`）として保存されます。
4. **Step 4: 変換済み設定での推論実行**
   - 保存した `photon_calib.json` を `--load_calib photon_calib.json` として推論エンジン（`qwen4_35b_photon_engine_v2.py` または `qwen4_35b_photon_engine.py`）へ渡すことで、各層最適化済みの PHOTON 階層キャッシュ＋トップダウン・ルーター＋単一 Softmax 推論が即座に動作します。

### 本リポジトリでの実行コマンド例（変換 → 推論）

```bash
# 1. キャリブレーション実行（重み無改変のまま各層の beta_l を自動最適化）
python qwen4_35b_photon_converter.py \
  --model Qwen/Qwen4-35B-A3B \
  --dtype bfloat16 \
  --calibrate \
  --save_calib photon_calib.json

# 2. 保存したキャリブレーション設定を主力エンジンへ読み込んで推論
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B \
  --load_calib photon_calib.json \
  --mode chat \
  --low_ram_32gb \
  --hip_turbo \
  --moe_q3 \
  --dense_q4 \
  --open_to_leaf \
  --prefill_chunk_size 256
```

### 他の Transformer モデル（Qwen / Llama / Gemma 等）へ応用する際のポイント

本手法を `Qwen4-35B-A3B` 以外のオープンウェイト Transformer に移植する場合は、以下の 4 点をモデルの `config.json` に合わせて調整します。

| 確認・調整項目 | `Qwen4-35B-A3B` での値 | 他モデルへ応用する際の実装指針 |
| :--- | :--- | :--- |
| **対象 Attention クラス名** | `Qwen4MoeTextAttention`（全40層中10層） | 標準 Decoder Attention（例: `LlamaAttention`, `Qwen2Attention`, `GemmaAttention`）を検出し、Linear Attention / Vision 層は除外する |
| **GQA ヘッド構成** | `Q=16`, `KV=2`, `head_dim=256` | `num_attention_heads`, `num_key_value_heads`, `head_dim` をモデル設定から取得し、KV 圧縮・単一 Softmax の GQA グループ比率を一致させる |
| **RoPE / NoPE 次元範囲** | `partial_rotary_factor=0.25`（先頭 64 次元が RoPE、残り 192 次元が NoPE） | 部分 RoPE モデルでは NoPE 次元でルーティングすると長距離 Needle 精度が高い。全次元 RoPE モデル（Llama 等）では `--no_nope_routing` 相当の全次元ルーティング、または RoPE 適用前（Pre-RoPE）キーでのルーティングを設計する |
| **キャッシュ結合・リセット** | `DynamicCache` バイパス＋リングバッファ | プリフィル（`q_len > 1`）とデコード（`q_len == 1`）を分離し、バッチ切替・新規会話時に `reset_qwen4_photon_caches()` 相当で階層キャッシュを確実に初期化する |

---

## リポジトリ構成

| ファイル | 行数 | 役割・主な機能 |
| :--- | ---: | :--- |
| `qwen4_35b_photon_engine_v2.py` | 5,431 | **主力統合推論エンジン（v3）**。Group-First INT4 / Q3 MoE、ゼロ同期ベクトル化 PHOTON キャッシュ、32GB DRAM ストリーミングローダー、NVMe SSD PLE キャッシュ、MTP 投機的デコード、ベンチマーク＆対話 CLI |
| `qwen4_hip_kernels.py` | 10,788 | **AMD ROCm（RDNA3 / `gfx1103` 等）向け 58種 HIPRTC JIT カーネル群**。`sudot4` INT8/Q3/Q4 GEMV、融合 GDN / HyperConnections / Shared Expert、PHOTON L2 ルーター・アテンション、Dual-Pool Zero-Copy ランタイム |
| `qwen4_hip_dispatch.c` | 747 | **ネイティブ C99 HIP ディスパッチャ**（`T=1` デコード & `T=2` MTP 検証）。VS2022 `cl.exe /O2 /GS- /LD /link /NOENTRY /NODEFAULTLIB` でフリースタンディング DLL 化 |
| `apply_photon_needle_patch.py` | 779 | Needle 精度改善（Hard-Anchor + NoPE 192次元ルーティング + `beta=12.0`）および 4K チャンクプリフィル MTP OOM 対策の適用スクリプト（コミット `1393126` にて本体へ反映・検証済み） |
| `qwen4_35b_photon_converter.py` | 643 | `Qwen/Qwen4-35B-A3B` の 10層 Attention 向け Hopfield 逆温度 $\beta_l$ 自動キャリブレーション＆変換スクリプト（CUDA / MPS / CPU 対応） |
| `qwen4_35b_photon_engine.py` | 751 | 軽量版 PHOTON 推論エンジン（HF `DynamicCache` バイパス + `--offload_ple_cpu` + カスタムストリーミングループ） |

---

## 実測ベンチマーク（AMD Radeon 780M `gfx1103` / 8 GiB VRAM・コミット `1393126` 検証結果）

Windows 11 WDDM 環境の統合 GPU（Radeon 780M・8 GiB VRAM）上で、`Qwen4-35B-A3B` Stage 4A 構成を計測した最終結果です。

### 実験 1: Attention カーネル単体スケーリング（10 Attention層相当）

| コンテキスト長 | Full-KV 容量 | PHOTON 容量（圧縮比） | KV Read 削減率 | 速度比（10L） | Needle Cos 類似度 |
| ---: | ---: | ---: | ---: | :---: | ---: |
| 512 | 10.00 MiB | 2.85 MiB (3.51x) | 78.52% | **2.93x** | 0.98432 |
| 2,048 | 40.00 MiB | 7.54 MiB (5.31x) | 90.53% | **5.85x** | 0.99526 |
| 4,096 | 80.00 MiB | 13.79 MiB (5.80x) | 92.53% | **6.43x** | 0.99666 |
| 8,192 | 160.00 MiB | 26.29 MiB (6.09x) | 93.53% | **6.73x** | 0.99705 |
| 16,384 | 320.00 MiB | 51.29 MiB (6.24x) | **94.03%** | **6.68x** (`144.38 -> 21.60 ms`) | **0.99766** |

### 実験 2: 実モデル長文スケーリング & 4K `PHOTON+MTP1` 完走検証

| 条件 | パッチ前 | パッチ後（`1393126` 最終実測） |
| :--- | :--- | :--- |
| `L=4096` Full-KV vs **PHOTON** (STD) | `8.25` vs `17.79 tok/s` | `4.62` vs **`18.35 tok/s`（3.97x）** / Read 削減 **92.62%** / VRAM `7,988.7 MiB` |
| `L=8192` Full-KV vs **PHOTON** (STD) | `7.10` vs `17.11 tok/s` | `7.10` vs **`16.41 tok/s`（2.31x）** / Read 削減 **93.57%** / VRAM `7,996.5 MiB` |
| `L≈4K` **PHOTON + MTP1** (`engine.generate`) | HIP OOM (`250.00 MiB`) | **完走 (`L=3,991`): `16.17 tok/s`**, `acc=63.2%`, `avg=1.62`, Read `5.98 MiB` (**92.45% 削減**) |
| 5プロンプト MTP 一致 (`bench_stage3_mtp.py`) | — | JP / Code / Math / JSON / LongJP **全5問 `exact=True`**（JSON 最大 **`28.02 tok/s`**, `acc=100.0%`） |

### 実験 3: 長文記憶・要約 vs 固有事実検索（Needle `3,732 tok` / Summary `3,696 tok`）

| モード | パッチ前 Needle Q2 (`max_new=96`) | パッチ後 Needle Q2 (`max_new=220`) | Summary Q1 速度・Read 削減 |
| :--- | :--- | :--- | :--- |
| `Full-KV Exact` | `3/4` | `4/4` (`10.87 tok/s`, Read `74.96 MiB`) | `10.04 tok/s`, Read `73.73 MiB` |
| `PHOTON（圧縮専用）` | `0/4` | `0/4` (`18.36 tok/s`, Read 削減 `92.6%`) | **`18.74 tok/s`**, Read 削減 `92.5%` |
| `PHOTON（Leaf展開）` | `0/4` (`open_l2=0.25, leaf=8`) | **`4/4` 全項目正答** (**`18.08 tok/s`**, Read `9.71 MiB` / **87.2% 削減**, `open_l2=0.35, leaf=12`) | `8.16 tok/s`, Read 削減 `87.2%` |

### 単体テスト・数値一致検証（全項目パス）

- **HIP カーネル & C99 ディスパッチ (`qwen4_hip_kernels.py`)**:
  - `[gdn_recur_norm]`: `out_err=0.00391`（パッチ前の `5.78` を解消）
  - `[attn_photon_40st]`: `max_err=0.00049`（`Exact & L2->L1->Exact+Flush`）
  - `[C99 dispatch]`: `C vs Python max_err=0.00000`（`T=1/2`）
- **MTP Zero-Expand GQA Tiled BMM 対 SDPA 数値一致**: `max_err=0.003906`, `cos=0.999990`（`q_len=256, past_len=512`）

---

## クイックスタート

### 動作要件

- Python 3.10+
- PyTorch（AMD ROCm / CUDA / Apple MPS / CPU）
- `transformers >= 5.26.0`（`Qwen4MoeForConditionalGeneration` 対応版）
- `safetensors`
- （ROCm Windows 高速化時）ROCm ランタイム同梱の `hiprtc*.dll` / `amdhip64*.dll`、および C99 ディスパッチャをビルドする場合は Visual Studio 2022 `cl.exe`

### 1. セルフテスト（モデルダウンロード不要・ミニ Qwen4 で動作確認）

```bash
python qwen4_35b_photon_engine_v2.py --self_test_mini_qwen4 --low_ram_32gb
```

### 2. ベンチマーク実行（32GB DRAM + ROCm HIP Turbo + PHOTON Leaf展開）

```bash
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B \
  --mode benchmark \
  --low_ram_32gb \
  --hip_turbo \
  --moe_q3 \
  --dense_q4 \
  --prefill_chunk_size 256 \
  --open_to_leaf \
  --open_leaf_blocks 12 \
  --open_l2_ratio 0.35 \
  --photon_beta 12.0 \
  --max_new_tokens 128
```

### 3. 対話モード（Chat REPL）＋ MTP 投機的デコード

```bash
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B \
  --mode chat \
  --low_ram_32gb \
  --hip_turbo \
  --moe_q3 \
  --dense_q4 \
  --speculative \
  --use_mtp \
  --prefill_chunk_size 256
```

---

## 主要 CLI オプション（`qwen4_35b_photon_engine_v2.py`）

| オプション | デフォルト | 説明 |
| :--- | :---: | :--- |
| `--low_ram_32gb` | `False` | 32GB DRAM 向けゼロ OOM ストリーミングロード＋PLE SSD オフロードを有効化 |
| `--hip_turbo` / `--no_hip_turbo` | 自動 | AMD ROCm カスタム HIPRTC カーネル群・Dual-Pool ランタイムの使用切替 |
| `--moe_q3` / `--dense_q4` | `False` | MoE の Q3_G128_ASYM 量子化・Dense 層の Q4_G32_ASYM 量子化を有効化 |
| `--speculative` / `--use_mtp` | `False` | 投機的デコードおよび MTP（Multi-Token Prediction）ヘッドを有効化 |
| `--prefill_chunk_size` | `256` | 長文プリフィル時のチャンク分割サイズ（4K〜8K での HIP OOM 回避） |
| `--open_to_leaf` | `False` | 選択ブロックの Leaf 展開を有効化（長文詳細再現・Needle 検索 4/4 正答向け） |
| `--open_leaf_blocks` | `12` | トップダウン・ルーターで展開する Leaf ブロック数 |
| `--open_l2_ratio` | `0.35` | L2 粗粒度階層で通過させるブロック比率 |
| `--photon_beta` | `12.0` | Modern Hopfield 圧縮の逆温度パラメータ（`num_atoms >= 3` または `--no_hard_anchor` 時に有効） |
| `--no_hard_anchor` | `False` | Hard-Anchor Atom を無効化（比較検証用） |
| `--no_nope_routing` | `False` | NoPE 192次元ルーティングを無効化し全次元ルーティングへフォールバック |

---

## 参考文献・関連リンク

- **富士通 プレスリリース（2026年12月4日）**: [計算資源制約を打破するAIアーキテクチャ「Fujitsu Kozuchi PHOTON」とモデル変換技術でTransformerのLLMを10倍高速化](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02)
- **富士通 研究技術トピックス（2026年6月24日）**: [Transformerと比較し、GPU当たり最大475倍の出力トークン数を持つ新アーキテクチャを開発](https://global.fujitsu/ja-JP/technology/research/article/topics/202606-photon-architecture)
- **富士通公式解説動画**: [Fujitsu Kozuchi PHOTON（日本語）](https://www.youtube.com/watch?v=yn5zTHnoN7k) / [Fujitsu Kozuchi PHOTON（英語）](https://www.youtube.com/watch?v=K5Vxk0MWhQM) / [Fujitsu Kozuchi PHOTON 35B A3B](https://www.youtube.com/watch?v=NaLTUgHpBsc)
- **原論文（ACL 2026）**: Ichikawa et al., *“PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation”* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687))
- **ベースモデル**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)