# Fujitsu Kozuchi PHOTON 技術レポート（ローカルAI開発・参照用リファレンス）

> **本ドキュメントの目的**: ローカル環境のAIアシスタントおよび開発者が、富士通の階層型LLMアーキテクチャ「**PHOTON**（Parallel Hierarchical Operation for TOp-down Networks）」の理論的背景・**富士通公式発表（プレスリリース・技術トピックス・公式動画）の一次情報**・**既存TransformerをPHOTONへ変換する具体的手順**・ローカル実機での最新検証結果を誤解なく把握し、コード改良や検証設計に活かすための技術リファレンスです。

## 1. PHOTONの概要と発表タイムライン

**PHOTON**（**P**arallel **H**ierarchical **O**peration for **TO**p-down **N**etworks）は、富士通、理化学研究所 革新知能統合研究センター（RIKEN AIP）、東京科学大学、東海大学の共同研究チームが提案した階層型自己回帰言語モデルアーキテクチャです。

従来のTransformerが抱える「コンテキスト長に比例してKVキャッシュとメモリ帯域負荷が増大する構造的ボトルネック」を、**水平なトークン単位スキャンから垂直・多解像度の階層スキャンへ置き換える**ことで解消することを目的としています。

| 時期 | マイルストーン | 一次情報・主な内容 |
| :--- | :--- | :--- |
| **2025年12月22日** | 論文公開（arXiv） | Ichikawa et al., *“PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation”*（[arXiv:2512.20687](https://arxiv.org/abs/2512.20687)） |
| **2026年6月24日** | 研究成果発表（富士通 技術トピックス） | 600M / 900M / 1.2Bモデルでの検証結果を発表。マルチクエリー統合技術との組み合わせにより、GPU当たり最大**475倍**のマルチクエリー性能を報告（[富士通技術トピックス](https://global.fujitsu/ja-JP/technology/research/article/topics/202606-photon-architecture)） |
| **2026年7月2日〜** | 国際会議オーラル発表（ACL 2026） | 米国サンディエゴ開催の The 64th Annual Meeting of the Association for Computational Linguistics（ACL 2026）オーラルセッションにて発表（[ACL Anthology](https://aclanthology.org/2026.acl-long.1778.pdf)） |
| **2026年12月4日** | 実用化・変換技術・国産35Bモデル発表（プレスリリース＆公式動画） | **Fujitsu Kozuchi PHOTON** の既存オープンウェイトLLM変換技術（長文並列処理で**約10倍高速化**）、フルスクラッチ国産モデル **Fujitsu Kozuchi PHOTON 35B A3B**、および **Fujitsu Kozuchi Multi LLM Orchestrator** を発表し、顧客との実証実験を開始（[富士通プレスリリース](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02)） |

## 2. 富士通の公式発表（一次情報）の詳細

富士通から公開されているPHOTON関連の一次情報は、**2026年6月24日の基礎研究発表（技術トピックス）**、**2026年12月4日の実用化発表（プレスリリース）**、および**同日公開の富士通研究所（Fujitsu Research）公式YouTube動画3本**で構成されます。特に公式動画には、プレスリリースの本文には記載されていない**内部アルゴリズム（Modern Hopfieldアトム階層・単一Softmax・重み保持キャリブレーション）**や**PHOTON 35B A3Bの学習データ量・高速化学習基盤・非同期RL構想**が含まれています。

### 2.1 2026年6月24日 技術トピックス（基礎研究・最大475倍の根拠）

出典: [Transformerと比較し、GPU当たり最大475倍の出力トークン数を持つ新アーキテクチャを開発（富士通 2026年6月24日）](https://global.fujitsu/ja-JP/technology/research/article/topics/202606-photon-architecture)

- **背景**: 推論時により長く・多く思考させることによる性能向上が急速に進む一方、従来Transformerでは入力の長文化や同時問い合わせ増に伴いメモリアクセスが増え処理速度が低下しやすい。特に長文・多数同時利用・マルチエージェントでGPUコストが顕著に増大する。
- **2つのコア技術**:
  1. **意味単位で階層的に処理するPHOTONアーキテクチャ**: トークン全ペアの関係計算ではなく文章を意味のまとまりとして階層処理し、複数文章の同時処理でGPU当たり最大475倍の計算効率を発揮。
  2. **マルチクエリー統合技術**: 同じ問題に対して少しずつ異なる複数の質問・候補を生成し、多数決や最良候補選択で統合。PHOTONは1回当たりのKVキャッシュが小さいため、同一GPUメモリ予算内で多数の候補を並列生成できる。
- **数値実験の結果と注釈**:
  - 検証サイズ: **600M**、**900M**、**1.2B** パラメータ。
  - **1.2Bモデル**: わずかな性能劣化と引き換えに従来Transformer比で**約475倍のマルチクエリー性能**を達成。
  - **品質の補完**: **わずか9クエリーを統合**することで従来Transformerと同水準の性能を実現。
  - **注1（マルチクエリー性能の定義）**: 「GPUリソース当たりのスループット」（原論文における TPM: Throughput Per unit Memory。単発チャット1件の応答速度が475倍速くなるわけではない）。
  - **学会発表**: 2026年7月2日〜 米国サンディエゴ開催の **ACL 2026** オーラルセッションにて発表。

### 2.2 2026年12月4日 プレスリリース（Fujitsu Kozuchi PHOTON・変換技術・35B A3B・Orchestrator）

出典: [計算資源制約を打破するAIアーキテクチャ「Fujitsu Kozuchi PHOTON」とモデル変換技術でTransformerのLLMを10倍高速化（富士通 2026年12月4日）](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02)

エンタープライズ向け生成AI「**Takane**」（Cohere社LLMベースで日本語・業種・業務性能を強化）に加え、ソブリンAI（データ主権・インフラ主権・モデル主権）を実現する3つの柱と今後のハードウェア展開を発表し、同日（2026年12月4日）より顧客企業との業務適用PoCを開始しました。

#### （A）既存オープンウェイトLLMのPHOTON変換技術（約10倍高速化）
- **測定環境・条件（プレスリリース 注2）**:
  - サーバー / GPU: **PRIMERGY GX2580 M8s** 1ノード、**NVIDIA B300 GPU** 8基のうち **4基** を使用（富士通測定値）。
  - ワークロード想定: **AIエージェントでの利用を想定**し、約100万トークンの長文を多重実行（並列処理）。
  - 比率・キャッシュ条件: **入力トークン数 : 出力トークン数 = 15 : 1**、**KVキャッシュヒット率 = 90%** と仮定し、変換前後の推論スループット（単位時間当たりの処理トークン数）を比較。

| 変換対象モデル | 開発元・特徴（注4・注5） | 総パラメータ / 活性パラメータ | 最大文脈長 | 変換後の推論スループット倍率 | 精度 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Laguna S 2.1** | Poolside 公開。コード生成・AIエージェントによるソフトウェア開発特化 | 1,180億 / 約80億（tok毎） | 最大100万トークン | **11.4倍** | 評価した精度を同等水準に維持 |
| **Inkling 2 Small** | Thinking Machines Lab 公開。テキスト・画像入力対応の汎用モデル | 5,940億 / 約170億（tok毎） | 最大100万トークン | **9.3倍** | 評価した精度を同等水準に維持 |

- **導入コスト試算の例**: システム開発業務に適用する場合、従来は **GPUサーバーが10台必要だったところを1台に削減可能** と説明。

#### （B）フルスクラッチ国産LLM「Fujitsu Kozuchi PHOTON 35B A3B」
- **比較対象（注3）**: Google DeepMind のオープンウェイトモデル **Gemma 4 26B A4B**（総パラメータ数 252億、推論時はトークンごとに約38億パラメータを使用）。
- **精度比較（富士通測定値）**: 26種の代表AIベンチマークの**幾何平均**で、`Gemma 4 26B A4B` の **37.6%** に対し **56.5%** を達成し、**26種中21種**で上回った。
- **速度比較**: 推論スループットを `Gemma 4 26B A4B` 比で**最大8.3倍**に高速化。
- **評価に使用された全26種のベンチマーク一覧（プレスリリース 注6）**:
  - 一般知識・推論（9種）: `MMLU`、`MMLU-Pro`、`ARC-Easy`、`ARC-Challenge`、`HellaSwag`、`PIQA`、`WinoGrande`、`BBH`、`GPQA Diamond (bounded-choice)`
  - 日本語（2種）: `JCommonsenseQA`、`JNLI`
  - 長文・数学（8種）: `RULER 4K`、`GSM-Infinite`、`GSM8K (strict)`、`GSM8K (flexible)`、`MATH500 (exact match)`、`MATH500 (math_verify)`、`MATH (exact match)`、`MATH (math_verify)`
  - コーディング・SWEエージェント（7種）: `HumanEval+`、`MultiPL-E（8言語平均）`、`CRUXEval-I`、`CRUXEval-O`、`LiveCodeBench`、`BigCodeBench`、`APTBench-SWE (env_setup/action)`

#### （C）同時発表: 「Fujitsu Kozuchi Multi LLM Orchestrator」
- **段階的プライベート移行と機密保護**: 移行期に外部AIを併用する場合は全体の分析方針・計画立案に抽象化した最小限の情報のみを渡し、機密情報を含む実データ分析・成果物作成はプライベートLLMが担う。外部共有が認められない機密業務では**外部AIへの接続自体を無効化**可能（注7: 接続無効構成では外部送信なし。抽象化・機密検出はリスク低減手段であり、検出漏れや推定可能性を完全には排除できない旨も明記）。
- **定量効果**: コーディング事例で外部AIのトークン利用量を**約87%削減**。プライベート環境単独でも複数モデルの回答を照合・統合することで、`LiveCodeBench`（注8）スコアが **90.2% → 92.2%** に向上。

#### （D）今後の展開と国産CPU「FUJITSU-MONAKA」での検証計画
- 自己進化型マルチAIエージェントフレームワーク「**Fujitsu Kozuchi Multi AI Agent Framework**」や、画像・映像認識手順を自動組み立てする「**Fujitsu Kozuchi Amalgamation AI for Vision**」と連携。
- AI最適化ベクター処理（**SVE2**）とメニーコア構造（注9）を備える国内設計・開発の富士通製CPU「**FUJITSU-MONAKA**」上で「Takane」や「Fujitsu Kozuchi PHOTON」のLLM運用を検証予定。モデル構造と推論処理をCPUのメニーコア・メモリアクセス特性に合わせて最適化し、実機動作・対応モデル規模・応答時間・推論スループット・メモリ使用量・消費電力を評価。

### 2.3 富士通公式動画（YouTube）にのみ記載されている技術詳細

プレスリリース本文では抽象的な表現（「文章を意味のまとまりとして階層的に捉える」等）にとどまっていた内部アルゴリズムや、`PHOTON 35B A3B` の具体的な学習レシピ・提供形態・次世代構想が、2026年12月4日公開の **Fujitsu Research 公式YouTube動画3本** で明確に語られています。

#### 動画①・②: Fujitsu Kozuchi PHOTON 解説動画（日本語版 / 英語版）
- 日本語版: [新AIアーキテクチャ「Fujitsu Kozuchi PHOTON」](https://www.youtube.com/watch?v=yn5zTHnoN7k)（1分31秒）
- 英語版: [Fujitsu Kozuchi PHOTON: 10× Faster Parallel Processing for Secure and Efficient Generative AI](https://www.youtube.com/watch?v=K5Vxk0MWhQM)（1分14秒）

プレスリリースには未記載の、**Kozuchi PHOTON の具体的な処理パイプラインと変換方式**が以下の通り明示されています。

1. **Modern Hopfield 更新による重み付きアトム階層化**（日本語版 0:30 / 英語版 0:20）
   - *"A modern Hopfield update gathers similar tokens into a few weighted atoms, and the atoms build the hierarchy."*（モダンホップフィールドの更新が、似たトークンを少数の重み付きアトムに集約し、アトムが積み重なって階層ができあがる）
2. **トップダウン・ルーターと単一Softmax読み取り**（日本語版 0:40 / 英語版 0:30）
   - *"A router searches from the top down. It opens only what each query needs and reads it all in a single softmax."*（ルーターが上から下へと探索し、クエリーに必要な部分だけを開いて1度のSoftmax（Single Softmax）で一括読み取りする）
3. **重み保持キャリブレーションによる既存Transformer変換**（日本語版 0:50 / 英語版 0:40）
   - *"Any pre-trained Transformer can become PHOTON — keep the weights, calibrate, and convert."*（学習済みのTransformerの**重みは保ったままキャリブレーションしてPHOTONへ変換**できる＝フル再学習不要）
4. **動画内で明示された3つの定量効果**（日本語版 1:00 / 英語版 0:50）
   - **KVキャッシュを約90%削減**（~90% less KV cache）
   - **同時に処理できるリクエスト数を約10倍**（~10× concurrent requests）
   - **推論スループットを10倍**（10× throughput）、トークン当たりの消費電力とコストを削減し、大規模なAIエージェント稼働を実現

#### 動画③: Fujitsu Kozuchi PHOTON 35B A3B 解説動画（英語版）
- [Fujitsu Kozuchi PHOTON 35B A3B](https://www.youtube.com/watch?v=NaLTUgHpBsc)（1分43秒）

| 項目 | 動画内で明示された内容（タイムスタンプ） |
| :--- | :--- |
| **事前学習トークン数とデータ構成** | 日本でゼロから学習。13.7兆トークン（13.7 trillion tokens）を使用。日本語データを含み、データ混合比率は **Automixer** によって最適化（0:10） |
| **アーキテクチャと活性パラメータ** | **PHOTON Attention** により文脈を階層として読み取り最大8.3倍の推論スループットを実現。総パラメータ **350億（35B）** のうち、**各トークンで動作するのは30億（3B）のみ**と明言（プレスリリース本文では未説明だった `A3B` の意味を公式に裏付け）（0:21–0:30） |
| **学習スループット約3倍の高速化技術** | 学習を高速化するため、**① AIエージェントによるカーネル融合（kernel fusion）支援**、**② GPU自律通信開始（GPU-initiated communication）**、**③ 各ステップのCUDA Graphリプレイ**を導入し、学習スループットを約3倍（nearly tripled）に向上（0:30–0:49） |
| **ベンチマーク比較の厳密条件と最大差** | `Gemma 4 26B A4B` との比較は **ベースモデル同士（base model against base model）** の評価であり、**コードと数学のベンチマークでは最大57ポイント上回る**（26種幾何平均 56.5% vs 37.6%）（0:50–1:09） |
| **提供形態と活用モデル** | **ベースモデルとして提供（provide it as a base model）**。ユーザーが独自データで継続事前学習（continue pre-training）やタスク向けチューニングを行い、用途特化モデルを育てるための基盤として位置づけ（1:10–1:19） |
| **次のステップ: 非同期RLと再帰的自己改善** | 次期取り組みとして **非同期強化学習（Asynchronous Reinforcement Learning）** を推進。エージェントが待機時間なしで試行を生成し続け、モデルが並行して学習し続ける仕組みにより、より優れたモデルが次のモデルの構築を支援する **再帰的自己改善（Recursive Self-Improvement）** を目指す（1:20–1:40） |

## 3. なぜPHOTONが必要なのか：Transformerの構造的限界

標準的な自己回帰Transformerは、1トークン生成するたびに過去の全トークンの Key / Value 状態（KVキャッシュ）をメモリから読み出す水平スキャン（Horizontal Token-by-Token Scanning）を行います。

1. **メモリ容量の線形増大**: コンテキスト長 $L$ や同時リクエスト数（バッチサイズ）が増えるほど、KVキャッシュがGPUのVRAMを圧迫します。
2. **メモリ帯域幅律速（Memory-Bound Decoding）**: デコードフェーズでは演算器の性能（FLOPS）よりも、毎ステップ膨大なKVキャッシュをDRAM/VRAMから読み込むメモリ帯域幅が支配的なボトルネックになります。
3. **VRAM上限超過による性能急落**: ローカルGPUや統合GPU（例: 8 GiB VRAM環境）では、長文コンテキストによってKVキャッシュがVRAM上限を押し出すと、ホスト側共有メモリへのスピルが発生し、生成速度が急激に低下します。

## 4. アーキテクチャの仕組みと既存TransformerのPHOTON変換手順

ローカルAIがコードや設計を検討する際、「ACL 2026原論文の階層自己回帰モデル」と「2026年12月発表のKozuchi PHOTON（既存モデル変換）」の両面を整理しておくと全体像が明確になります。

### 4.1 原論文（ACL 2026）の階層型自己回帰モデル

原論文（arXiv:2512.20687）は、自然言語の階層構造に沿った多解像度の潜在ストリーム（Hierarchy of Latent Streams）を維持します。

- **Bottom-up Encoder**: **Context Chunker** と **Context Encoder** により、下位トークン列を段階的に圧縮して低頻度の文脈状態（Low-rate Contextual States）へ集約。
- **Top-down Decoder**: **Context Converter** とアテンション幅が制限されたチャンク局所デコーダ（Chunk-local Causal Decoder with Bounded Attention）により、粗い文脈状態から細粒度トークンを並列再構築。
- **Recursive Generation（RecGen）**: 最上位（最も粗い）潜在ストリームのみを更新して毎ステップのボトムアップ再エンコードを省略（decode-heavy条件でバニラTransformer比最大約1,856倍のTPM優位を報告）。
- **学習目的関数**: **Next-Token Loss** に加え、上下階層の一貫性を保つ **Recursive Reconstruction Loss** と **Next-Context Loss** を同時最適化。

### 4.2 既存TransformerをPHOTONへ変換する手順（重み非破壊・キャリブレーション変換）

公式動画で明かされた Kozuchi PHOTON の変換方式（*"keep the weights, calibrate, and convert"*）および本リポジトリ（[Nao-png/Qwen-4-35B-A3B-PHOTON](https://github.com/Nao-png/Qwen-4-35B-A3B-PHOTON)）の実装では、**重みを1ビットも変更せず以下の4ステップ**で既存TransformerをPHOTON化します。

```mermaid
flowchart LR
    M0["学習済み Transformer (重み無改変)"] --> S1["Step 1: 対象 Attention 層の特定 (標準Self-Attention層のみ抽出)"]
    S1 --> S2["Step 2: 階層 KV 置換 (convert_qwen4_to_photon / Recent + L1/L2 Hopfield)"]
    S2 --> S3["Step 3: 少量データでキャリブレーション (calibrate_qwen4_photon -> photon_calib.json)"]
    S3 --> S4["Step 4: 高速推論実行 (--load_calib photon_calib.json で Top-Down + Single Softmax)"]
```

1. **Step 1: 対象 Attention 層の特定**:
   - コンテキスト長に比例してKVキャッシュが増える**標準 Self-Attention 層**のみを変換対象とします。
   - `Qwen4-35B-A3B` では全40層のうち 30層の `Gated DeltaNet`（線形Attention・$O(1)$状態）、256 Expert MoE、4-stream HyperConnections、20.5B N-gram PLE、Vision Tower を無改変のまま保持し、**10層の `Qwen4MoeTextAttention` のみ**を抽出します。
2. **Step 2: KVキャッシュ管理と読み出しの差し替え（重みは完全保持）**:
   - `qwen4_35b_photon_converter.py` の `convert_qwen4_to_photon(model, cfg)` にて、対象層の Attention 計算を `qwen4_hopfield_photon_attention` へ差し替えます。
   - モデルの線形射影重み（`q_proj` / `k_proj` / `v_proj` / `o_proj`）は一切変更せず、過去KVを「直近精密ウィンドウ（64 tok）＋ Modern Hopfield 重み付きアトム階層（L1/L2、16 tok → 2 atoms、Hard-Anchor 併用）」へ圧縮保存する構造へ置き換えます。
3. **Step 3: 少量データによる各層 $\beta_l$ キャリブレーション**:
   - `calibrate_qwen4_photon(model, hooked, calib_ids)` を実行し、変換前（Full-KV Exact）と変換後（PHOTON 階層読み出し）の Attention 出力誤差を最小化する層別 Hopfield 逆温度 $\beta_l$ を探索し、`photon_calib.json` に保存します。
4. **Step 4: 変換済み設定の読み込みとトップダウン・単一Softmax推論**:
   - `qwen4_35b_photon_engine_v2.py` へ `--load_calib photon_calib.json` を渡して起動することで、NoPE次元トップダウン・ルーター＋選択的 Leaf 展開＋単一 Softmax 読み取りによる高速推論が動作します。

```bash
# Step 1-3: 変換＆キャリブレーション（photon_calib.json を生成）
python qwen4_35b_photon_converter.py \
  --model Qwen/Qwen4-35B-A3B \
  --dtype bfloat16 \
  --calibrate \
  --save_calib photon_calib.json

# Step 4: 生成したキャリブレーション設定を用いて推論実行
python qwen4_35b_photon_engine_v2.py \
  --model Qwen/Qwen4-35B-A3B \
  --load_calib photon_calib.json \
  --mode benchmark \
  --low_ram_32gb \
  --hip_turbo \
  --moe_q3 \
  --dense_q4 \
  --open_to_leaf \
  --prefill_chunk_size 256
```

#### 他の Transformer モデルへ移植する際のチェックリスト

| 確認項目 | `Qwen4-35B-A3B` での実装 | 他モデル（Llama / Qwen2 / Gemma 等）への移植指針 |
| :--- | :--- | :--- |
| **対象クラス特定** | `Qwen4MoeTextAttention`（10層） | 標準 Decoder Self-Attention クラスのみフックし、Linear Attention / Vision 層はスキップする |
| **GQA ヘッド比率** | `Q=16`, `KV=2`, `head_dim=256` | `num_attention_heads`, `num_key_value_heads`, `head_dim` を動的に読み込み GQA グループ数を合わせる |
| **RoPE / NoPE 次元** | `rotary_dim=64`（残り192次元が NoPE） | 部分 RoPE モデルは NoPE 次元で L2/L1 ルーティング。全次元 RoPE モデルは `--no_nope_routing`（全次元）または Pre-RoPE キーでのルーティングを採用する |
| **キャッシュライフサイクル** | `DynamicCache` バイパス＋リングバッファ | Prefill（`q_len > 1`）と Decode（`q_len == 1`）を分離し、新規生成時に `reset_qwen4_photon_caches()` 相当で必ず初期化する |

## 5. ローカル実環境での実測データ（Radeon 780M / 8 GiB VRAM・コミット `1393126` 検証済み）

本リポジトリ環境（Windows 11 WDDM + AMD Radeon 780M `gfx1103` 8 GiB VRAM、`Qwen4-35B-A3B` Stage 4A 構成）で実施した `bench_photon_benefits.py` および `bench_stage3_mtp.py` の最新実測結果です。

### 5.1 Attentionカーネル単体のスケーリング（10 Attention層相当）

| コンテキスト長 | Full-KV 容量 | PHOTON 容量（圧縮比） | KV Read 削減率 | 高速化倍率（10L） | Needle Cos 類似度 |
| ---: | ---: | ---: | ---: | :---: | ---: |
| 512 | 10.00 MiB | 2.85 MiB (3.51x) | 78.52% | **2.93x** | 0.98432 |
| 2,048 | 40.00 MiB | 7.54 MiB (5.31x) | 90.53% | **5.85x** | 0.99526 |
| 4,096 | 80.00 MiB | 13.79 MiB (5.80x) | 92.53% | **6.43x** | 0.99666 |
| 8,192 | 160.00 MiB | 26.29 MiB (6.09x) | 93.53% | **6.73x** | 0.99705 |
| 16,384 | 320.00 MiB | 51.29 MiB (6.24x) | **94.03%** | **6.68x** (`144.38 -> 21.60 ms`) | **0.99766** |

### 5.2 実モデル長文スケーリング & 4K `PHOTON+MTP1` 完走結果

| 条件 | パッチ前 | パッチ後（`1393126` 最終実測） |
| :--- | :--- | :--- |
| `L=4096` Full-KV vs **PHOTON** (STD) | `8.25` vs `17.79 tok/s` | `4.62` vs **`18.35 tok/s`（3.97x）** / Read 削減 **92.62%** / VRAM `7,988.7 MiB` |
| `L=8192` Full-KV vs **PHOTON** (STD) | `7.10` vs `17.11 tok/s` | `7.10` vs **`16.41 tok/s`（2.31x）** / Read 削減 **93.57%** / VRAM `7,996.5 MiB` |
| `L≈4K` **PHOTON + MTP1** (`engine.generate`) | HIP OOM (`250.00 MiB`) | **完走 (`L=3,991`): `16.17 tok/s`**, `acc=63.2%`, `avg=1.62`, Read `5.98 MiB` (**92.45% 削減**) |
| 5プロンプト MTP 一致 (`bench_stage3_mtp.py`) | — | JP / Code / Math / JSON / LongJP **全5問 `exact=True`**（JSON 最大 **`28.02 tok/s`**, `acc=100.0%`） |

### 5.3 長文要約 vs 固有事実検索（約3,700トークン文書）

| モード | パッチ前 Needle Q2 (`max_new=96`) | パッチ後 Needle Q2 (`max_new=220`) | Summary Q1 速度・Read 削減 |
| :--- | :--- | :--- | :--- |
| `Full-KV Exact` | `3/4` | `4/4` (`10.87 tok/s`, Read `74.96 MiB`) | `10.04 tok/s`, Read `73.73 MiB` |
| `PHOTON（圧縮専用）` | `0/4` | `0/4` (`18.36 tok/s`, Read 削減 `92.6%`) | **`18.74 tok/s`**, Read 削減 `92.5%` |
| `PHOTON（Leaf展開）` | `0/4` (`open_l2=0.25, leaf=8`) | **`4/4` 全項目正答** (**`18.08 tok/s`**, Read `9.71 MiB` / **87.2% 削減**, `open_l2=0.35, leaf=12`) | `8.16 tok/s`, Read 削減 `87.2%` |

## 6. ローカルAI開発・運用に向けた実践ガイドライン

ローカル環境のAIがPHOTONエンジン（`qwen4_35b_photon_engine_v2.py` / `qwen4_hip_kernels.py` 等）を改良・テスト・運用する際に押さえるべき技術ポイントです。

### 6.1 得意領域と注意点（ワークロード使い分け）

- **PHOTONが極めて有効なタスク**: 長文対話、長大ドキュメントの要約・構造把握、リポジトリ全体のコード文脈補助、限られたVRAM（8〜16 GiB級）での4K〜16K以上のコンテキスト維持、並列候補生成（Best-of-N / Multi-Query）。
- **Needle・精密検索時の推奨設定**: 圧縮専用モードでは窓外のランダムID検索が落ちるため、厳密抽出が必要なタスクでは **`--open_to_leaf` + `--open_l2_ratio 0.35` + `--open_leaf_blocks 12` + Hard-Anchor + NoPE 192次元ルーティング** を有効にする（実測で **4/4 正答・18.08 tok/s・KV Read 87.2% 削減** を両立）。

### 6.2 ローカル実装における主要チューニング・改良レバー

1. **チャンクプリフィル & Zero-Expand GQA Tiled BMM（HIP OOM 回避）**: 4K以上の長文プリフィル時は `prefill_chunk_size=256` と `logits_to_keep=1` に加え、ROCm Math SDPA での `enable_gqa=True` 展開（+112 MiB）を回避するタイル分割 GQA `torch.bmm` を使用する。
2. **Post-RoPE 位相打ち消し対策（NoPE次元ルーティング）**: RoPE適用済み次元（先頭64次元）を跨いでキーを圧縮すると回転位相が打ち消し合うため、NoPE次元（`dim 64..255`）で L2/L1 ルーティングおよびクエリ半径計算を一致させる（`--no_nope_routing` 時は全次元へフォールバック）。
3. **Hard-Anchor Atom とシャープな温度係数（`beta`）**: ブロック内の最も特異性の高いトークンをそのまま保持する Hard-Anchor Atom と鋭い温度（`beta=12.0`）を併用することで固有トークンの埋没を防ぐ。
4. **Leaf展開ブロック数と圧縮率のバランス**: 用途に応じて「要約・会話向け（圧縮専用、Read -92.5%）」と「検索・コード参照向け（Leaf展開拡大、Read -87.2%、Needle 4/4）」のプロファイルを切り替える設計が有効。

## 7. 一次情報・参考文献

- **ローカル実装リポジトリ**: https://github.com/Nao-png/Qwen-4-35B-A3B-PHOTON
- **富士通 プレスリリース（2026年12月4日・日本語原文）**: 計算資源制約を打破するAIアーキテクチャ「Fujitsu Kozuchi PHOTON」とモデル変換技術でTransformerのLLMを10倍高速化 — https://global.fujitsu/ja-JP/pr/news/2026/12/04-02
- **富士通 プレスリリース（2026年12月4日・英語原文）**: Fujitsu accelerates transformer-based LLMs up to 10x with new AI architecture and model conversion technology — https://global.fujitsu/en-global/pr/news/2026/12/04-02
- **富士通公式動画①（日本語・Kozuchi PHOTON解説）**: 新AIアーキテクチャ「Fujitsu Kozuchi PHOTON」 — https://www.youtube.com/watch?v=yn5zTHnoN7k
- **富士通公式動画②（英語・Kozuchi PHOTON解説）**: Fujitsu Kozuchi PHOTON: 10× Faster Parallel Processing for Secure and Efficient Generative AI — https://www.youtube.com/watch?v=K5Vxk0MWhQM
- **富士通公式動画③（英語・PHOTON 35B A3B解説）**: Fujitsu Kozuchi PHOTON 35B A3B — https://www.youtube.com/watch?v=NaLTUgHpBsc
- **富士通 研究技術トピックス（2026年6月24日・日本語原文）**: Transformerと比較し、GPU当たり最大475倍の出力トークン数を持つ新アーキテクチャを開発 — https://global.fujitsu/ja-JP/technology/research/article/topics/202606-photon-architecture
- **富士通 研究技術トピックス（2026年6月24日・英語原文）**: A Hierarchical Architecture Achieves Up to 475× Higher Output Tokens per GPU than Transformer — https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture
- **原論文（arXiv）**: Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai, *“PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation”*, arXiv:2512.20687 — https://arxiv.org/abs/2512.20687
- **ACL 2026 論文PDF**: https://aclanthology.org/2026.acl-long.1778.pdf
- **技術解説（TPM指標とトレードオフ分析）**: https://metelix.jp/column/fujitsu-photon-architecture-and-kv-cache-efficiency