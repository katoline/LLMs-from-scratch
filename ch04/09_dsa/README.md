# DeepSeek スパースアテンション（DeepSeek Sparse Attention、DSA）

この追加教材では、[DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) で導入され、実験的な [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) リリースで最初に公開された DeepSeek スパースアテンション（DeepSeek Sparse Attention、DSA）機構を実装します。

下の概要は、[From DeepSeek V3 to V3.2: Architecture, Sparse Attention, and RL Updates](https://magazine.sebastianraschka.com/p/technical-deepseek) にある DSA の議論に沿っています。

&nbsp;
## はじめに

標準的な因果的自己アテンション（causal self-attention）は、各クエリについてすべての過去トークンにアテンションし、系列長 L に対して O(L²) の計算量と O(L) の KV キャッシュの増加を生み出します。

[スライディングウィンドウアテンション（Sliding Window Attention、SWA）](../06_swa) は、アテンションを固定のローカルウィンドウに制限することでこのコストを大幅に削減できることをすでに示しました。SWA では、各クエリトークンは近くの過去トークンの局所的な範囲だけにアテンションします。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/09.png" alt="Sliding window attention" width="800px" />

*図 1. スライディングウィンドウアテンションは、各クエリトークンを固定のローカルなコンテキストウィンドウに制限します。*

&nbsp;

DSA は、過去トークンの部分集合だけにアテンションするという同じ大きな考え方を使います。ただし、固定のウィンドウを学習による選択機構に置き換えます。各クエリトークンについて、モデルが候補となる過去トークンにスコアを付け、最も関連性の高いものだけを残します。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/10.png" alt="DeepSeek Sparse Attention selected-token pattern" width="800px" />

*図 2. DeepSeek スパースアテンションは、各クエリトークンについて学習された過去トークンの部分集合を選択します。*

&nbsp;

### アーキテクチャーの概要

DSA は標準的なアテンションの上に 2 つのコンポーネントを追加します。

**1. ライトニングインデクサー（Lightning Indexer）**

各クエリトークン $t$ と候補となるすべての過去トークン $s$ について、インデクサーはスカラーの関連性スコアを計算します。この実装では、参照コードにあるスケール係数を明示しています:

$$I_{t,s} = \sum_{j=1}^{H_I} \frac{w_{t,j}}{\sqrt{H_I}} \cdot \text{ReLU}\left(\frac{q_{t,j} \cdot k_s}{\sqrt{d_I}}\right)$$

ここで:
- $H_I$ は軽量なインデックスヘッドの数です。
- $q_{t,j}$ は、トークン $t$ とヘッド $j$ に対するインデクサーのクエリベクトルです。
- $k_s$ は、過去トークン $s$ に対する共有のインデクサーのキーベクトルです。
- $w_{t,j}$ は、$1 / \sqrt{H_I}$ でスケールされた、学習されるヘッドごとのゲートです。

ReLU は負のドット積の寄与をゼロにし、ゲート付きの和がインデックスヘッド全体を集約して、過去トークンごとに単一の関連性スコアを作ります。

完全な DeepSeek モデルでは、インデクサーはマルチヘッド潜在アテンション（Multi-Head Latent Attention、MLA）による圧縮されたトークン表現を扱います。このフォルダーでは GPT の実装をより単純に保ち、通常の隠れ状態からインデクサーのクエリとキーを計算します。

**2. トークンセレクター（Token Selector）**

すべてのインデクサーのスコアを計算した後、スコア上位 K 個の位置だけを残します。それ以外の位置は標準的なソフトマックスの*前に* −∞ にマスクされるため、モデルは実質的に $k \ll L$ 個のトークンだけにアテンションします。

最終的な疎性（sparsity）はインデクサーの ReLU から生まれるわけではありません。スコアは複数のインデックスヘッドにわたって合計されるため、最終的なスコアのほとんどは依然としてゼロでない可能性があります。トークンセレクターが上位 K 個の位置だけを残すことで疎なパターンを作ります。

本番環境で融合（fused）された実装では、これによりアテンションの計算量を O(L²) から O(L·k) に下げられます。ここでの実装は標準的な密なアテンションスコア行列を保持し、ソフトマックスの前に DSA で選択された上位 K 個のマスクを適用します。これにより選択のロジックを調べやすくなっていますが、融合カーネルによる計算量の節約は得られません。

下の図に流れをまとめています。ライトニングインデクサーが候補トークンにスコアを付け、セレクターが上位 K 個の位置を残し、結果として得られるマスクが通常のアテンションのソフトマックスを制限します。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/11.png" alt="DeepSeek Sparse Attention flowchart" width="700px" />

*図 3. DSA はまず候補トークンにスコアを付け、次に最終的なアテンションマスクのために上位 K 個のトークンを残します。*

&nbsp;
## 実装

`gpt_with_kv_dsa.py` は次を提供します:

| クラス | 説明 |
|---|---|
| `LightningIndexer` | 過去トークンの関連性を測る軽量なマルチヘッドスコアラーです。 |
| `MultiHeadAttentionWithDSA` | DSA の疎なマスクとオプションの KV キャッシュを備えた標準的な MHA です。 |
| `GPTModel` | `MultiHeadAttentionWithDSA` に差し替えた GPT スタイルのモデルです。 |

この実装はこのリポジトリのほかの追加教材のスタイルに従っており、スタンドアロンのスクリプトとして実行できます。小さな GPT スタイルのモデルで DSA 機構を調べられるようにすることが目的です。DeepSeek の完全な MLA スタック、融合された疎カーネル、デプロイ固有の最適化は実装していません。

&nbsp;
## 使い方

```bash
uv run gpt_with_kv_dsa.py \
  --emb_dim 768 \
  --n_heads 12 \
  --n_layers 12 \
  --max_new_tokens 200 \
  --index_n_heads 4 \
  --index_head_dim 64 \
  --topk 64
```

主な引数:

| 引数 | デフォルト | 説明 |
|---|---|---|
| `--index_n_heads` | 4 | 軽量なインデクサーヘッドの数（H_I）です。 |
| `--index_head_dim` | 64 | 各インデクサーヘッドの次元です。 |
| `--topk` | 64 | 各クエリがアテンションするトークン数（k）です。短い系列では系列長で上限が設けられます。 |

&nbsp;
## DeepSeek V3.2 との関係

フルスケールの DeepSeek-V3.2 モデルは、DSA とともにマルチヘッド潜在アテンション（MLA、[../05_mla](../05_mla) を参照）を使い、インデクサーのクエリは生の入力ではなく共有の圧縮された潜在表現から導かれます。DeepSeek-V3.2 は、DSA が最初に導入・検証された DeepSeek-V3.2-Exp と同じアーキテクチャーを使っています。

ここでは重要な選択の考え方を再現しています。安価な学習可能なドット積スコアラーが、アテンションのソフトマックスの前に各クエリを最も関連性の高いトークンに制限します。

下に報告されている推論コストの比較は、長いコンテキストでのデプロイにおいて DSA がなぜ重要かという文脈を理解するのに役立ちます。節約効果は本番環境のカーネルとサービング基盤に依存するため、この図はこのフォルダーの教育用実装のベンチマークと解釈すべきではありません。

&nbsp;

<img src="https://sebastianraschka.com/images/blog/2025/technical-deepseek/19.png" alt="Inference cost comparison for DeepSeek Sparse Attention" width="800px" />

*図 4. 長いコンテキストのサービングにおいて DSA によって報告された推論コストの節約効果です。出典は [DeepSeek V3.2 技術レポート](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf)です。*

&nbsp;
## 参考文献

- DeepSeek V3.2 技術レポート: https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf
- DeepSeek V3.2-Exp モデルカードと参照コード: https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp
- Sebastian Raschka の "From DeepSeek V3 to V3.2: Architecture, Sparse Attention, and RL Updates": https://magazine.sebastianraschka.com/p/technical-deepseek
