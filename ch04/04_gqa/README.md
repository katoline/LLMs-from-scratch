# グループ化クエリ・アテンション（Grouped-Query Attention、GQA）

この追加教材では、通常のマルチヘッドアテンション（Multi-Head Attention、MHA）の代わりにグループ化クエリ・アテンション（Grouped-Query Attention、GQA）を使ったときのメモリ節約効果を解説します。

&nbsp;
## はじめに

ここ数年で、グループ化クエリ・アテンション（Grouped-Query Attention、GQA）は、マルチヘッドアテンション（Multi-Head Attention、MHA）に代わる、計算量とパラメーター数により効率的な新しい標準的な選択肢となりました。ただし、GQA 自体は新しいものではなく、2023 年の論文 [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) にさかのぼります。また、懐かしの Llama 2 シリーズでも、より大きなバリエーションに使われていました。

GQA を簡単にまとめます。MHA では各ヘッド（head）が独自のキー（key）とバリュー（value）のセットを持ちますが、GQA ではメモリ使用量を減らすために、複数のヘッドをグループにまとめ、同じキーとバリューの射影（projection）を共有します。

たとえば、下の図にも示すように、キー・バリューのグループが 3 つ、アテンションヘッドが 6 つある場合、ヘッド 1 と 2 が 1 つのキーとバリューのセットを共有し、ヘッド 3 と 4、ヘッド 5 と 6 がそれぞれ別のセットを共有します。

&nbsp;

![GQA](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gqa-memory/1.webp?1)

&nbsp;

このようにキーとバリューを共有することで、キーとバリューの計算回数の合計が減り、メモリ使用量の削減と効率の向上につながります。

まとめると、GQA の中心的な考え方は、キーとバリューのヘッドを複数のクエリ（query）ヘッド間で共有することで、キーとバリューのヘッド数を減らすことです。これにより、(1) モデルのパラメーター数が減り、(2) 推論（inference）時に KV キャッシュ（KV cache）へ保存・取得するキーとバリューが減るため、キーとバリューのテンソルに使うメモリ帯域（memory bandwidth）が削減されます。

GQA は主に MHA の計算効率を改善するための工夫ですが、アブレーション（ablation）研究（[GQA の原論文](https://arxiv.org/abs/2305.13245) や [Llama 2 の論文](https://arxiv.org/abs/2307.09288) にあるようなもの）では、LLM のモデリング性能の点で標準的な MHA と同等に動作することが示されています。

ただし、これはキー・バリューのグループ数を慎重に選ぶことが前提です。すべてのアテンションヘッドが 1 つのキー・バリューグループを共有する極端なケースはマルチクエリ・アテンション（multi-query attention）と呼ばれ、メモリ使用量はさらに劇的に減りますが、モデリング性能が低下する可能性があります。（反対の極端なケースとして、キー・バリューのグループ数をクエリヘッド数と同じにすると、標準のマルチヘッドアテンションに戻ります。）

&nbsp;
## GQA によるメモリ節約

メモリの節約は主に KV の保存領域に現れます。KV の保存サイズは次の式で計算できます:

bytes ≈ batch_size × seqlen × (embed_dim / n_heads) × n_layers × 2 (K,V) × bytes_per_elem × n_kv_heads

ここで、`n_kv_heads` はキー・バリューのヘッド数であり、コードでは `n_kv_groups` で指定する値です（`n_heads` 個のクエリヘッドのそれぞれが、`n_kv_groups` 個のキー・バリューヘッドのいずれかに割り当てられます）。したがって、`n_kv_groups=1` はマルチクエリ・アテンションに対応し、`n_kv_groups=n_heads` で標準のマルチヘッドアテンションに戻ります。

このフォルダーの [memory_estimator_gqa.py](memory_estimator_gqa.py) スクリプトを使えば、さまざまなモデル構成に当てはめて、GQA を MHA の代わりに使うことでどの程度メモリを節約できるか確認できます:

```bash
➜ uv run memory_estimator_gqa.py \
  --emb_dim 4096 --n_heads 32 --n_layers 32 \
  --context_length 32768 --n_kv_groups 4 \
  --batch_size 1 --dtype bf16
==== Config ====
context_length   : 32768
emb_dim          : 4096
n_heads          : 32
n_layers         : 32
n_kv_groups      : 4
batch_size       : 1
dtype            : bf16 (2 Bytes/elem)
head_dim         : 128
GQA n_kv_heads   : 4

==== KV-cache totals across all layers ====
MHA total KV cache  : 17.18 GB
GQA total KV cache  : 2.15 GB
Ratio (MHA / GQA)   : 8.00x
Savings (GQA vs MHA): 87.50%
```

キー・バリューのグループサイズごとに、コンテキスト長（context length）を変数として GQA を MHA の代わりに使ったときの節約量をさらに示したのが、下のプロットです:

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gqa-memory/3.webp?4" alt="GQA" width="500px" />

&nbsp;

このプロットは `uv run plot_memory_estimates_gqa.py` で再現できます。

&nbsp;
## GQA のコード例

このフォルダーの [gpt_with_kv_mha.py](gpt_with_kv_mha.py) と [gpt_with_kv_gqa.py](gpt_with_kv_gqa.py) スクリプトでは、GPT モデルの実装において MHA と GQA のメモリ使用量を比較する実践的な例を提供しています。

なお、GQA は [Llama 3](../../ch05/07_gpt_to_llama)、[Gemma 3](../../ch05/12_gemma3)、[Qwen3](../../ch05/11_qwen3) の追加教材でも使われています。ただし、簡潔にするため、このフォルダーのコードスクリプトでは、従来 GQA を使っていなかった GPT アーキテクチャーを変更しています。

このモデルは学習されていないため、意味のないテキストを生成することに注意してください。ただし、第5章から第7章の標準の GPT モデルのドロップイン代替（drop-in replacement）として使用し、学習させることもできます。

また、この実装では[別の追加教材](../03_kv-cache)で解説している KV キャッシュを使っているため、メモリ節約の効果がより顕著になります。

```bash
uv run gpt_with_kv_mha.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12

...

Time: 453.81 sec
72 tokens/sec
Max memory allocated: 1.54 GB
```

```bash
uv run gpt_with_kv_gqa.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--n_kv_groups 4

...

Time: 516.33 sec
63 tokens/sec
Max memory allocated: 0.63 GB
```

上記のプロットほど大きな節約が見られない理由は 2 つあります:

1. モデルが妥当な時間内に生成を終えられるよう、より小さな構成を使っているためです。
2. より重要なのは、ここではアテンション機構だけでなくモデル全体を見ているためです。モデル内の全結合層（fully-connected layers）がメモリの大部分を占めています（ただし、これは別の分析のテーマです）。
