# マルチヘッド潜在アテンション（Multi-Head Latent Attention、MLA）

この追加教材では、通常のマルチヘッドアテンション（Multi-Head Attention、MHA）の代わりにマルチヘッド潜在アテンション（Multi-Head Latent Attention、MLA）を使ったときのメモリ節約効果を解説します。

&nbsp;
## はじめに

[../04_gqa](../04_gqa) では、MHA の計算効率を改善するための工夫として、グループ化クエリ・アテンション（Grouped-Query Attention、GQA）を解説しました。また、（[GQA の原論文](https://arxiv.org/abs/2305.13245) や [Llama 2 の論文](https://arxiv.org/abs/2307.09288) にあるような）アブレーション（ablation）研究では、GQA が LLM のモデリング性能の点で標準的な MHA と同等に動作することが示されています。

一方、[DeepSeek V2、V3、R1](https://arxiv.org/abs/2412.19437) で使われているマルチヘッド潜在アテンション（Multi-Head Latent Attention、MLA）は、KV キャッシュ（KV cache）と特に相性のよい、別のメモリ節約戦略を提供します。GQA のようにキー（key）とバリュー（value）のヘッド（head）を共有するのではなく、MLA はキーとバリューのテンソル（tensor）をより低次元の空間に圧縮してから KV キャッシュに保存します。

下の図に示すように、推論時には、これらの圧縮されたテンソルを使用前に元のサイズへ射影して戻します。これにより行列乗算が 1 回増えますが、メモリ使用量を削減できます。

&nbsp;

![MLA](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/1.webp)

&nbsp;

（補足すると、クエリも圧縮されますが、圧縮されるのは学習時のみで、推論時ではありません。）

ちなみに、先ほど述べたように、MLA は DeepSeek V3 で新しく登場したものではありません。[前身の DeepSeek V2](https://arxiv.org/abs/2405.04434) もすでに MLA を使っていた（むしろ導入したのは V2 です）からです。また、V2 の論文には興味深いアブレーション研究がいくつか含まれており、DeepSeek チームが GQA ではなく MLA を選んだ理由を説明している可能性があります（下の図を参照）。

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/2.webp" alt="GQA" width="500px" />

&nbsp;

上の図に示されているように、GQA は MHA よりも性能が劣るように見える一方、MLA は MHA よりもよいモデリング性能を示しています。DeepSeek チームが GQA ではなく MLA を選んだのは、おそらくこのためでしょう。（MLA と GQA の「トークン（token）あたりの KV キャッシュ」の節約量の比較も見てみたかったところです！）

この節をまとめると、次のアーキテクチャー構成要素に進む前に言えるのは、MLA が KV キャッシュのメモリ使用量を減らしつつ、モデリング性能の点では MHA をわずかに上回ることもある、巧妙な手法だということです。

&nbsp;
## MLA によるメモリ節約

メモリの節約は主に KV の保存領域に現れます。KV の保存サイズは次の式で計算できます:

bytes ≈ batch_size × seqlen × n_layers × latent_dim × bytes_per_elem

これに対し、MHA の KV キャッシュのメモリは次のように計算されます:

bytes ≈ batch_size × seqlen × n_layers × embed_dim × 2 (K,V) × bytes_per_elem

つまり、MLA では、前述の図に示したように、完全なキーとバリューのベクトルの代わりに圧縮された潜在表現（latent representation）だけを保存するため、「embed_dim × 2 (K,V)」を「latent_dim」に減らしています。



このフォルダーの [memory_estimator_mla.py](memory_estimator_mla.py) スクリプトを使えば、さまざまなモデル構成に当てはめて、MLA を MHA の代わりに使うことでどの程度メモリを節約できるか確認できます:

```bash
➜ uv run memory_estimator_mla.py \
  --context_length 8192 \
  --emb_dim 2048 \
  --n_heads 24 \
  --n_layers 48 \
  --n_kv_groups 4 \
  --batch_size 1 \
  --dtype bf16 \
  --latent_dim 1024
==== Config ====
context_length   : 8192
emb_dim          : 2048
n_heads          : 24
n_layers         : 48
n_kv_groups      : 4
latent_dim       : 1024
batch_size       : 1
dtype            : bf16 (2 Bytes/elem)
head_dim         : 86
GQA n_kv_heads   : 4

==== KV-cache totals across all layers ====
MHA total KV cache  : 3.25 GB
GQA total KV cache  : 0.54 GB
MLA total KV cache  : 0.81 GB
Ratio (MHA / GQA)   : 6.00x
Savings (GQA vs MHA): 83.33%
Ratio (MHA / MLA)   : 4.03x
Savings (MLA vs MHA): 75.19%
```

この例では、MLA はキャッシュを約 75% 削減し、KV ヘッドが 4 つの GQA は約 83% 削減しています。潜在次元（latent dimension）は慎重に選ぶ必要があるハイパーパラメーター（hyperparameter）で、`latent_dim` を小さくしすぎるとモデリング性能が低下する可能性があります。同様に、GQA で KV ヘッド数を減らすとメモリは節約できますが、モデルの品質に影響する可能性があります。

`latent_dim` の値ごとに、コンテキスト長（context length）を変数として MLA を MHA の代わりに使ったときの節約量をさらに示したのが、下のプロットです:

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/mla-memory/3.webp?2" alt="GQA" width="500px" />

&nbsp;

このプロットは `uv run plot_memory_estimates_mla.py` で再現できます。

&nbsp;
## MLA のコード例

このフォルダーの [gpt_with_kv_mha.py](gpt_with_kv_mha.py) と [gpt_with_kv_mla.py](gpt_with_kv_mla.py) スクリプトでは、GPT モデルの実装において MHA と MLA のメモリ使用量を比較する実践的な例を提供しています。

ここでの MLA のコードは、[https://huggingface.co/bird-of-paradise/deepseek-mla](https://huggingface.co/bird-of-paradise/deepseek-mla) の実装に着想を得ています。

なお、MLA は [GQA](../04_gqa) と組み合わせて使うこともできますが、簡潔にするため、ここでは行っていません。（現時点で、そうしている有名な LLM を私は知りません。）

このモデルは学習されていないため、意味のないテキストを生成することに注意してください。ただし、第5章から第7章の標準の GPT モデルのドロップイン代替（drop-in replacement）として使用し、学習させることもできます。

最後に、この実装では[別の追加教材](../03_kv-cache)で解説している KV キャッシュを使っているため、メモリ節約の効果がより顕著になります。

```bash
uv run gpt_with_kv_mha.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768

...

Time: 453.81 sec
72 tokens/sec
Max memory allocated: 1.54 GB
```

```bash
uv run gpt_with_kv_mla.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768 \
--latent_dim 192 # (768×2)/192 = 8倍の圧縮

...

Time: 487.21 sec
67 tokens/sec
Max memory allocated: 0.68 GB
```

上記のプロットほど大きな節約が見られない理由は 2 つあります:

1. モデルが妥当な時間内に生成を終えられるよう、より小さな構成を使っているためです。
2. より重要なのは、ここではアテンション機構だけでなくモデル全体を見ているためです。モデル内の全結合層（fully-connected layers）がメモリの大部分を占めています（ただし、これは別の分析のテーマです）。
