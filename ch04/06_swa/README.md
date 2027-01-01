# スライディングウィンドウアテンション（Sliding Window Attention、SWA）

この追加教材では、通常のマルチヘッドアテンション（Multi-Head Attention、MHA）の代わりにスライディングウィンドウアテンション（Sliding Window Attention、SWA）を使ったときのメモリ節約効果を解説します。



&nbsp;
## はじめに

スライディングウィンドウアテンション（SWA）とは何でしょうか。通常の自己アテンション（self-attention）は、各系列要素がほかのすべての系列要素にアクセスできるため、*グローバル（global）*なアテンション機構と考えることができます。それに対して SWA は、現在のクエリ位置の周囲にコンテキストサイズを制限するため、*ローカル（local）*なアテンションと考えることができます。これを示したのが下の図です。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/swa-memory/1.webp?2" alt="Sliding Window Attention" width="500px" />

上の図に示すように、SWA ではすべての過去トークンにアテンションするのではなく、各トークンは自身の位置の周囲にある固定サイズのローカルウィンドウだけにアテンションします。この局所的なアテンションにより、KV キャッシュ（KV cache）のサイズを大幅に削減できます。

このはじめにの残りの部分では、[Gemma 3](https://arxiv.org/abs/2503.19786) を題材に SWA を解説します。Gemma 3 は [../../ch05/12_gemma3](../../ch05/12_gemma3) でゼロから実装しています。

スライディングウィンドウアテンションは、もともと [2020 年の LongFormer の論文](https://arxiv.org/abs/2004.05150)で導入されました。ここで Google の Gemma モデルに注目しているのは、Gemma がオープンウェイトの優れたモデルであり、最近の高性能なモデルでもスライディングウィンドウアテンションが実用的な手法であることを示しているからです。

[Gemma 2](https://arxiv.org/abs/2408.00118) は、ローカル（スライディングウィンドウ）アテンション層とグローバルアテンション層を 1:1 の比率で組み合わせたハイブリッド方式を採用していました。各トークンは 4 k トークンのコンテキストウィンドウにアテンションできました。この 1:1 のハイブリッド構成は、効率とグローバルなコンテキストモデリングのバランスを取るためです。というのも、ローカルアテンションだけを使う LLM では、制約が強すぎる可能性があるからです。

その後、[Gemma 3](https://arxiv.org/abs/2503.19786) は効率化をさらに推し進めました。スライディングウィンドウ層とフルアテンション層の比率を 5:1 とし、ローカルアテンション層 5 層ごとにグローバル層を 1 層配置しています。加えて、スライディングウィンドウのサイズを Gemma 2 の 4096 トークンから Gemma 3 では 1024 トークンに縮小しました。

興味深いことに、Gemma 3 の技術レポートに含まれるアブレーション（ablation）研究によると、これらの変更はモデル全体の品質にほとんど影響を与えていません。つまり、スライディングウィンドウアテンションによって得られるメモリと計算量の大幅な節約は、モデリング性能の低下をほとんど伴いません。



&nbsp;
## スライディングウィンドウアテンション（SWA）によるメモリ節約

メモリの節約は主に KV の保存領域に現れます。KV の保存サイズは次の式で計算できます:

bytes ≈ batch_size × seqlen × (embed_dim / n_heads) × n_layers × 2 (K,V) × bytes_per_elem × n_kv_heads

SWA を使う場合、上の系列長（seqlen）を `min(seqlen, W)` に置き換えます。ここで W はウィンドウサイズです。W より長い系列では、KV キャッシュはフルアテンションのキャッシュの `W / seqlen` の割合になります。（簡単のため、ここではすべての層でスライディングウィンドウアテンションが使われると仮定しています。）

このフォルダーの [memory_estimator_swa.py](memory_estimator_swa.py) スクリプトを使えば、さまざまなモデル構成に当てはめて、SWA を MHA の代わりに使うことでどの程度メモリを節約できるか確認できます:

```bash
➜ uv run memory_estimator_swa.py \
  --emb_dim 4096 --n_heads 32 --n_layers 32 \
  --context_length 32768 --n_kv_groups 4 \
  --batch_size 1 --dtype bf16 \
  --sliding_window_size 1024 --swa_ratio "5:1"
==== Config ====
context_length         : 32768
sliding_window_size    : 1024
emb_dim                : 4096
n_heads                : 32
n_layers               : 32
n_kv_groups            : 4
batch_size             : 1
dtype                  : bf16 (2 Bytes/elem)
head_dim               : 128
GQA n_kv_heads         : 4
Effective SWA window W : 1024
Layer ratio (SWA:Full) : 5:1 -> 27 SWA, 5 Full

==== KV-cache totals across all layers ====
MHA KV total           : 17.18 GB
GQA KV total           : 2.15 GB
MHA + SWA (ratio 5:1)  : 3.14 GB
GQA + SWA (ratio 5:1)  : 0.39 GB
```

Gemma 3 では、SWA を GQA と組み合わせて使っていることに注意してください。

MHA の代わりに SWA を使ったときの節約効果は、さまざまなコンテキスト長について下のプロットでも示されています:

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/swa-memory/4.webp?2" alt="SWA" width="800px" />

&nbsp;

このプロットは次のコマンドで再現できます:

```bash
uv run plot_memory_estimates_swa.py \
  --emb_dim 4096 --n_heads 48 --n_layers 36 \
  --batch_size 1 --dtype bf16 \
  --sliding_window_size 2048 --swa_ratio "5:1"
```



&nbsp;
## SWA のコード例

このフォルダーの [gpt_with_kv_mha.py](gpt_with_kv_mha.py) と [gpt_with_kv_swa.py](gpt_with_kv_swa.py) スクリプトには、GPT モデルの実装を題材に、MHA と SWA のメモリ使用量を比較するための実践的な例が含まれています。

前述したように、SWA は MLA や GQA と組み合わせることもできますが、簡単のためここでは行っていません。

このモデルは学習されていないため、意味のないテキストを生成することに注意してください。ただし、第5章から第7章の標準的な GPT モデルの代わりにそのまま差し替えて学習させることもできます。

また、この実装では[別の追加教材](../03_kv-cache)で解説した KV キャッシュを使っているため、メモリ節約の効果がより顕著になります。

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
uv run gpt_with_kv_swa.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768 \
--sliding_window_size 1024 \
--sliding_window_stride 5   # Gemma 3 と同様

...

Time: 514.38 sec
63 tokens/sec
Max memory allocated: 0.63 GB
```

上のプロットほどの大きな節約効果が見られない理由は 2 つあります:

1. モデルが妥当な時間内に生成を終えられるよう、より小さい構成を使っているためです。
2. さらに重要な点として、ここではアテンション機構だけでなくモデル全体を見ているためです。モデル内の全結合層がメモリの大部分を占めています（ただし、これは別の分析で扱うべき話題です）。
