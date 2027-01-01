# 層間 KV 共有

この追加教材では、KV キャッシュと組み合わせて層間 KV 共有（cross-layer KV sharing）を使ったときのメモリ節約効果を解説します。

&nbsp;
## はじめに

[../04_gqa](../04_gqa) では、複数のクエリヘッドが同じキーとバリューのヘッドを共有するグループ化クエリ・アテンション（Grouped-Query Attention、GQA）を解説しました。層間 KV 共有は、関連するアイデアをトランスフォーマーの層をまたいで適用するものです。

すべての層で新しくキーとバリューの射影を計算する代わりに、後半の層は初期の層から K/V テンソルを再利用します。各層は依然として独自のクエリを計算するため、層ごとに独自のアテンションパターンを形成できます。主なメモリ節約効果は、キャッシュに保存する K/V テンソルの数を減らすことから得られます。

このアイデアはクロスレイヤーアテンション（cross-layer attention）とも呼ばれます。Brandon *et al.* の [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981) で説明されています。Gemma 4 E2B と E4B は関連する共有 KV キャッシュの方式を使っており、そのためこの章の GQA、MLA、SWA の例に加えるのに有用な内容です。

&nbsp;

<img src="gemma4-kv-sharing.webp" alt="Cross-layer KV sharing" width="800px" />

&nbsp;

[Gemma 4](../../ch05/17_gemma4) では、KV 共有は GQA または MQA とスライディングウィンドウアテンションを組み合わせています。このフォルダーの簡略化した GPT の例では層間 KV 共有の部分だけを実装しているため、コードは主要な仕組みに集中したままです。

ここで使う単純化したルールは次のとおりです:

1. 初期の層は独自の K/V テンソルを計算してキャッシュします。
2. 後半の層は、より初期にある K/V を生成する層から直近の K/V テンソルを再利用します。
3. すべての層は依然として独自のクエリ射影を計算します。

これにより、コンテキスト長に伴って増加する K/V キャッシュの数が減ります。トレードオフとして、一部の層が独自の K/V 射影を得られなくなるため、モデルの容量が減ります。

&nbsp;
## KV 共有によるメモリ節約

通常の KV キャッシュのメモリは次のように計算されます:

bytes = batch_size x seqlen x head_dim x n_kv_heads x n_layers x 2 (K,V) x bytes_per_elem

層間 KV 共有では、`n_layers` を K/V を生成する層の数に置き換えます:

bytes = batch_size x seqlen x head_dim x n_kv_heads x n_kv_producing_layers x 2 (K,V) x bytes_per_elem

このフォルダーの [memory_estimator_kv_sharing.py](memory_estimator_kv_sharing.py) スクリプトを使えば、これをさまざまなモデル構成に当てはめられます:

```bash
# Gemma 4 E2B 相当の設定
uv run memory_estimator_kv_sharing.py \
  --context_length 131072 \
  --emb_dim 2048 \
  --n_heads 8 \
  --n_layers 35 \
  --n_kv_groups 1 \
  --n_kv_producing_layers 15 \
  --batch_size 1 \
  --dtype bf16

# Gemma 4 E4B 相当の設定
# uv run memory_estimator_kv_sharing.py \
#   --context_length 131072 \
#   --emb_dim 2560 \
#   --n_heads 8 \
#   --n_layers 42 \
#   --n_kv_groups 2 \
#   --n_kv_producing_layers 24 \
#   --batch_size 1 \
#   --dtype bf16

==== Config ====
context_length         : 131072
emb_dim                : 2048
n_heads                : 8
n_layers               : 35
n_kv_groups            : 1
n_kv_producing_layers  : 15
batch_size             : 1
dtype                  : bf16 (2 Bytes/elem)
head_dim               : 256
GQA n_kv_heads         : 1

==== KV-cache totals across all layers ====
MHA total KV cache        : 37.58 GB
GQA total KV cache        : 4.70 GB
MHA + KV sharing          : 16.11 GB
GQA + KV sharing          : 2.01 GB
Ratio (MHA / GQA+sharing) : 18.67x
Savings vs MHA            : 94.64%
```

ここで、`n_kv_groups` は KV ヘッドの数です。E2B 風の設定では KV ヘッドを 1 つ使い、E4B 風の設定では 2 つ使っており、下のプロットのプリセットと一致しています。

これは Gemma 4 E2B 風の設定です。35 層のうち 15 層が K/V を生成する層で、残りの層は以前の K/V テンソルを再利用します。E4B 風の設定では、対応する数は全 42 層、K/V を生成する層 24 層です。

節約効果を E2B 風と E4B 風の設定について下に示します。簡単のため、これらのプロットにはスライディングウィンドウアテンションによる追加の節約も含まれていません。

&nbsp;

<img src="kv_memory_mha_gqa_kvsharing_gemma4_e2b.webp" alt="KV-sharing memory savings for Gemma 4 E2B-like setup" width="800px" />

&nbsp;

<img src="kv_memory_mha_gqa_kvsharing_gemma4_e4b.webp" alt="KV-sharing memory savings for Gemma 4 E4B-like setup" width="800px" />

&nbsp;

類似のプロットは次のコマンドで再現できます:

```bash
uv run plot_memory_estimates_kv_sharing.py --preset gemma4_e2b
uv run plot_memory_estimates_kv_sharing.py --preset gemma4_e4b
```

&nbsp;
## KV 共有のコード例

このフォルダーの [gpt_with_kv_mha.py](gpt_with_kv_mha.py) と [gpt_with_kv_sharing.py](gpt_with_kv_sharing.py) スクリプトには、通常の MHA と層間 KV 共有のバリアントを比較するための実践的な例が含まれています。

実装の詳細を確認する最も簡単な方法は、[gpt_with_kv_mha.py](gpt_with_kv_mha.py) と [gpt_with_kv_sharing.py](gpt_with_kv_sharing.py) のファイル差分を調べることです。差分で KV 共有の変更点が際立つよう、コメントは意図的に似た内容に保っています。

このモデルは学習されていないため、意味のないテキストを生成することに注意してください。ただし、第5章から第7章の標準的な GPT モデルの代わりにそのまま差し替えて学習させることもできます。

また、この実装では[別の追加教材](../03_kv-cache)で解説した KV キャッシュを使っているため、メモリ節約の効果がより顕著になります。

```bash
uv run gpt_with_kv_mha.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768
```

```bash
uv run gpt_with_kv_sharing.py \
--max_new_tokens 32768 \
--n_heads 24 \
--n_layers 12 \
--emb_dim 768 \
--n_kv_producing_layers 6
```

この小さな GPT の構成では、モデル全体には同じフィードフォワード層と出力ヘッドが依然として含まれています。主なメモリの違いは、キャッシュに K/V テンソルを保存するアテンション層の数にあります。
