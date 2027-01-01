# 混合エキスパート（Mixture of Experts、MoE）

この追加教材では、通常のフィードフォワード（feed-forward、FFN）層の代わりに混合エキスパート（Mixture-of-Experts、MoE）層を使ったときの（トークンあたりの）メモリ節約効果を解説します。



&nbsp;
## はじめに

MoE の中心的な考え方は、トランスフォーマーブロック内の各フィードフォワードモジュールを複数のエキスパート層に置き換えることです。ここで各エキスパート層もフィードフォワードモジュールです。つまり、下の図のように、1 つのフィードフォワードブロックを複数のフィードフォワードブロックに置き換えます。



&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/1.webp" alt="SWA" width="800px" />

トランスフォーマーブロック内のフィードフォワードブロック（上の図では濃い灰色のブロック）は、通常、モデルの全パラメーターのうち大きな割合を占めます。（トランスフォーマーブロック、ひいてはフィードフォワードブロックは LLM 内で何度も繰り返されます。DeepSeek-V3 の場合は 61 回です。）

そのため、*1 つの*フィードフォワードブロックを（MoE 構成で行うように）*複数の*フィードフォワードブロックに置き換えると、モデルの総パラメーター数は大きく増加します。しかし重要な工夫は、すべてのトークンについてすべてのエキスパートを使う（「アクティブ化する」）わけではないという点です。代わりに、ルーター（router）がトークンごとにごく一部のエキスパートだけを選択します。

一度に少数のエキスパートしかアクティブにならないため、MoE モジュールは、常にすべてのパラメーターを使う*密（dense）*なモジュールに対して、しばしば*疎（sparse）*と呼ばれます。一方で、MoE によって総パラメーター数が大きくなることで LLM の容量（capacity）が増し、学習中により多くの知識を取り込めるようになります。疎であるおかげで、すべてのパラメーターを同時に使うわけではないため、推論も効率的に保たれます。

たとえば、DeepSeek-V3 は MoE モジュールごとに 256 個のエキスパートを持ち、総パラメーター数は 6710 億です。しかし推論中にアクティブになるのは一度に 9 個のエキスパートだけです（共有エキスパート 1 個と、ルーターが選択した 8 個）。これは、推論の各ステップで全 6710 億パラメーターではなく、わずか 370 億パラメーターが使われることを意味します。

DeepSeek-V3 の MoE 設計の特徴の 1 つは、共有エキスパート（shared expert）を使っていることです。これは、すべてのトークンに対して常にアクティブになるエキスパートです。このアイデアは新しいものではなく、[2022 年の DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) や [2024 年の DeepSeek MoE](https://arxiv.org/abs/2401.06066) の論文ですでに導入されていました。

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/3.webp?1" alt="MoE shared expert" width="500px" />

（[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) の論文から引用した注釈付きの図です。）

&nbsp;

共有エキスパートを持つことの利点は、[DeepSpeed-MoE の論文](https://arxiv.org/abs/2201.05596)で最初に指摘されました。そこでは、共有エキスパートがない場合と比べてモデリング性能全体が向上することが示されています。これはおそらく、共通または反復的なパターンを複数の個別エキスパートがそれぞれ学習する必要がなくなり、より専門的なパターンを学習する余地が広がるためです。

&nbsp;
## 混合エキスパート（MoE）によるメモリ節約

MoE モデルでのメモリ節約は、主にアクティベーションの保存量と計算量の削減から生まれます。通常の（密な）フィードフォワード層（FFN）では、すべてのトークンが中間次元の全体をアクティブにします。

それに対して MoE 層は、各トークンを少数のエキスパートの部分集合（たとえば `num_experts` のうち `top_k` 個）だけに通します。

MoE 層を使う場合、トークンごとにアクティブになるのは `top_k` 個のエキスパートだけなので、実効的なメモリ量（および計算量）は、同じ総容量の密な FFN に対しておおよそ `top_k / num_experts` 倍にスケールします。

このフォルダーの [memory_estimator_moe.py](memory_estimator_moe.py) スクリプトを使えば、さまざまなモデル構成に当てはめて、MoE を FFN の代わりに使うことでどの程度メモリを節約できるか確認できます（これは 1 つのトランスフォーマーブロックに対する結果であり、全体の節約量を得るにはモデル内のトランスフォーマーブロックの数を掛けてください）:

```bash
uv run memory_estimator_moe.py --emb_dim 7168 --hidden_dim 14336 --ffn_type swiglu \
  --num_experts 8 --top_k 2 --match_dense 
==== Config ====
emb_dim                : 7168
hidden_size            : 14336
ffn_type               : swiglu
num_experts            : 8
top_k                  : 2
dtype                  : bf16 (2 Bytes/elem)
match_dense            : True

==== Model weights (parameters) ====
Dense FFN params       : 308,281,344 (0.62 GB)
Per-expert params      : 38,535,168 (0.08 GB)
Router params          : 57,344 (0.00 GB)
MoE TOTAL params       : 308,338,688 (0.62 GB)
MoE ACTIVE/Token       : 77,127,680 (0.15 GB)
moe_hidden_size        : 1792
```

上の結果から、入力/出力次元（`emb_dim`）が 7,168、中間サイズ（`hidden_dim`）が 14,336 の FFN では、この層に約 308M 個のパラメーターがあり、それらすべてが順伝播（forward pass）でアクティブになることがわかります。

ここで、ほぼ同じ総パラメーター数（約 308M）で、8 個のエキスパートのうち 2 個をアクティブにする MoE 層を使うと、順伝播ごとにアクティブになるパラメーターは約 77M 個だけになります。

さらに、総パラメーター数をほぼ一定に保ち、トークンごとにアクティブにするエキスパート数を同じにしたままエキスパート数を増やすと、アクティブになるパラメーター数は減っていきます。下のプロットではトークンあたり 8 個のアクティブなエキスパートを使っているため、8 個のエキスパートから始まっています。

&nbsp;

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/moe-memory/2.webp?1" alt="Dense and MoE parameter counts with eight active experts per token" width="500px" />



&nbsp;

このプロットは次のコマンドで再現できます:

```bash
uv run plot_memory_estimates_moe.py \
    --emb_dim 7168 \
    --hidden_dim 28672 \
    --ffn_type swiglu \
    --top_k 8 \
    --save ffn_vs_moe.png
```



&nbsp;
## MoE のコード例

このフォルダーの [gpt_with_kv_ffn.py](gpt_with_kv_ffn.py) と [gpt_with_kv_moe.py](gpt_with_kv_moe.py) スクリプトには、GPT モデルの実装を題材に、通常の FFN と MoE のメモリ使用量を比較するための実践的な例が含まれています。どちらのスクリプトも、このページの最初の図に示した [SwiGLU](https://arxiv.org/abs/2002.05202) フィードフォワードモジュールを使っていることに注意してください（GPT-2 は従来 GELU を使っています）。

**注意: このモデルは学習されていないため、意味のないテキストを生成します。学習済みの MoE は、[../../ch05/11_qwen3/standalone-qwen3-moe-plus-kvcache.ipynb](../../ch05/11_qwen3/standalone-qwen3-moe-plus-kvcache.ipynb) の追加教材にあります。**



まず、通常の FFN でモデルを実行してみましょう:


```bash
uv run gpt_with_kv_ffn.py \
--max_new_tokens 1024 \
--n_heads 16 \
--n_layers 12 \
--emb_dim 4096 \
--hidden_dim 32768

...
Avg FFN time/call: 0.759 ms
Avg FFN mem delta/call: 0.19 MB (max 0.75 MB)
...
Time: 25.13 sec
40 tokens/sec
Max memory allocated: 11.47 GB
```

MoE と公平に比較するには、エキスパートのサイズを小さくする必要があります。たとえば 32 個のエキスパートを使うのであれば、`--hidden_dim 32768/32` と設定します:


```bash
uv run gpt_with_kv_moe.py \
--max_new_tokens 1024 \
--n_heads 16 \
--n_layers 12 \
--emb_dim 4096 \
--hidden_dim 1024 \
--num_experts 32 \
--num_experts_per_tok 2

...
Avg MoE FF time/call: 1.555 ms
Avg MoE FF mem delta/call: 0.04 MB (max 0.11 MB)
...
Time: 35.11 sec
29 tokens/sec
Max memory allocated: 11.48 GB
```

密なフィードフォワード層は、1 トークンを約 0.76 ms で処理し、約 0.19 MB のアクティベーションを使う（ピークは約 0.75 MB）ことがわかります。

疎な MoE 層が保持するメモリは約 0.04 MB（ピークは 0.11 MB）だけです。ただし、その代わりに計算時間が約 2 倍になります。（ルーティングのオーバーヘッドが加わるうえ、私の実装も最も効率的とは限りません。）

どちらの場合も、生成全体での GPU メモリのピークは約 11.5 GB です。どちらのバージョンも同じ数の重みパラメーターを読み込み、KV キャッシュのサイズも同じで、これらが支配的だからです。

いずれにしても、MoE によって FFN のメモリが約 4〜5 倍削減される一方で、フィードフォワードの計算時間が約 2 倍になるというトレードオフが確認できます。

一度により多くのトークンを処理する場合（たとえばバッチサイズを 1 より大きくする場合。ここではコードを簡単にするためバッチを使っていません）、節約効果はより顕著になります。
