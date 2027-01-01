# 線形アテンションのためのゲート付き DeltaNet

最近、[Qwen3-Next](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list) と [Kimi Linear](https://arxiv.org/abs/2510.26692) は、コンテキスト長に対して二次関数的ではなく線形にスケールするアテンション機構の代替を実装したハイブリッドトランスフォーマーを提案しました。

Qwen3-Next と Kimi Linear はともに 3:1 の比率を使っており、線形のゲート付き DeltaNet バリアントを使うトランスフォーマーブロック 3 層ごとに、フルアテンションを使うブロックが 1 層あるということです（下の図を参照）。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/01.webp" alt="Qwen3-Next versus Kimi Linear">



&nbsp;

## はじめにと概要

ゲート付き DeltaNet（Gated DeltaNet）は、リカレントニューラルネットワーク（recurrent neural network、RNN）に着想を得た線形アテンションのバリアントで、[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) の論文によるゲーティング機構を含みます。ある意味で、ゲート付き DeltaNet は Mamba 風のゲーティングを備えた DeltaNet であり、DeltaNet は線形アテンション機構です。

Kimi Linear は、Qwen3-Next の線形アテンション機構を Kimi Delta Attention（KDA）機構に置き換えています。これは本質的にゲート付き DeltaNet を洗練させたものです。Qwen3-Next がメモリの減衰率を制御するためにスカラーゲート（アテンションヘッドごとに 1 つの値）を適用しているのに対し、Kimi Linear はそれを各特徴次元ごとのチャネル単位のゲーティングに置き換えています。著者によると、これによってメモリをより細かく制御できるようになり、ひいては長いコンテキストでの推論が改善されるとのことです。

さらに、フルアテンション層については、Kimi Linear は Qwen3-Next のゲート付きアテンション層（本質的には出力ゲーティングを備えた標準的なマルチヘッドアテンション層）をマルチヘッド潜在アテンション（Multi-Head Latent Attention、MLA）に置き換えています。これは以前 DeepSeek V3/R1 の節で解説したのと同じ MLA 機構ですが、追加のゲートを備えています。（おさらいすると、MLA はキー/バリューの空間を圧縮して KV キャッシュのサイズを削減します。）

Kimi Linear の MLA はゲートを使っていませんが、これは著者たちがアーキテクチャを標準的な MLA とより直接的に比較できるよう意図したものでした。ただし、著者たちは将来追加する予定であると[述べています](https://x.com/yzhang_cs/status/1984631714464088563)。

MLA はすでに [../05_mla](../05_mla) で実装したので、この追加教材ではゲート付き DeltaNet の側面に焦点を当てます。


&nbsp;
## ゲート付きアテンション

ゲート付き DeltaNet 本体に入る前に、ゲートについて簡単に説明しましょう。前の図の Qwen3-Next アーキテクチャーの上部を見るとわかるように、Qwen3-Next は「ゲート付きアテンション（gated attention）」を使っています。これは本質的には、シグモイドゲートを追加した通常のフルアテンションです。

このゲーティングは、説明のために下の第3章の `MultiHeadAttention` コードに私が加えた単純な変更です:

```python
import torch
from torch import nn

class GatedMultiHeadAttention(nn.Module):
    def __init__(
        self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        ####################################################
        ### NEW: ゲートを追加
        self.W_gate = nn.Linear(d_in, d_out, bias=qkv_bias)
        ####################################################
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
            persistent=False,
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x)
        ####################################################
        ### NEW: ゲートを追加
        gate = self.W_gate(x)
        ####################################################
        keys = self.W_key(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(
            mask_bool, torch.finfo(attn_scores.dtype).min
        )

        attn_weights = torch.softmax(
            attn_scores / (self.head_dim ** 0.5), dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context = (attn_weights @ values).transpose(1, 2)
        context = context.reshape(b, num_tokens, self.d_out)

        ####################################################
        ### NEW: ゲートを追加
        context = context * torch.sigmoid(gate)
        ####################################################
        out = self.out_proj(context)
        return out
```



見てわかるように、通常どおりアテンションを計算した後、モデルは同じ入力から得た別のゲーティング信号にシグモイドを適用して 0 から 1 の間に収め、それをアテンションの出力に掛けます。これにより、モデルは特定の特徴を動的に拡大または縮小できます。Qwen3-Next の開発者たちは、これが学習の安定性に役立つと[述べています](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd&from=research.latest-advancements-list):

> [...] アテンション出力のゲーティング機構は、Attention Sink や Massive Activation といった問題を解消し、モデル全体での数値的な安定性を確保します。


&nbsp;
## ゲート付き DeltaNet

では、ゲート付き DeltaNet とは何でしょうか。ゲート付き DeltaNet（*Gated Delta Network* の略）は Qwen3-Next の線形アテンション層であり、標準的なソフトマックスアテンションの代替として意図されたものです。前述のように、[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) の論文から採用されました。

ゲート付き DeltaNet はもともと Mamba2 の改良版として提案され、Mamba2 のゲート付き減衰機構とデルタルール（delta rule）を組み合わせています。

Mamba は状態空間モデル（state-space model、トランスフォーマーの代替）であり、将来個別に扱うべき大きな話題です。

デルタルールの部分は、新しい値と予測値の差分（デルタ、Δ）を計算し、メモリ状態として使われる隠れ状態を更新することを指します（詳しくは後述します）。

（補足: 古典的な機械学習の文献に親しんでいる読者は、これを生物学に着想を得たヘッブ学習（Hebbian learning）「一緒に発火する細胞はつながる（Cells that fire together wire together）」に似たものと捉えることができます。これは基本的に、教師なしのパーセプトロン更新則や勾配降下法による学習の先駆けです。）

ゲート付き DeltaNet は、先ほど説明したゲート付きアテンションのゲートに似たゲートを持ちますが、下の図のようにロジスティックシグモイド活性化ではなく SiLU を使います。（SiLU を選んだのは、標準的なシグモイドよりも勾配の流れと安定性を改善するためでしょう。）

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/02.webp" alt="Gated DeltaNet" width=500px>

ただし、上の図に示すように、ゲート付き DeltaNet の「ゲート付き」は、いくつかの追加のゲートも指しています:

- `α`（減衰ゲート、decay gate）は、時間の経過に伴ってメモリがどれくらい速く減衰またはリセットされるかを制御します。
- `β`（更新ゲート、update gate）は、新しい入力が状態をどれくらい強く変更するかを制御します。

コードでは、上に示したゲート付き DeltaNet の簡略版（畳み込みによる混合を除いたもの）を次のように実装できます（このコードは Qwen3 チームによる[公式実装](https://github.com/huggingface/transformers/blob/0ed6d51ae8ed3f4fafca67a983b8d75bc76cd51b/src/transformers/models/qwen3_next/modular_qwen3_next.py#L427)に着想を得ています）。

（実装によっては減衰ゲートを `gk`（ステップ k のゲート）と呼び、`exp(gk)` が論文の $\alpha_t$ に一致することに注意してください。この関係を明確に保つため、下のコード片では対数空間のゲート `alpha_log` と、指数を取った後の減衰 `alpha` を分けています。）


```python
import torch
from torch import nn
import torch.nn.functional as F

def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)

class GatedDeltaNet(nn.Module):
    def __init__(
        self, d_in, d_out, dropout, num_heads, qkv_bias=False
    ):
        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        ####################################################
        ### NEW: デルタルール用のゲートと出力ゲーティング
        self.W_gate = nn.Linear(d_in, d_out, bias=False)
        self.W_beta = nn.Linear(d_in, d_out, bias=False)

        # 注: 減衰ゲートは次のように計算する
        # alpha = exp( -exp(A_log) * softplus(W_alpha(x) + dt_bias) )
        self.W_alpha = nn.Linear(d_in, num_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(num_heads))
        A_init = torch.empty(num_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A_init))
        # これは次のように実装できる
        # W_alpha = nn.Linear(d_in, num_heads, bias=True)
        # ただし、解釈しやすさと
        # 公式実装に合わせるため、バイアスを分けている

        self.norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        ####################################################

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        ####################################################
        ### NEW: デルタルールのゲートを計算する
        beta = torch.sigmoid(self.W_beta(x))
        alpha_log = -self.A_log.exp().view(1, 1, -1) * F.softplus(
            self.W_alpha(x) + self.dt_bias
        )
        alpha = alpha_log.exp()
        gate = self.W_gate(x)
        ####################################################

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        beta = beta.view(b, num_tokens, self.num_heads, self.head_dim)
        gate = gate.view(b, num_tokens, self.num_heads, self.head_dim)  # NEW

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        beta = beta.transpose(1, 2)

        ####################################################
        ### NEW: デルタルール用の QKNorm 風の正規化
        queries = l2norm(queries, dim=-1) / (self.head_dim ** 0.5)
        keys = l2norm(keys, dim=-1)
        ####################################################

        S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)

        outs = []
        ####################################################
        ### NEW: ゲート付きデルタルールの更新
        for t in range(num_tokens):
            k_t = keys[:, :, t]
            q_t = queries[:, :, t]
            v_t = values[:, :, t]
            b_t = beta[:, :, t]
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)

            S = S * a_t
            kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)
            delta = (v_t - kv_mem) * b_t
            S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
            y_t = (S * q_t.unsqueeze(-1)).sum(dim=-2)
            ####################################################
            outs.append(y_t)

        context = torch.stack(outs, dim=2).transpose(1, 2).contiguous()
        context = context.view(b, num_tokens, self.num_heads, self.head_dim)

        ####################################################
        ### NEW: RMSNorm と SiLU ゲートを適用する
        context = self.norm(context)
        context = context * F.silu(gate)
        ####################################################

        context = context.view(b, num_tokens, self.d_out)
        context = self.dropout(context)
        out = self.out_proj(context)
        return out
```

（簡単のため、コードをより読みやすくしリカレントな側面に焦点を当てるために、Qwen3-Next や Kimi Linear が使っている畳み込みによる混合は省略しています。）

では、上で見てわかるように、標準的な（またはゲート付きの）アテンションとは多くの違いがあります。

ゲート付きアテンションでは、モデルはすべてのトークン間で通常のアテンションを計算します（すべてのトークンがほかのすべてのトークンにアテンションする、つまり参照します）。そしてアテンション出力を得た後、ゲート（シグモイド）がその出力のうちどれだけを保持するかを決めます。要点は、依然としてコンテキスト長に対して二次関数的にスケールする通常のスケール付きドット積アテンションであるということです。

おさらいすると、スケール付きドット積アテンションは softmax(QKᵀ)V として計算されます。ここで Q と K は *n* × *d* 行列で、*n* は入力トークン数、*d* は埋め込み次元です。したがって QKᵀ は *n* × *n* のアテンション行列になり、それが *n* × *d* 次元のバリュー行列 V に掛けられます:

```
attn_scores = queries @ keys.transpose(2, 3)

mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
attn_scores.masked_fill_(
    mask_bool, torch.finfo(attn_scores.dtype).min
)

attn_weights = torch.softmax(
    attn_scores / (self.head_dim ** 0.5), dim=-1
)

context = (attn_weights @ values).transpose(1, 2)
context = context.reshape(b, num_tokens, self.d_out)
```



<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/03.webp" alt="Quadratic attention" width=500px />

ゲート付き DeltaNet では、*n* × *n* のアテンション行列はありません。代わりに、モデルはトークンを 1 つずつ処理します。新しいトークンが入ってくるたびに更新される実行中のメモリ（状態）を保持します。これが次のように実装されており、`S` が各時間ステップ *t* ごとにリカレントに更新される状態です。

```python
S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
outs = []

for t in range(num_tokens):
    k_t = keys[:, :, t]
    q_t = queries[:, :, t]
    v_t = values[:, :, t]
    b_t = beta[:, :, t]
    a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)

    S = S * a_t
    kv_mem = (S * k_t.unsqueeze(-1)).sum(dim=-2)
    delta = (v_t - kv_mem) * b_t
    S = S + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    y_t = (S * q_t.unsqueeze(-1)).sum(dim=-2)
```

そして、ゲートがそのメモリの変化を制御します:

- α（`alpha`）は、古いメモリをどれだけ忘れるか（減衰させるか）を調整します。

- β（`beta`）は、時間ステップ *t* の現在のトークンがメモリをどれだけ更新するかを調整します。

（上のコード片には示していない最後の出力ゲートは、ゲート付きアテンションと同様に、出力のうちどれだけを保持するかを制御します。）

つまり、ある意味でゲート付き DeltaNet のこの状態更新は、リカレントニューラルネットワーク（RNN）の仕組みと似ています。利点は、コンテキスト長に対して二次関数的ではなく（for ループによって）線形にスケールすることです。

このリカレントな状態更新の欠点は、通常の（またはゲート付きの）アテンションと比べて、完全なペアワイズアテンションから得られるグローバルなコンテキストモデリング能力を犠牲にしている点です。

ゲート付き DeltaNet もある程度はコンテキストを捉えられますが、それはメモリ（*S*）というボトルネックを通す必要があります。そのメモリは固定サイズなのでより効率的ですが、RNN と同様に過去のコンテキストを 1 つの隠れ状態に圧縮します。

だからこそ、Qwen3-Next や Kimi Linear のアーキテクチャーはすべてのアテンション層を DeltaNet 層に置き換えるのではなく、前述の 3:1 の比率を使っているのです。

&nbsp;
## DeltaNet によるメモリ節約

前の節では、コンテキスト長に対する計算量が二次関数的ではなく線形であるという点で、フルアテンションに対する DeltaNet の利点を説明しました。

線形の計算量に加えて、DeltaNet のもう 1 つの大きな利点はメモリの節約です。DeltaNet モジュールは KV キャッシュを増やさないからです。（KV キャッシュの詳細については [../03_kv-cache](../03_kv-cache) を参照してください。）代わりに、前述したように固定サイズのリカレント状態を保持するため、メモリはコンテキスト長に対して一定のままです。

通常のマルチヘッドアテンション（MHA）層では、KV キャッシュのサイズは次のように計算できます:

```
KV_cache_MHA ≈ batch_size × n_tokens × n_heads × d_head × 2 × bytes
```

（ここに 2 の係数があるのは、キャッシュにキーとバリューの両方を保存するからです。）

上で実装した簡略版の DeltaNet では、次のようになります:


```
KV_cache_DeltaNet = batch_size × n_heads × d_head × d_head × bytes
```

`KV_cache_DeltaNet` のメモリサイズにはコンテキスト長（`n_tokens`）への依存がないことに注意してください。また、別々のキーとバリューを保存するのではなく、メモリ状態 S だけを保存するため、`2 × bytes` が単に `bytes` になります。ただし、ここでは `d_head × d_head` という二次の項が現れていることに注意してください。これは状態:

```
S = x.new_zeros(b, self.num_heads, self.head_dim, self.head_dim)
```

に由来します。

しかし、ヘッド次元は通常それほど大きくないので、通常は気にする必要はありません。たとえば Qwen3-Next では 128 です。

畳み込みによる混合を含む完全版は、カーネルサイズなどを含むためもう少し複雑ですが、上の式でゲート付き DeltaNet の主な傾向と動機は説明できているはずです。

次のヘルパースクリプトを使えば、さまざまなコンテキスト長についてメモリの推定値と節約量を可視化できます:

```bash
uv run plot_memory_estimates_gated_deltanet.py \
  --emb_dim 2048 \
  --n_heads 16 \
  --n_layers 48 \
  --dtype "bf16"
```

上のコマンドでは `head_dim` を `emb_dim / n_heads` として計算することに注意してください。つまり 2048 / 16 = 128 です。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gated_deltanet/plot.webp" alt="Gated DeltaNet scaling" width=500px>
