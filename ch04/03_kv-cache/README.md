# 追加教材: KV キャッシュ（KV cache）



**このフォルダーでは、GPT モデルに KV キャッシュを追加する実装を示しています。**

&nbsp;
## 概要

簡単に言うと、KV キャッシュは、推論（inference）中に再利用するために、途中で計算したキー（K）とバリュー（V）を保存しておく仕組みです。これにより、応答を生成するときの速度が大幅に向上します。デメリットとしては、コードに多少の複雑さが加わること、メモリ使用量が増えること、学習中には使えないことが挙げられます。しかし、LLM をデプロイする際には、コードの複雑さやメモリのトレードオフを考慮しても、推論の高速化が十分に見合うことがよくあります。

&nbsp;
## 仕組み

LLM がテキストを生成している場面を想像してみましょう。具体的には、LLM に次のプロンプト（prompt）が与えられたとします: 「Time flies」。

下の図は、第3章の図を一部改変し、キーとバリューのベクトルを強調表示したものです。基になるアテンションスコア（attention score）の計算の一部を示しています:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/kv-cache-attn-1.png?3" width=800>

ここで、第2章と第4章で学んだように、LLM は一度に 1 つの単語（またはトークン（token））ずつ生成します。LLM が「fast」という単語を生成したとすると、次のラウンドのプロンプトは「Time flies fast」になります。これを示したのが次の図です:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/kv-cache-attn-2.png?3" width=800>

前の 2 つの図を比較するとわかるように、最初の 2 つのトークンに対応するキーとバリューのベクトルはまったく同じです。そのため、次のトークンを生成するラウンドごとにそれらを再計算するのは無駄です。

そこで KV キャッシュのアイデアは、以前に生成したキーとバリューのベクトルを保存して再利用するキャッシング（caching）の仕組みを実装し、不要な再計算を避けようというものです。

&nbsp;

## KV キャッシュの実装

KV キャッシュの実装方法は数多くありますが、基本的な考え方は、各生成ステップで新しく生成されたトークンのキーとバリューのテンソル（tensor）だけを計算するというものです。

私は、コードの読みやすさを重視したシンプルな方法を選びました。実装内容は、コードの変更点を順に見ていくのが一番わかりやすいと思います。

このフォルダーには 2 つのファイルがあります:

1. [`gpt_ch04.py`](gpt_ch04.py): 第3章と第4章から抜き出した自己完結型のコードで、LLM を実装し、簡単なテキスト生成関数を実行します
2. [`gpt_with_kv_cache.py`](gpt_with_kv_cache.py): 上記と同じですが、KV キャッシュを実装するために必要な変更を加えたものです。

次のいずれかの方法で確認できます:

a. [`gpt_with_kv_cache.py`](gpt_with_kv_cache.py) ファイルを開き、変更点を示す `# NEW` のセクションを探します:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/new-sections.png?3" width=800>

b. お好みのファイル差分ツール（diff tool）で 2 つのコードファイルを比較し、変更点を確認します:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/kv-cache/file-diff.png?3" width=800>

実装の詳細をまとめると、次のとおりです。

&nbsp;

### 1. キャッシュ用バッファ（buffer）の登録

`MultiHeadAttention` のコンストラクター内に、`cache_k` と `cache_v` という 2 つのバッファを追加します。これらはステップ間で連結されたキーとバリューを保持します:

```python
self.register_buffer("cache_k", None)
self.register_buffer("cache_v", None)
```

&nbsp;

### 2. `use_cache` フラグを使った順伝播

次に、`MultiHeadAttention` クラスの `forward` メソッドを拡張して、`use_cache` 引数を受け取れるようにします。新しいチャンク（chunk）のトークンを `keys_new`、`values_new`、`queries` に射影（projection）した後、KV キャッシュを初期化するか、キャッシュに追加します:

```python
def forward(self, x, use_cache=False):
    b, num_tokens, d_in = x.shape

    keys_new = self.W_key(x)  # 形状: (b, num_tokens, d_out)
    values_new = self.W_value(x)
    queries = self.W_query(x)
    #...

    if use_cache:
        if self.cache_k is None:
            self.cache_k, self.cache_v = keys_new, values_new
        else:
            self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)
            self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
        keys, values = self.cache_k, self.cache_v
    else:
        keys, values = keys_new, values_new
        
    # ...
    
    num_tokens_Q = queries.shape[-2]
    num_tokens_K = keys.shape[-2]
    if use_cache:
        mask_bool = self.mask.bool()[
            self.ptr_current_pos:self.ptr_current_pos + num_tokens_Q, :num_tokens_K
        ]
        self.ptr_current_pos += num_tokens_Q
    else:
        mask_bool = self.mask.bool()[:num_tokens_Q, :num_tokens_K]
```

&nbsp;


### 3. キャッシュのクリア

テキストを生成する際には、独立したシーケンス（sequence）同士の間（たとえば、テキスト生成の呼び出しの間）で両方のバッファをリセットする必要があります。そのため、`MultiHeadAttention` クラスにキャッシュをリセットするメソッドも追加します:

```python
def reset_cache(self):
    self.cache_k, self.cache_v = None, None
    self.ptr_current_pos = 0
```

&nbsp;

### 4. モデル全体への `use_cache` の伝播

`MultiHeadAttention` クラスの変更が済んだので、次は `GPTModel` クラスを変更します。まず、トークンのインデックスの位置を追跡する変数をコンストラクターに追加します:

```python
self.current_pos = 0
```

次に、1 行でブロックを呼び出していた部分を明示的なループに置き換え、各トランスフォーマーブロック（transformer block）に `use_cache` を渡します:

```python
def forward(self, in_idx, use_cache=False):
    # ...
 
    if use_cache:
        pos_ids = torch.arange(
            self.current_pos, self.current_pos + seq_len,            
            device=in_idx.device, dtype=torch.long
        )
        self.current_pos += seq_len
    else:
        pos_ids = torch.arange(
            0, seq_len, device=in_idx.device, dtype=torch.long
        )
    
    pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
    x = tok_embeds + pos_embeds
    # ...
    for blk in self.trf_blocks:
        x = blk(x, use_cache=use_cache)
```

上記の変更に伴い、`TransformerBlock` クラスも `use_cache` 引数を受け取るように少し修正する必要があります:
```python
    def forward(self, x, use_cache=False):
        # ...
        self.att(x, use_cache=use_cache)
```

最後に、利便性のために、すべてのブロックのキャッシュを一度にクリアするモデルレベルのリセット処理を `GPTModel` に追加します:

```python
def reset_kv_cache(self):
    for blk in self.trf_blocks:
        blk.att.reset_cache()
    self.current_pos = 0
```

&nbsp;

### 5. 生成時のキャッシュの使用

`GPTModel`、`TransformerBlock`、`MultiHeadAttention` への変更が完了したので、最後に、簡単なテキスト生成関数で KV キャッシュを使う方法を示します:

```python
def generate_text_simple_cached(model, idx, max_new_tokens, 
                                context_size=None, use_cache=True):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    with torch.no_grad():
        if use_cache:
            # プロンプト全体でキャッシュを初期化
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], use_cache=True)

            for _ in range(max_new_tokens):
                # a) 対数確率が最も高いトークンを選ぶ（貪欲サンプリング）
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                # b) 生成中のシーケンスに追加する
                idx = torch.cat([idx, next_idx], dim=1)
                # c) モデルには新しいトークンだけを入力する
                logits = model(next_idx, use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], use_cache=False)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx
```

c) では、`logits = model(next_idx, use_cache=True)` によってモデルに新しいトークンだけを入力していることに注意してください。キャッシュを使わない場合は、再利用できる保存済みのキーとバリューがないため、`logits = model(idx[:, -ctx_len:], use_cache=False)` のように入力全体をモデルに入力します。

&nbsp;

## 簡単な性能比較

KV キャッシュの概念を押さえたところで、気になるのは実際の小さな例でどれだけ性能を発揮するかです。実装を試すには、前述の 2 つのコードファイルを Python スクリプトとして実行します。すると、小さな 124 M パラメーター（parameter）の LLM が、4 トークンのプロンプト「Hello, I am」から始めて 200 個の新しいトークンを生成します:

```bash
pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt

python gpt_ch04.py

python gpt_with_kv_cache.py
```

M4 チップ搭載の Mac Mini（CPU）では、結果は次のとおりです:

|                        | トークン/秒 |
| ---------------------- | ---------- |
| `gpt_ch04.py`          | 27         |
| `gpt_with_kv_cache.py` | 144        |

このように、124 M パラメーターの小さなモデルと 200 トークンの短いシーケンス長でも、すでに約 5 倍の速度向上が得られています。（この実装はコードの読みやすさを優先しており、CUDA や MPS の実行速度向けに最適化しているわけではない点に注意してください。実行速度を最適化するには、テンソルを再生成して連結するのではなく、事前に確保しておく必要があります。）

**注:** どちらの場合も、モデルは「でたらめな」テキスト、つまり次のようなテキストを生成します:

> Output text: Hello, I am Featureiman Byeswickattribute argue logger Normandy Compton analogous bore ITVEGIN ministriesysics Kle functional recountrictionchangingVirgin embarrassedgl ...

これは、モデルがまだ学習されていないためです。次の章でモデルを学習させ、学習済みモデルで KV キャッシュを使えば（ただし KV キャッシュは推論時にのみ使うことを想定しています）、一貫性のあるテキストを生成できます。ここでは、コードを（より）シンプルに保つために学習前のモデルを使っています。

さらに重要なのは、`gpt_ch04.py` と `gpt_with_kv_cache.py` の両方の実装がまったく同じテキストを生成するという点です。これは、KV キャッシュが正しく実装されていることを示しています。インデックスの扱いを間違えると、結果が異なってしまうのはよくあることです。


&nbsp;

## KV キャッシュの利点と欠点 

シーケンス長が長くなるにつれて、KV キャッシュの利点と欠点は次のように顕著になります:

- [良い点] **計算効率が向上します**: キャッシュがない場合、ステップ *t* のアテンションは新しいクエリ（query）を *t* 個の過去のキーと比較する必要があるため、累積の計算量は二次（O(n²)）で増加します。キャッシュがある場合、各キーとバリューは一度計算された後に再利用されるため、ステップあたりの全体の計算量は線形（O(n)）に抑えられます。

- [悪い点] **メモリ使用量が線形に増加します**: 新しいトークンごとに KV キャッシュへ追加されます。長いシーケンスやより大規模な LLM では、累積の KV キャッシュが大きくなり、（GPU の）メモリを大量に、あるいは許容できないほど消費する可能性があります。回避策として KV キャッシュを切り捨てる方法がありますが、これはさらに複雑さを増します（とはいえ、LLM をデプロイする際にはこれも十分に見合う価値があるでしょう）。



&nbsp;
## KV キャッシュ実装の最適化

上記の概念的な KV キャッシュの実装は明快さを重視したもので、主にコードの読みやすさと教育目的を想定しています。実際の環境（特に大きなモデルや長いシーケンス長）でデプロイするには、より慎重な最適化が必要です。

&nbsp;
### キャッシュをスケールさせるときによくある落とし穴

- **メモリの断片化と繰り返しの割り当て**: 前述のように `torch.cat` でテンソルを連結し続けると、頻繁なメモリの割り当てと再割り当てにより、性能のボトルネックになります。

- **メモリ使用量の線形な増加**: 適切に対処しないと、非常に長いシーケンスでは KV キャッシュのサイズが実用的でなくなります。

&nbsp;
#### ヒント 1: メモリを事前に確保する

テンソルを繰り返し連結する代わりに、想定される最大シーケンス長に基づいて十分に大きなテンソルを事前に確保できます。これによりメモリ使用量が安定し、オーバーヘッドを減らせます。擬似コード（pseudo-code）で書くと、次のようになります:

```python
# キーとバリューの事前確保の例
max_seq_len = 1024  # 想定される最大シーケンス長
cache_k = torch.zeros((batch_size, num_heads, max_seq_len, head_dim), device=device)
cache_v = torch.zeros((batch_size, num_heads, max_seq_len, head_dim), device=device)
```

推論中は、これら事前に確保したテンソルのスライスに書き込むだけで済みます。

&nbsp;
#### ヒント 2: スライディングウィンドウでキャッシュを切り捨てる

GPU メモリを圧迫しないように、動的に切り捨てるスライディングウィンドウ（sliding window）方式を実装できます。スライディングウィンドウにより、キャッシュ内には直近の `window_size` トークンだけを保持します:


```python
# スライディングウィンドウによるキャッシュの実装
window_size = 512
cache_k = cache_k[:, :, -window_size:, :]
cache_v = cache_v[:, :, -window_size:, :]
```

&nbsp;
#### 実際の最適化

これらの最適化は [`gpt_with_kv_cache_optimized.py`](gpt_with_kv_cache_optimized.py) ファイルで確認できます。 


M4 チップ搭載の Mac Mini（CPU）で、200 トークンを生成し、結果が同じになるようにウィンドウサイズをコンテキスト長（context length）と等しくした場合の、各コードの実行時間の比較は次のとおりです:

|                                  | トークン/秒 |
| -------------------------------- | ---------- |
| `gpt_ch04.py`                    | 27         |
| `gpt_with_kv_cache.py`           | 144        |
| `gpt_with_kv_cache_optimized.py` | 166        |

残念ながら、CUDA デバイスではこのモデルが非常に小さいため、速度上の利点が失われます。この小さなモデルでは、デバイス間の転送や通信のコストが KV キャッシュの利点を上回るからです。 


&nbsp;
## 関連リソース

1. [Qwen3 をゼロから実装した場合の KV キャッシュのベンチマーク](../../ch05/11_qwen3#pro-tip-2-speed-up-inference-with-kv-cache)
2. [Llama 3 をゼロから実装した場合の KV キャッシュのベンチマーク](../../ch05/07_gpt_to_llama/README.md#pro-tip-3-speed-up-inference-with-kv-cache)
3. [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) -- この README をより詳しく解説した記事
