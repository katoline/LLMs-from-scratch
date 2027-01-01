# GPT を Llama に変換する



このフォルダーには、第4章と第5章の GPT 実装を Meta AI の Llama アーキテクチャーに変換するためのコードが含まれています。以下の順番で読むことをおすすめします:

- [converting-gpt-to-llama2.ipynb](converting-gpt-to-llama2.ipynb): GPT を Llama 2 7B に段階的に変換し、Meta AI の事前学習済みの重みを読み込むコードが含まれています
- [converting-llama2-to-llama3.ipynb](converting-llama2-to-llama3.ipynb): Llama 2 モデルを Llama 3、Llama 3.1、Llama 3.2 に変換するコードが含まれています
- [standalone-llama32.ipynb](standalone-llama32.ipynb): Llama 3.2 を単体で実装したノートブックです

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gpt-to-llama/gpt-and-all-llamas.webp">


&nbsp;
### `llms-from-scratch` パッケージで Llama 3.2 を使う

Llama 3.2 1B モデルと 3B モデルを手軽に使いたい場合は、このリポジトリのソースコードをもとにした [pkg/llms_from_scratch](../../pkg/llms_from_scratch) の `llms-from-scratch` PyPI パッケージも利用できます。

&nbsp;
#### 1) インストール

```bash
pip install "llms-from-scratch>=1.0.20,<2.0" blobfile
```

（トークナイザーを読み込むには `blobfile` が必要です。）

&nbsp;
#### 2) モデルとテキスト生成の設定

使用するモデルを指定します:

```python
MODEL_FILE = "llama3.2-1B-instruct.pth"
# MODEL_FILE = "llama3.2-1B-base.pth"
# MODEL_FILE = "llama3.2-3B-instruct.pth"
# MODEL_FILE = "llama3.2-3B-base.pth"
```

ユーザーが定義できるテキスト生成の基本設定です。推奨される 8192 トークンのコンテキストサイズ（context size）を使うには、このテキスト生成の例で約 3 GB の VRAM が必要になることに注意してください。

```python
# テキスト生成の設定
if "instruct" in MODEL_FILE:
    PROMPT = "What do llamas eat?"
else:
    PROMPT = "Llamas eat"

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.
TOP_K = 1
```

&nbsp;
#### 3) 重みのダウンロードと読み込み

次のコードは、上で選んだモデルに応じて重みファイルを自動的にダウンロードします:

```python
import os
import requests

url = f"https://huggingface.co/rasbt/llama-3.2-from-scratch/resolve/main/{MODEL_FILE}"

if not os.path.exists(MODEL_FILE):
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    with open(MODEL_FILE, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print(f"Downloaded to {MODEL_FILE}")
```

次に、モデルの重みを次のように読み込みます:

```python
import torch
from llms_from_scratch.llama3 import Llama3Model

if "1B" in MODEL_FILE:
    from llms_from_scratch.llama3 import LLAMA32_CONFIG_1B as LLAMA32_CONFIG
elif "3B" in MODEL_FILE:
    from llms_from_scratch.llama3 import LLAMA32_CONFIG_3B as LLAMA32_CONFIG
else:
    raise ValueError("Incorrect model file name")

model = Llama3Model(LLAMA32_CONFIG)
model.load_state_dict(torch.load(MODEL_FILE, weights_only=True, map_location="cpu"))

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)
model.to(device)
```

&nbsp;
#### 4) トークナイザーの初期化

次のコードはトークナイザーをダウンロードして初期化します:

```python
from llms_from_scratch.llama3 import Llama3Tokenizer, ChatFormat, clean_text

TOKENIZER_FILE = "tokenizer.model"

url = f"https://huggingface.co/rasbt/llama-3.2-from-scratch/resolve/main/{TOKENIZER_FILE}"

if not os.path.exists(TOKENIZER_FILE):
    urllib.request.urlretrieve(url, TOKENIZER_FILE)
    print(f"Downloaded to {TOKENIZER_FILE}")
    
tokenizer = Llama3Tokenizer("tokenizer.model")

if "instruct" in MODEL_FILE:
    tokenizer = ChatFormat(tokenizer)
```

&nbsp;
#### 5) テキストの生成

最後に、次のコードでテキストを生成できます:

```python
import time

from llms_from_scratch.ch05 import (
    generate,
    text_to_token_ids,
    token_ids_to_text
)

torch.manual_seed(123)

start = time.time()

token_ids = generate(
    model=model,
    idx=text_to_token_ids(PROMPT, tokenizer).to(device),
    max_new_tokens=MAX_NEW_TOKENS,
    context_size=LLAMA32_CONFIG["context_length"],
    top_k=TOP_K,
    temperature=TEMPERATURE
)

total_time = time.time() - start
print(f"Time: {total_time:.2f} sec")
print(f"{int(len(token_ids[0])/total_time)} tokens/sec")

if torch.cuda.is_available():
    max_mem_bytes = torch.cuda.max_memory_allocated()
    max_mem_gb = max_mem_bytes / (1024 ** 3)
    print(f"Max memory allocated: {max_mem_gb:.2f} GB")

output_text = token_ids_to_text(token_ids, tokenizer)

if "instruct" in MODEL_FILE:
    output_text = clean_text(output_text)

print("\n\nOutput text:\n\n", output_text)
```

Llama 3.2 1B Instruct モデルを使うと、次のような出力が得られます:

```
Time: 3.17 sec
50 tokens/sec
Max memory allocated: 2.91 GB


Output text:

 Llamas are herbivores, which means they primarily eat plants. Their diet consists mainly of:

1. Grasses: Llamas love to graze on various types of grasses, including tall grasses and grassy meadows.
2. Hay: Llamas also eat hay, which is a dry, compressed form of grass or other plants.
3. Alfalfa: Alfalfa is a legume that is commonly used as a hay substitute in llama feed.
4. Other plants: Llamas will also eat other plants, such as clover, dandelions, and wild grasses.

It's worth noting that the specific diet of llamas can vary depending on factors such as the breed,
```

&nbsp;
#### ヒント 1: FlashAttention で推論（inference）を高速化する

`Llama3Model` の代わりに、`Llama3ModelFast` をドロップイン代替（drop-in replacement）として使えます。詳しくは、[pkg/llms_from_scratch/llama3.py](../../pkg/llms_from_scratch/llama3.py) のコードを確認することをおすすめします。

`Llama3ModelFast` は、`GroupedQueryAttention` モジュール内のゼロから実装したスケール付きドット積（scaled dot-product）のコードを、PyTorch の `scaled_dot_product` 関数に置き換えたものです。この関数は、Ampere 世代以降の GPU で `FlashAttention` を使用します。

次の表は、A100 での性能を比較したものです:

|                 | トークン/秒 | メモリ |
| --------------- | ---------- | ------- |
| Llama3Model     | 42         | 2.91 GB |
| Llama3ModelFast | 54         | 2.91 GB |

&nbsp;
#### ヒント 2: コンパイルで推論を高速化する


最大で 4 倍の高速化を実現するには、次のコードを

```python
model.to(device)
```

次のコードに置き換えます:

```python
model = torch.compile(model)
model.to(device)
```

注: コンパイルには数分単位のまとまった初期コストがかかり、高速化は最初の `generate` 呼び出しの後から反映されます。

次の表は、A100 で `generate` を続けて呼び出した場合の性能を比較したものです:

|                 | トークン/秒 | メモリ  |
| --------------- | ---------- | ------- |
| Llama3Model     | 170        | 3.12 GB |
| Llama3ModelFast | 177        | 3.61 GB |

&nbsp;
<a id="pro-tip-3-speed-up-inference-with-kv-cache"></a>
#### ヒント 3: KV キャッシュ（KV cache）で推論を高速化する

CPU でモデルを実行する場合、KV キャッシュに対応した `Llama3Model` のドロップイン代替を使うと、推論性能を大幅に向上できます（KV キャッシュの詳細は、私の記事 [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) を参照してください）。

```python
from llms_from_scratch.kv_cache.llama3 import Llama3Model
from llms_from_scratch.kv_cache.generate import generate_text_simple

model = Llama3Model(LLAMA32_CONFIG)
# ...
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(PROMPT, tokenizer).to(device),
    max_new_tokens=MAX_NEW_TOKENS,
    context_size=LLAMA32_CONFIG["context_length"],
)
```

ピークメモリ使用量は、計算が簡単なため Nvidia CUDA デバイスの場合のみ記載しています。ただし、他のデバイスでも同様の精度形式が使われるため、メモリ使用量は似たようなものになる見込みです。また、ここでは生成する 150 トークンのテキストに対して KV キャッシュを保存することで、メモリ使用量はさらに少なくなっています（ただし、デバイスによっては行列乗算の実装が異なり、ピークメモリ要件が変わる可能性があります。また、コンテキスト長が長くなると KV キャッシュのメモリが実用上許容できないほど増える可能性があります）。

| モデル      | モード            | ハードウェア    | トークン/秒 | GPU メモリ（VRAM） |
| ----------- | ----------------- | --------------- | ---------- | ----------------- |
| Llama3Model | 通常              | Mac Mini M4 CPU | 1          | -                 |
| Llama3Model | 通常（コンパイル済み） | Mac Mini M4 CPU | 1          | -                 |
| Llama3Model | KV キャッシュ     | Mac Mini M4 CPU | 68         | -                 |
| Llama3Model | KV キャッシュ（コンパイル済み） | Mac Mini M4 CPU | 86         | -                 |
|             |                   |                 |            |                   |
| Llama3Model | 通常              | Mac Mini M4 GPU | 15         | -                 |
| Llama3Model | 通常（コンパイル済み） | Mac Mini M4 GPU | エラー     | -                 |
| Llama3Model | KV キャッシュ     | Mac Mini M4 GPU | 62         | -                 |
| Llama3Model | KV キャッシュ（コンパイル済み） | Mac Mini M4 GPU | エラー     | -                 |
|             |                   |                 |            |                   |
| Llama3Model | 通常              | Nvidia A100 GPU | 42         | 2.91 GB           |
| Llama3Model | 通常（コンパイル済み） | Nvidia A100 GPU | 170        | 3.12 GB           |
| Llama3Model | KV キャッシュ     | Nvidia A100 GPU | 58         | 2.87 GB           |
| Llama3Model | KV キャッシュ（コンパイル済み） | Nvidia A100 GPU | 161        | 3.61 GB           |

上記のすべての設定は、同じテキスト出力を生成することが確認されています。
