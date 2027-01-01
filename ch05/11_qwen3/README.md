# Qwen3 をゼロから実装

このフォルダーの [standalone-qwen3.ipynb](standalone-qwen3.ipynb) Jupyter ノートブックには、Qwen3 0.6B、1.7B、4B、8B、32B をゼロから実装したコードが含まれています。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen-overview.webp">


このフォルダーの [standalone-qwen3-moe.ipynb](standalone-qwen3-moe.ipynb) と [standalone-qwen3-moe-plus-kvcache.ipynb](standalone-qwen3-moe-plus-kvcache.ipynb) の Jupyter ノートブックには、30B-A3B の混合エキスパート（Mixture-of-Experts、MoE）をゼロから実装したコードが含まれており、Thinking、Instruct、Coder の各モデルバリエーションに対応しています。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen3-coder-flash-overview.webp?123" width="430px">

&nbsp;
# Qwen3 のゼロから実装コード

このフォルダーのスタンドアロン ノートブックには、ゼロから実装したコードが順を追ってまとめられています:

1. [standalone-qwen3.ipynb](standalone-qwen3.ipynb): 余分な機能を省いた Dense な Qwen3 モデル
2. [standalone-qwen3-plus-kvcache.ipynb](standalone-qwen3-plus-kvcache.ipynb): 上と同じですが、推論（inference）効率を高める KV キャッシュ（KV cache）を追加しています
3. [standalone-qwen3-moe.ipynb](standalone-qwen3-moe.ipynb): 最初のノートブックと同様ですが、混合エキスパート（MoE）バリアントです
4. [standalone-qwen3-moe-plus-kvcache.ipynb](standalone-qwen3-moe-plus-kvcache.ipynb): 上と同じですが、推論効率を高める KV キャッシュを追加しています

別の方法として、コードを Python パッケージ（単体テストと CI を含む）として [こちら](../../pkg/llms_from_scratch/) に整理してもいます。以下の手順で実行できます。

&nbsp;
# 学習

`Qwen3Model` クラスは `GPTModel` クラスと似たスタイルで実装されているため、第5章の学習や第6章・第7章のファインチューニング（finetuning）でそのまま差し替えて使えます。


&nbsp;
# `llms-from-scratch` パッケージで Qwen3 を使う

Qwen3 のゼロから実装を手軽に使うには、このリポジトリのソースコードをもとにした [pkg/llms_from_scratch](../../pkg/llms_from_scratch) の `llms-from-scratch` PyPI パッケージも利用できます。

&nbsp;
#### 1) インストール

```bash
pip install "llms-from-scratch>=1.0.20,<2.0" tokenizers
```

&nbsp;
#### 2) モデルとテキスト生成の設定

使用するモデルを指定します:

```python
USE_REASONING_MODEL = True
# USE_REASONING_MODEL = False の場合はベースモデルを使用します

USE_INSTRUCT_MODEL = False
# 次の設定にすると、推論なしの Instruct モードを使用します
# USE_REASONING_MODEL = True
# USE_INSTRUCT_MODEL = True
# この設定は USE_REASONING_MODEL = False の場合は効果がありません


# Qwen3 Coder Flash モデルでも次を使用します
# USE_REASONING_MODEL = True
```

ユーザーが定義できるテキスト生成の基本設定です。150 トークンの生成では、0.6B モデルに約 1.5 GB のメモリが必要です。

```python
MAX_NEW_TOKENS = 150
TEMPERATURE = 0.
TOP_K = 1
```

&nbsp;
#### 3a) 0.6B モデルの重みのダウンロードと読み込み

次のコードは、上で選んだモデル（reasoning または base）に応じて重みファイルを自動的にダウンロードします。このセクションでは 0.6B モデルを扱うことに注意してください。より大きなモデル（1.7B、4B、8B、32B）を使う場合は、このセクションを飛ばして 3b) に進んでください。

```python
from llms_from_scratch.qwen3 import download_from_huggingface

repo_id = "rasbt/qwen3-from-scratch"

if USE_REASONING_MODEL:
    filename = "qwen3-0.6B.pth"
    local_dir = "Qwen3-0.6B"    
else:
    filename = "qwen3-0.6B-base.pth"   
    local_dir = "Qwen3-0.6B-Base"

download_from_huggingface(
    repo_id=repo_id,
    filename=filename,
    local_dir=local_dir
)
```

次に、モデルの重みを次のように読み込みます:

```python
from pathlib import Path
import torch

from llms_from_scratch.qwen3 import Qwen3Model, QWEN_CONFIG_06_B

model_file = Path(local_dir) / filename

model = Qwen3Model(QWEN_CONFIG_06_B)
model.load_state_dict(torch.load(model_file, weights_only=True, map_location="cpu"))

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)
model.to(device);
```

&nbsp;
#### 3b) より大きな Qwen モデルの重みのダウンロードと読み込み

1.7B、4B、8B、32B など、より大きな Qwen モデルを扱いたい場合は、3a) のコードの代わりに次のコードを使用してください。追加の依存パッケージが必要です:

```bash
pip install safetensors huggingface_hub
```

その後、次のコードを使用します（`USE_MODEL` を必要に応じて変更し、目的のモデルサイズを選択してください）

```python
USE_MODEL = "1.7B"

if USE_MODEL == "1.7B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_1_7B as QWEN3_CONFIG
elif USE_MODEL == "4B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_4B as QWEN3_CONFIG
elif USE_MODEL == "8B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_8B as QWEN3_CONFIG
elif USE_MODEL == "14B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_14B as QWEN3_CONFIG
elif USE_MODEL == "32B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_32B as QWEN3_CONFIG
elif USE_MODEL == "30B-A3B":
    from llms_from_scratch.qwen3 import QWEN3_CONFIG_30B_A3B as QWEN3_CONFIG
else:
    raise ValueError("Invalid USE_MODEL name.")
    
repo_id = f"Qwen/Qwen3-{USE_MODEL}"
local_dir = f"Qwen3-{USE_MODEL}"

if not USE_REASONING_MODEL:
  repo_id = f"{repo_id}-Base"
  local_dir = f"{local_dir}-Base"
```

次に、重みをダウンロードして `model` に読み込みます: 

```python
from llms_from_scratch.qwen3 import (
    Qwen3Model,
    download_from_huggingface_from_snapshots,
    load_weights_into_qwen
)

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)

with device:
    model = Qwen3Model(QWEN3_CONFIG)

weights_dict = download_from_huggingface_from_snapshots(
    repo_id=repo_id,
    local_dir=local_dir
)
load_weights_into_qwen(model, QWEN3_CONFIG, weights_dict)
model.to(device)  # MoE モデルの場合のみ必要です
del weights_dict  # ディスク容量を空けるために重み辞書を削除します
```


&nbsp;

#### 4) トークナイザー（tokenizer）の初期化

次のコードはトークナイザーをダウンロードして初期化します:

```python
from llms_from_scratch.qwen3 import Qwen3Tokenizer

if USE_REASONING_MODEL:
    tok_filename = "tokenizer.json"    
else:
    tok_filename = "tokenizer-base.json"   

tokenizer = Qwen3Tokenizer(
    tokenizer_file_path=tokenizer_file_path,
    repo_id=repo_id,
    apply_chat_template=USE_REASONING_MODEL,
    add_generation_prompt=USE_REASONING_MODEL,
    add_thinking=not USE_INSTRUCT_MODEL
)
```



&nbsp;

#### 5) テキストの生成

最後に、次のコードでテキストを生成できます:

```python
prompt = "Give me a short introduction to large language models."
input_token_ids = tokenizer.encode(prompt)
```





```python
from llms_from_scratch.ch05 import generate
import time

torch.manual_seed(123)

start = time.time()

output_token_ids = generate(
    model=model,
    idx=torch.tensor(input_token_ids, device=device).unsqueeze(0),
    max_new_tokens=150,
    context_size=QWEN_CONFIG_06_B["context_length"],
    top_k=1,
    temperature=0.
)

total_time = time.time() - start
print(f"Time: {total_time:.2f} sec")
print(f"{int(len(output_token_ids[0])/total_time)} tokens/sec")

if torch.cuda.is_available():
    max_mem_bytes = torch.cuda.max_memory_allocated()
    max_mem_gb = max_mem_bytes / (1024 ** 3)
    print(f"Max memory allocated: {max_mem_gb:.2f} GB")

output_text = tokenizer.decode(output_token_ids.squeeze(0).tolist())

print("\n\nOutput text:\n\n", output_text + "...")
```

Qwen3 0.6B の reasoning モデルを使うと、出力は次の例のようになります（これは A100 で実行したものです）:

```
Time: 6.35 sec
25 tokens/sec
Max memory allocated: 1.49 GB


Output text:

 <|im_start|>user
Give me a short introduction to large language models.<|im_end|>
Large language models (LLMs) are advanced artificial intelligence systems designed to generate human-like text. They are trained on vast amounts of text data, allowing them to understand and generate coherent, contextually relevant responses. LLMs are used in a variety of applications, including chatbots, virtual assistants, content generation, and more. They are powered by deep learning algorithms and can be fine-tuned for specific tasks, making them versatile tools for a wide range of industries.<|endoftext|>Human resources department of a company is planning to hire 100 new employees. The company has a budget of $100,000 for the recruitment process. The company has a minimum wage of $10 per hour. The company has a total of...
```



より大きなモデルでは、生成されたトークンをすぐに出力するストリーミング版を使うとよいでしょう:

```python
from llms_from_scratch.generate import generate_text_simple_stream

input_token_ids_tensor = torch.tensor(input_token_ids, device=device).unsqueeze(0)

for token in generate_text_simple_stream(
    model=model,
    token_ids=input_token_ids_tensor,
    max_new_tokens=150,
    eos_token_id=tokenizer.eos_token_id
):
    token_id = token.squeeze(0).tolist()
    print(
        tokenizer.decode(token_id),
        end="",
        flush=True
    )
```

```
 <|im_start|>user
Give me a short introduction to large language models.<|im_end|>
Large language models (LLMs) are advanced artificial intelligence systems designed to generate human-like text. They are trained on vast amounts of text data, allowing them to understand and generate coherent, contextually relevant responses. LLMs are used in a variety of applications, including chatbots, virtual assistants, content generation, and more. They are powered by deep learning algorithms and can be fine-tuned for specific tasks, making them versatile tools for a wide range of industries.<|endoftext|>Human resources department of a company is planning to hire 100 new employees. The company has a budget of $100,000 for the recruitment process. The company has a minimum wage of $10 per hour. The company has a total of...
```



&nbsp;

#### ヒント 1: コンパイルで推論を高速化する


最大 4 倍まで高速化するには、次のコードを

```python
model.to(device)
```

次のコードに置き換えます:

```python
model.to(device)
model = torch.compile(model)
```

注: コンパイルには数分かかるまとまった初期コストがあり、高速化は最初の `generate` 呼び出しの後に効果を発揮します。 

次の表は、A100 で連続して `generate` を呼び出したときの性能比較です:

|                          | ハードウェア        | トークン/秒 | メモリ   |
| ------------------------ | ----------------|----------- | -------- |
| Qwen3Model 0.6B          | Nvidia A100 GPU | 25         | 1.49 GB  |
| Qwen3Model 0.6B（コンパイル済み） | Nvidia A100 GPU | 107        | 1.99 GB  |


&nbsp;
<a id="pro-tip-2-speed-up-inference-with-kv-cache"></a>
#### ヒント 2: KV キャッシュで推論を高速化する

CPU でモデルを実行する場合、KV キャッシュ（KV cache）対応の `Qwen3Model` 差し替え版を使うと、推論性能を大幅に向上できます（KV キャッシュについて詳しく知りたい場合は、[Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) の記事を参照してください）。

```python
from llms_from_scratch.kv_cache.qwen3 import Qwen3Model
from llms_from_scratch.kv_cache.generate import generate_text_simple

model = Qwen3Model(QWEN_CONFIG_06_B)
# ...
token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(PROMPT, tokenizer).to(device),
    max_new_tokens=MAX_NEW_TOKENS,
    context_size=QWEN_CONFIG_06_B["context_length"],
)
```

ピークメモリ使用量は計算しやすいため、Nvidia CUDA デバイスの場合のみ記載していることに注意してください。ただし、他のデバイスでも同様の精度形式が使われているためメモリ使用量は近いと考えられ、この 150 トークンのテキスト生成では KV キャッシュの保存によりさらに少ないメモリ使用量になります（ただし、デバイスによって行列乗算の実装が異なり、ピークメモリ要件が変わる可能性があります。また、コンテキスト（context）長が長くなると KV キャッシュのメモリが大幅に増加する可能性があります）。

| モデル           | モード              | ハードウェア        | トークン/秒 | GPU メモリ（VRAM） |
| --------------- | ----------------- | --------------- | ---------- | ----------------- |
| Qwen3Model 0.6B | 通常           | Mac Mini M4 CPU | 1          | -                 |
| Qwen3Model 0.6B | 通常（コンパイル済み）  | Mac Mini M4 CPU | 1          | -                 |
| Qwen3Model 0.6B | KV キャッシュ          | Mac Mini M4 CPU | 80         | -                 |
| Qwen3Model 0.6B | KV キャッシュ（コンパイル済み） | Mac Mini M4 CPU | 137        | -                 |
|                 |                   |                 |            |                   |
| Qwen3Model 0.6B | 通常           | Mac Mini M4 GPU | 21         | -                 |
| Qwen3Model 0.6B | 通常（コンパイル済み）  | Mac Mini M4 GPU | エラー      | -                 |
| Qwen3Model 0.6B | KV キャッシュ          | Mac Mini M4 GPU | 28         | -                 |
| Qwen3Model 0.6B | KV キャッシュ（コンパイル済み） | Mac Mini M4 GPU | エラー      | -                 |
|                 |                   |                 |            |                   |
| Qwen3Model 0.6B | 通常           | Nvidia A100 GPU | 26         | 1.49 GB           |
| Qwen3Model 0.6B | 通常（コンパイル済み）  | Nvidia A100 GPU | 107        | 1.99 GB           |
| Qwen3Model 0.6B | KV キャッシュ          | Nvidia A100 GPU | 25         | 1.47 GB           |
| Qwen3Model 0.6B | KV キャッシュ（コンパイル済み） | Nvidia A100 GPU | 90         | 1.48 GB           |

上記のすべての設定は、同じテキスト出力が得られることを確認済みです。



&nbsp;

#### ヒント 3: バッチ推論

バッチ推論によってスループットをさらに高められます。入力シーケンスの数が増えるため単純比較にはなりませんが、メモリ使用量の増加と引き換えに、1 秒あたりのトークン処理量が向上します。

必要なのは、プロンプトを準備する部分の小さなコード変更だけです。たとえば、次のバッチプロンプトを考えます:

```python
from llms_from_scratch.ch04 import generate_text_simple
from llms_from_scratch.qwen3 import Qwen3Model, QWEN_CONFIG_06_B
# ...

prompts = [
    "Give me a short introduction to neural networks.",
    "Give me a short introduction to machine learning.",
    "Give me a short introduction to deep learning models.",
    "Give me a short introduction to natural language processing.",
    "Give me a short introduction to generative AI systems.",
    "Give me a short introduction to transformer architectures.",
    "Give me a short introduction to supervised learning methods.",
    "Give me a short introduction to unsupervised learning.",
]

tokenized_prompts = [tokenizer.encode(p) for p in prompts]
max_len = max(len(t) for t in tokenized_prompts)
padded_token_ids = [
    t + [tokenizer.pad_token_id] * (max_len - len(t)) for t in tokenized_prompts
]
input_tensor = torch.tensor(padded_token_ids).to(device)

output_token_ids = generate_text_simple(
    model=model,
    idx=input_tensor,
    max_new_tokens=150,
    context_size=QWEN_CONFIG_06_B["context_length"],
)
```

KV キャッシュ版のコードも同様ですが、次の差し替え版を使う必要があります:

```python
from llms_from_scratch.kv_cache_batched.generate import generate_text_simple
from llms_from_scratch.kv_cache_batched.qwen3 import Qwen3Model
```


以下の実験はバッチサイズ 8 で実行しました。

| モデル            | モード              | ハードウェア        | バッチサイズ | トークン/秒 | GPU メモリ（VRAM） |
| ---------------- | ----------------- | --------------- | ---------- | ---------- | ----------------- |
| Qwen3Model  0.6B | 通常           | Mac Mini M4 CPU | 8          | 2          | -                 |
| Qwen3Model 0.6B  | 通常（コンパイル済み）  | Mac Mini M4 CPU | 8          | -          | -                 |
| Qwen3Model 0.6B  | KV キャッシュ          | Mac Mini M4 CPU | 8          | 92         | -                 |
| Qwen3Model 0.6B  | KV キャッシュ（コンパイル済み） | Mac Mini M4 CPU | 8          | 128        | -                 |
|                  |                   |                 |            |            |                   |
| Qwen3Model 0.6B  | 通常           | Mac Mini M4 GPU | 8          | 36         | -                 |
| Qwen3Model 0.6B  | 通常（コンパイル済み）  | Mac Mini M4 GPU | 8          | -          | -                 |
| Qwen3Model 0.6B  | KV キャッシュ          | Mac Mini M4 GPU | 8          | 61         | -                 |
| Qwen3Model 0.6B  | KV キャッシュ（コンパイル済み） | Mac Mini M4 GPU | 8          | -          | -                 |
|                  |                   |                 |            |            |                   |
| Qwen3Model 0.6B  | 通常           | Nvidia A100 GPU | 8          | 184        | 2.19 GB           |
| Qwen3Model 0.6B  | 通常（コンパイル済み）  | Nvidia A100 GPU | 8          | 351        | 2.19 GB           |
| Qwen3Model 0.6B  | KV キャッシュ          | Nvidia A100 GPU | 8          | 140        | 3.13 GB           |
| Qwen3Model 0.6B  | KV キャッシュ（コンパイル済み） | Nvidia A100 GPU | 8          | 280        | 1.75 GB           |

