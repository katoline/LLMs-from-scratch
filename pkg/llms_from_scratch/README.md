# `llms-from-scratch` PyPI パッケージ

この任意の PyPI パッケージを使うと、*Build a Large Language Model From Scratch* の各章のコードを簡単にインポートできます。

&nbsp;
## インストール

&nbsp;
### PyPI から

公式の [Python Package Index](https://pypi.org/project/llms-from-scratch/)（PyPI）から `llms-from-scratch` パッケージをインストールします:

```bash
pip install "llms-from-scratch>=1.0.20,<2.0"
```

> **注記:** [`uv`](https://github.com/astral-sh/uv) を使用している場合は、`pip` を `uv pip` に置き換えるか、`uv add` を使用してください:

```bash
uv add "llms-from-scratch>=1.0.20,<2.0"
```



&nbsp;
### GitHub から編集可能モードでインストール

コードを変更し、その変更を開発中に反映させたい場合は、次のようにします:

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
pip install -e .
```

> **注記:** `uv` を使う場合は、次のようにします:

```bash
uv add --editable . --dev
```



&nbsp;
## パッケージの使用方法

インストールすると、次のように各章のコードをインポートできます:

```python
from llms_from_scratch.ch02 import GPTDatasetV1, create_dataloader_v1

from llms_from_scratch.ch03 import (
    SelfAttention_v1,
    SelfAttention_v2,
    CausalAttention,
    MultiHeadAttentionWrapper,
    MultiHeadAttention,
    PyTorchMultiHeadAttention # 追加教材: PyTorch の scaled_dot_product_attention を使った高速版
)

from llms_from_scratch.ch04 import (
    LayerNorm,
    GELU,
    FeedForward,
    TransformerBlock,
    GPTModel,
    GPTModelFast # 追加教材: PyTorch の scaled_dot_product_attention を使った高速版
    generate_text_simple
)

from llms_from_scratch.ch05 import (
    generate,
    train_model_simple,
    evaluate_model,
    generate_and_print_sample,
    assign,
    load_weights_into_gpt,
    text_to_token_ids,
    token_ids_to_text,
    calc_loss_batch,
    calc_loss_loader,
    plot_losses,
    download_and_load_gpt2
)

from llms_from_scratch.ch06 import (
    download_and_unzip_spam_data,
    create_balanced_dataset,
    random_split,
    SpamDataset,
    calc_accuracy_loader,
    evaluate_model,
    train_classifier_simple,
    plot_values,
    classify_review
)

from llms_from_scratch.ch07 import (
    download_and_load_file,
    format_input,
    InstructionDataset,
    custom_collate_fn,
    check_if_running,
    query_model,
    generate_model_scores
)

	
from llms_from_scratch.appendix_a import NeuralNetwork, ToyDataset

from llms_from_scratch.appendix_d import find_highest_gradient, train_model
```



&nbsp;

### GPT-2 の KV キャッシュ（KV cache）版（追加教材）

```python
from llms_from_scratch.kv_cache.gpt2 import GPTModel
from llms_from_scratch.kv_cache.generate import generate_text_simple
```

KV キャッシュの詳細については、[KV キャッシュの README](../../ch04/03_kv-cache) を参照してください。



&nbsp;

### Llama 3（追加教材）

```python
from llms_from_scratch.llama3 import (
		load_weights_into_llama,
  	Llama3Model,
    Llama3ModelFast,
    Llama3Tokenizer,
    ChatFormat,
    clean_text
)

# KV キャッシュのドロップイン（drop-in）代替品
from llms_from_scratch.kv_cache.llama3 import Llama3Model
from llms_from_scratch.kv_cache.generate import generate_text_simple
```

`llms_from_scratch.llama3` の使用方法については、[こちらの追加教材セクション](../../ch05/07_gpt_to_llama/README.md) を参照してください。

KV キャッシュの詳細については、[KV キャッシュの README](../../ch04/03_kv-cache) を参照してください。


&nbsp;
### Qwen3（追加教材）

```python
from llms_from_scratch.qwen3 import (
    load_weights_into_qwen,
    Qwen3Model,
    Qwen3Tokenizer,
)

# KV キャッシュのドロップイン代替品
from llms_from_scratch.kv_cache.qwen3 import Qwen3Model
from llms_from_scratch.kv_cache.generate import (
    generate_text_simple,
    generate_text_simple_stream
)

# バッチ（batch）推論をサポートする KV キャッシュのドロップイン代替品
from llms_from_scratch.kv_cache_batched.generate import (
    generate_text_simple,
    generate_text_simple_stream
)
from llms_from_scratch.kv_cache_batched.qwen3 import Qwen3Model
```

`llms_from_scratch.qwen3` の使用方法については、[こちらの追加教材セクション](../../ch05/11_qwen3/README.md) を参照してください。

KV キャッシュの詳細については、[KV キャッシュの README](../../ch04/03_kv-cache) を参照してください。
