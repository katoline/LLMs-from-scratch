# Qwen3.5 0.8B をゼロから実装

このフォルダーには、[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) をゼロから実装したスタイルのコードが含まれています。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen3.5/03.webp">

Qwen3.5 は Qwen3-Next アーキテクチャー（architecture）に基づいており、[Beyond Standard LLMs](https://magazine.sebastianraschka.com/p/beyond-standard-llms) の記事の [2. (Linear) Attention Hybrids](https://magazine.sebastianraschka.com/i/177848019/2-linear-attention-hybrids) セクションでより詳しく説明しています

<a href="https://magazine.sebastianraschka.com/p/beyond-standard-llms"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen3.5/02.webp" width="500px"></a>

Qwen3.5 は `linear_attention` 層と `full_attention` 層を交互に組み合わせていることに注意してください。  
ノートブックはモデル全体の流れを読みやすく保ちつつ、[qwen3_5_transformers.py](qwen3_5_transformers.py) の線形アテンション（linear attention）の構成要素を再利用しています。このファイルには、Apache License 2.0 のオープンソースライセンスのもとで Hugging Face の線形アテンションのコードが含まれています。

&nbsp;
## ファイル

- [qwen3.5.ipynb](qwen3.5.ipynb): Qwen3.5 0.8B のメインノートブック実装です。
- [qwen3.5-plus-kv-cache.ipynb](qwen3.5-plus-kv-cache.ipynb): 効率化のため KV キャッシュ（KV cache）によるデコードを追加した同じモデルです。
- [qwen3_5_transformers.py](qwen3_5_transformers.py): Qwen3.5 の線形アテンションに使う Hugging Face Transformers の補助コンポーネントです。

