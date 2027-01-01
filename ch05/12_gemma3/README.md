# Gemma 3 270M をゼロから実装

このフォルダーの [standalone-gemma3.ipynb](standalone-gemma3.ipynb) Jupyter ノートブックには、Gemma 3 270M をゼロから実装したコードが含まれています。実行には約 2 GB の RAM が必要です。 

代替の [standalone-gemma3-plus-kvcache.ipynb](standalone-gemma3-plus-kvcache.ipynb) ノートブックは、実行性能を高めるために KV キャッシュ（KV cache）を追加しています（ただし、コードの複雑さは増します）。KV キャッシュについて詳しくは、[Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) の記事を参照してください。

| モデル             | モード              | ハードウェア        | トークン/秒 | GPU メモリ（VRAM） |
| ----------------- | ----------------- | --------------- | ---------- | ----------------- |
| Gemma3Model 270M  | 通常           | Mac Mini M4 CPU | 8          | -                 |
| Gemma3Model 270M  | 通常（コンパイル済み）  | Mac Mini M4 CPU | 9          | -                 |
| Gemma3Model 270M  | KV キャッシュ          | Mac Mini M4 CPU | 130        | -                 |
| Gemma3Model 270M  | KV キャッシュ（コンパイル済み） | Mac Mini M4 CPU | 224        | -                 |
|                   |                   |                 |            |                   |
| Gemma3Model 270M  | 通常           | Mac Mini M4 GPU | 16         | -                 |
| Gemma3Model 270M  | 通常（コンパイル済み）  | Mac Mini M4 GPU | エラー      | -                 |
| Gemma3Model 270M  | KV キャッシュ          | Mac Mini M4 GPU | 23         | -                 |
| Gemma3Model 270M  | KV キャッシュ（コンパイル済み） | Mac Mini M4 GPU | エラー      | -                 |
|                   |                   |                 |            |                   |
| Gemma3Model 270M  | 通常           | Nvidia A100 GPU | 28         | 1.84 GB           |
| Gemma3Model 270M  | 通常（コンパイル済み）  | Nvidia A100 GPU | 128        | 2.12 GB           |
| Gemma3Model 270M  | KV キャッシュ          | Nvidia A100 GPU | 26         | 1.77 GB           |
| Gemma3Model 270M  | KV キャッシュ（コンパイル済み） | Nvidia A100 GPU | 99         | 2.12 GB           |


以下は、参照モデルとして Qwen3 0.6B と並べて比較したものです。Qwen3 0.6B のスタンドアロン ノートブックに興味がある場合は、[こちら](../11_qwen3) にあります。

<br>

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/gemma3/gemma3-vs-qwen3.webp">

<br>

アーキテクチャー（architecture）の違いや他のアーキテクチャーとの比較について詳しくは、[The Big LLM Architecture Comparison: From DeepSeek-V3 to Kimi K2: A Look At Modern LLM Architecture Design](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) の記事を参照してください。





