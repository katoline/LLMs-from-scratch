# Olmo 3 7B と 32B をゼロから実装

このフォルダーの [standalone-olmo3.ipynb](standalone-olmo3.ipynb) Jupyter ノートブックには、Olmo 3 7B と 32B をゼロから実装したコードが含まれています。実行には約 13 GB の RAM が必要です。 

代替の [standalone-olmo3-plus-kvcache.ipynb](standalone-olmo3-plus-kv-cache.ipynb) ノートブックは、実行性能を高めるために KV キャッシュ（KV cache）を追加しています（ただし、コードの複雑さは増します）。KV キャッシュについて詳しくは、[Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) の記事を参照してください。

以下は、参照モデルとして Qwen3 と並べて比較したものです。Qwen3 0.6B のスタンドアロン ノートブックに興味がある場合は、[こちら](../11_qwen3) にあります。

<br>

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/olmo3/olmo3-7B.webp?1">

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/olmo3/olmo3-32B.webp?1">

Olmo 3 には、以下に示すようにさまざまなバリエーションがあります（アーキテクチャー（architecture）は同じで、学習パイプラインだけが異なります）:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/olmo3/olmo3-pipeline.webp?1">


&nbsp;
## Olmo 3 と Qwen3 の比較

このセクションでは、学習の詳細ではなくアーキテクチャーに焦点を当て、Qwen3 との簡単な比較を紹介します。


7B モデル:

1. 上図からわかるように、Olmo 3 のアーキテクチャーは Qwen3 と比較的似ています。ただし、これは基本的に Qwen3 ではなく、前身の Olmo 2 に着想を得た可能性が高い点に注意してください。 

2) Olmo 2 と同様、Olmo 3 は pre-norm ではなく post-norm の方式を使い続けています。Olmo 2 の論文では、これが学習を安定させることが確認されたためです。

3) 興味深いことに、7B モデルは Olmo 2 と同じくマルチヘッドアテンション（multi-head attention）を使い続けています。 
ただし、効率を高めて KV キャッシュのサイズを減らすため、現在はスライディングウィンドウアテンション（sliding-window attention）を使っています（たとえば Gemma 3 と同様です）。

次に、32B モデルです:

4) 全体としては同じアーキテクチャーを単にスケールアップしたものです。また、比率（たとえばフィードフォワード層で入力から中間サイズへ拡大する割合など）も概ね Qwen3 と一致しています。 

5) 私の推測では、語彙が小さいため当初のアーキテクチャーは Qwen3 よりやや小規模となり、直接比較できる 32B モデルを作るために、中間サイズの拡大率を Qwen3 の 5 倍から Olmo 3 の 5.4 倍に引き上げたのだと思います。 

6) また、32B モデルは（ついに！）グループ化クエリ アテンション（grouped query attention）を使っている点に注目してください。





<br>

アーキテクチャーの違いや他のアーキテクチャーとの比較について詳しくは、[The Big LLM Architecture Comparison: From DeepSeek-V3 to Kimi K2: A Look At Modern LLM Architecture Design](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) の記事を参照してください。





