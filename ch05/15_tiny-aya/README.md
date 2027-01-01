# Tiny Aya 3.35B をゼロから実装

Tiny Aya は Cohere による新しい「小型」LLM で、3B パラメーター規模のクラスで「最も高性能な多言語オープンウェイトモデル」と言われています（[発表記事](https://cohere.com/blog/cohere-labs-tiny-aya) によると、Tiny Aya は Qwen3-4B、Gemma 3 4B、Ministral 3 3B を上回る性能です）。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/tiny-aya/01.webp">



ローカルで実行して試すのに適した優れたモデルです。唯一の注意点は、オープンウェイトモデルでありながら、ライセンス条件が比較的厳しく、非商用利用のみが許可されていることです。

それはさておき、Arya は 3.35B パラメーターのモデルで、個人利用や（非商用の）研究利用に役立ついくつかのバリエーションがあります:

  - [tiny-aya-base](https://huggingface.co/CohereLabs/tiny-aya-base)（ベースモデル）
  - [tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global)（言語と地域のバランスが最も良いモデル。ノートブックのデフォルト）
  - [tiny-aya-fire](https://huggingface.co/CohereLabs/tiny-aya-fire)（南アジアの言語に最適化）
  - [tiny-aya-water](https://huggingface.co/CohereLabs/tiny-aya-water)（ヨーロッパおよびアジア太平洋の言語に最適化）
  - [tiny-aya-earth](https://huggingface.co/CohereLabs/tiny-aya-earth)（西アジアおよびアフリカの言語に最適化）



より具体的には、各モデルが最適化の対象としている言語の一覧です:

| 地域           | 言語                                                    | 最適化されたモデル |
| ---------------- | ------------------------------------------------------------ | --------------- |
| **アジア太平洋** | 繁体字中国語、広東語、ベトナム語、タガログ語、ジャワ語、クメール語、タイ語、ビルマ語、マレー語、韓国語、ラオ語、インドネシア語、簡体字中国語、日本語 | tiny-aya-water  |
| **アフリカ**       | ズールー語、アムハラ語、ハウサ語、イボ語、スワヒリ語、コサ語、ウォロフ語、ショナ語、ヨルバ語、ナイジェリア・ピジン、マラガシ語 | tiny-aya-earth  |
| **南アジア**   | テルグ語、マラーティー語、ベンガル語、タミル語、ヒンディー語、パンジャブ語、グジャラート語、ウルドゥー語、ネパール語 | tiny-aya-fire   |
| **ヨーロッパ**       | カタルーニャ語、ガリシア語、オランダ語、デンマーク語、フィンランド語、チェコ語、ポルトガル語、フランス語、リトアニア語、スロバキア語、バスク語、英語、スウェーデン語、ポーランド語、スペイン語、スロベニア語、ウクライナ語、ギリシャ語、ブークモール、ルーマニア語、セルビア語、ドイツ語、イタリア語、ロシア語、アイルランド語、ハンガリー語、ブルガリア語、クロアチア語、エストニア語、ラトビア語、ウェールズ語 | tiny-aya-water  |
| **西アジア**    | アラビア語、マルタ語、トルコ語、ヘブライ語、ペルシア語                    | tiny-aya-earth  |


アーキテクチャー（architecture）的には、Tiny Aya は古典的なデコーダー型トランスフォーマーに、いくつか注目すべき変更を加えたものです（SwiGLU やグループ化クエリ アテンション（Grouped Query Attention）など明白なものを除く）:

1. **並列トランスフォーマーブロック。** 並列トランスフォーマーブロックでは、同じ正規化済み入力を基にアテンション（attention）と MLP を計算し、その両方を 1 ステップで残差（residual）に加算します。これは、層内の逐次依存を減らして計算スループットを向上させるためだと考えられます。

2. **スライディングウィンドウアテンション（sliding-window attention）。** 具体的には、Arcee Trinity や Olmo 3 と同様にローカルとグローバルの比率を 3:1 にしています。ウィンドウサイズも 4096 です。また、Arcee と同様に、スライディングウィンドウ層では RoPE を使い、フルアテンション層では NoPE を使います。

3. **LayerNorm。** 多くのアーキテクチャーは、計算コストがやや低く性能も良好な RMSNorm に移行しました。Tiny Aya はより古典的な方式を保ち、LayerNorm を変更したバージョンを使っています（ここでの実装は標準的な LayerNorm から shift、つまりバイアスのパラメーターを除いたものです）。



&nbsp;
## ファイル

[standalone-tiny-aya.ipynb](standalone-tiny-aya.ipynb) は、Tiny Aya のアーキテクチャーを実装し、事前学習済みの重みを読み込むスタンドアロン Jupyter ノートブックです。


代替の [standalone-tiny-aya-plus-kvcache.ipynb](standalone-tiny-aya-plus-kv-cache.ipynb) ノートブックは、実行性能を高めるために KV キャッシュ（KV cache）を追加しています（ただし、コードの複雑さは増します）。KV キャッシュについて詳しくは、[Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) の記事を参照してください。


<br>

アーキテクチャーの違いや他のアーキテクチャーとの比較について詳しくは、[The Big LLM Architecture Comparison: From DeepSeek-V3 to Kimi K2: A Look At Modern LLM Architecture Design](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) の記事を参照してください。





