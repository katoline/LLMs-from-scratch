# 第4章: テキストを生成する GPT モデルをゼロから実装する

&nbsp;
## メイン章のコード

- [01_main-chapter-code](01_main-chapter-code) には、メイン章のコードが含まれています。

&nbsp;
## 追加教材

- [02_performance-analysis](02_performance-analysis) には、メイン章で実装する GPT モデルの性能を分析するオプションのコードが含まれています
- [03_kv-cache](03_kv-cache) では、推論（inference）中のテキスト生成を高速化する KV キャッシュ（KV cache）を実装しています
- [07_moe](07_moe) では、混合エキスパート（Mixture-of-Experts、MoE）を解説し、実装しています
- [ch05/07_gpt_to_llama](../ch05/07_gpt_to_llama) には、GPT アーキテクチャーの実装を Llama 3.2 に変換し、Meta AI の事前学習済みの重み（weights）を読み込むための段階的なガイドが含まれています（第4章を終えた後に別のアーキテクチャーを見てみるのも面白いかもしれませんが、第5章を読んでからにしてもよいでしょう）


&nbsp;
## アテンションの代替手法

<a id="attention-alternatives"></a>

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/attention-alternatives/attention-alternatives.webp">

&nbsp;

- [04_gqa](04_gqa) では、通常のマルチヘッドアテンション（Multi-Head Attention、MHA）の代替として、ほとんどの現代的な LLM（Llama 4、gpt-oss、Qwen3、Gemma 3 など）で使われているグループ化クエリ・アテンション（Grouped-Query Attention、GQA）を紹介しています
- [05_mla](05_mla) では、通常のマルチヘッドアテンション（MHA）の代替として、DeepSeek V3 で使われているマルチヘッド潜在アテンション（Multi-Head Latent Attention、MLA）を紹介しています
- [06_swa](06_swa) では、Gemma 3 などで使われているスライディングウィンドウ・アテンション（Sliding Window Attention、SWA）を紹介しています
- [08_deltanet](08_deltanet) では、人気のある線形アテンション（linear attention）のバリエーションであるゲート付き DeltaNet（Gated DeltaNet）を解説しています（Qwen3-Next や Kimi Linear で使われています）
- [09_dsa](09_dsa) では、DeepSeek V3.2 で使われている DeepSeek スパースアテンション（DeepSeek Sparse Attention、DSA）を紹介しています
- [10_kv-sharing](10_kv-sharing) では、Gemma 4 E2B と E4B が KV キャッシュのメモリを減らすために使っている層間 KV 共有（cross-layer KV sharing）を紹介しています


&nbsp;
## その他

以下の動画では、章の内容の一部を補足資料として扱うコード実装の様子をお届けします。

<br>
<br>

[![動画へのリンク](https://img.youtube.com/vi/YSAkgEarBGE/0.jpg)](https://www.youtube.com/watch?v=YSAkgEarBGE)
