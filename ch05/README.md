# 第5章: ラベルなしデータでの事前学習

&nbsp;
## メイン章のコード

- [01_main-chapter-code](01_main-chapter-code) には、メイン章のコードが含まれています。

&nbsp;
## 追加教材

- [02_alternative_weight_loading](02_alternative_weight_loading) には、OpenAI からモデルの重みを取得できなくなった場合に、別の場所から GPT モデルの重みを読み込むためのコードが含まれています
- [03_bonus_pretraining_on_gutenberg](03_bonus_pretraining_on_gutenberg) には、Project Gutenberg の書籍コーパス全体を使って LLM をより長く事前学習するためのコードが含まれています
- [04_learning_rate_schedulers](04_learning_rate_schedulers) には、学習率スケジューラー（learning rate scheduler）と勾配クリッピング（gradient clipping）を含む、より高度な学習関数を実装したコードが含まれています
- [05_bonus_hparam_tuning](05_bonus_hparam_tuning) には、オプションのハイパーパラメーター調整スクリプトが含まれています
- [06_user_interface](06_user_interface) では、事前学習済みの LLM と対話するためのインタラクティブなユーザーインターフェースを実装しています
- [08_memory_efficient_weight_loading](08_memory_efficient_weight_loading) には、PyTorch の `load_state_dict` メソッドを使ってモデルの重みをより効率的に読み込む方法を紹介する追加ノートブックが含まれています
- [09_extending-tokenizers](09_extending-tokenizers) では、tiktoken の BPE トークナイザーに新しいトークンを追加して拡張する方法を紹介しています
- [10_llm-training-speed](10_llm-training-speed) では、LLM の学習速度を改善するための PyTorch のパフォーマンスのヒントを紹介しています
- [14_ch05_with_other_llms](14_ch05_with_other_llms) では、第5章のコードで GPT-2 を他の LLM（例: Llama 3、Qwen3）に差し替えています
- [18_muon](18_muon) では、GPT モデルの学習環境で Muon オプティマイザーを使用する方法を解説しています
- [19_cpu_mps_differences](19_cpu_mps_differences) では、CPU と MPS デバイスで動作が異なる例を集めています

&nbsp;
<a id="llm-architectures-from-scratch"></a>
## ゼロから実装する LLM アーキテクチャー

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen-overview.webp">

&nbsp;


- [07_gpt_to_llama](07_gpt_to_llama) には、GPT アーキテクチャーの実装を Llama 3.2 に変換し、Meta AI の事前学習済みの重みを読み込むための段階的なガイドが含まれています
- [11_qwen3](11_qwen3) は、Qwen3 0.6B と Qwen3 30B-A3B（混合エキスパート、Mixture-of-Experts）のゼロからの実装で、ベース、推論（reasoning）、コーディングの各モデルバリエーションの事前学習済みの重みを読み込むコードも含まれています
- [12_gemma3](12_gemma3) は、Gemma 3 270M のゼロからの実装と KV キャッシュを使った代替実装で、事前学習済みの重みを読み込むコードも含まれています
- [13_olmo3](13_olmo3) は、Olmo 3 7B と 32B（Base、Instruct、Think の各バリエーション）のゼロからの実装、および KV キャッシュを使った代替実装で、事前学習済みの重みを読み込むコードも含まれています
- [15_tiny-aya](15_tiny-aya) は、Cohere の Tiny Aya 3.35B のゼロからの実装です
- [16_qwen3.5](16_qwen3.5) は、線形アテンション（linear attention）層とフルアテンション層を組み合わせた Qwen3.5 0.8B のゼロからの実装です
- [17_gemma4](17_gemma4) は、Gemma 4 の E2B と E4B の Dense バリエーションのゼロからの実装です

&nbsp;
## この章のコード実装動画

<br>
<br>

[![動画へのリンク](https://img.youtube.com/vi/Zar2TJv-sE0/0.jpg)](https://www.youtube.com/watch?v=Zar2TJv-sE0)
