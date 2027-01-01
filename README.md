# Build a Large Language Model (From Scratch)

このリポジトリは、GPT のような大規模言語モデル（LLM）を開発し、事前学習（pretraining）とファインチューニング（finetuning）を行うためのコードを含む、書籍 [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D) の公式コードリポジトリです。

<br>
<br>

<a href="https://amzn.to/4fqvn0D"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/cover.jpg?123" width="250px"></a>

<br>

[*Build a Large Language Model (From Scratch)*](https://mng.bz/orYv) では、大規模言語モデル（LLM）を一から順を追ってコーディングし、その仕組みを内側から理解します。本書では、明確な文章、図、例を使って各段階を解説しながら、自分だけの LLM を作る手順を示します。

本書で紹介する、教育目的で小規模ながら実用的なモデルを学習・開発する方法は、ChatGPT の背後にあるモデルのような大規模な基盤モデル（foundational models）を構築する手法に沿ったものです。さらに、本書には、より大規模な事前学習済みモデルの重み（weights）を読み込んでファインチューニングするためのコードも含まれています。

- 公式の[ソースコードリポジトリ](https://github.com/rasbt/LLMs-from-scratch)へのリンク
- [Manning（出版社のウェブサイト）での書籍ページ](https://mng.bz/orYv)へのリンク
- [Amazon.com での書籍ページ](https://www.amazon.com/gp/product/1633437167)へのリンク
- ISBN 9781633437166

<a href="https://mng.bz/orYv#reviews"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/other/reviews.png" width="220px"></a>


<br>
<br>

このリポジトリのコピーをダウンロードするには、[Download ZIP](https://github.com/rasbt/LLMs-from-scratch/archive/refs/heads/main.zip) ボタンをクリックするか、ターミナルで次のコマンドを実行してください:

```bash
git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git
```

<br>

（Manning のウェブサイトからコードバンドルをダウンロードした場合は、最新の更新を確認するため、GitHub の公式コードリポジトリ [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) にアクセスすることをおすすめします。）

<br>
<br>


# 目次

この `README.md` ファイルは Markdown（`.md`）形式です。Manning のウェブサイトからコードバンドルをダウンロードしてローカルコンピューターで閲覧している場合は、正しく表示できる Markdown エディターまたはプレビューアーを使うことをおすすめします。まだ Markdown エディターをインストールしていない場合は、無料の [Ghostwriter](https://ghostwriter.kde.org) が便利です。

あるいは、ブラウザーで GitHub の [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) にアクセスして、このファイルやその他のファイルを閲覧することもできます。GitHub は Markdown を自動的にレンダリングします。

<br>
<br>


> **ヒント:**
> Python と Python パッケージのインストール、およびコード実行環境のセットアップについて知りたい場合は、[setup](setup) ディレクトリにある [README.md](setup/README.md) ファイルを読むことをおすすめします。

<br>
<br>

[![Code tests Linux](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml)
[![Code tests Windows](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml)
[![Code tests macOS](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml)

- [トラブルシューティングガイド](./troubleshooting.md)


| 章のタイトル                                              | メインコード（すぐに参照する用）                                                                                                    | すべてのコードと補足資料      |
|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| [セットアップの推奨事項](setup) <br/>[本書を効果的に読むには](https://sebastianraschka.com/blog/2025/reading-books.html)                            | -                                                                                                                               | -                             |
| 第 1 章: 大規模言語モデルの理解                  | コードなし                                                                                                                         | -                             |
| 第 2 章: テキストデータの扱い                               | - [ch02.ipynb](ch02/01_main-chapter-code/ch02.ipynb)<br/>- [dataloader.ipynb](ch02/01_main-chapter-code/dataloader.ipynb)（まとめ）<br/>- [exercise-solutions.ipynb](ch02/01_main-chapter-code/exercise-solutions.ipynb)               | [./ch02](./ch02)            |
| 第 3 章: アテンション（attention）機構の実装                          | - [ch03.ipynb](ch03/01_main-chapter-code/ch03.ipynb)<br/>- [multihead-attention.ipynb](ch03/01_main-chapter-code/multihead-attention.ipynb)（まとめ） <br/>- [exercise-solutions.ipynb](ch03/01_main-chapter-code/exercise-solutions.ipynb)| [./ch03](./ch03)             |
| 第 4 章: GPT モデルをゼロから実装する                | - [ch04.ipynb](ch04/01_main-chapter-code/ch04.ipynb)<br/>- [gpt.py](ch04/01_main-chapter-code/gpt.py)（まとめ）<br/>- [exercise-solutions.ipynb](ch04/01_main-chapter-code/exercise-solutions.ipynb) | [./ch04](./ch04)           |
| 第 5 章: ラベルなしデータでの事前学習                        | - [ch05.ipynb](ch05/01_main-chapter-code/ch05.ipynb)<br/>- [gpt_train.py](ch05/01_main-chapter-code/gpt_train.py)（まとめ） <br/>- [gpt_generate.py](ch05/01_main-chapter-code/gpt_generate.py)（まとめ） <br/>- [exercise-solutions.ipynb](ch05/01_main-chapter-code/exercise-solutions.ipynb) | [./ch05](./ch05)              |
| 第 6 章: テキスト分類のためのファインチューニング                   | - [ch06.ipynb](ch06/01_main-chapter-code/ch06.ipynb)  <br/>- [gpt_class_finetune.py](ch06/01_main-chapter-code/gpt_class_finetune.py)  <br/>- [exercise-solutions.ipynb](ch06/01_main-chapter-code/exercise-solutions.ipynb) | [./ch06](./ch06)              |
| 第 7 章: 指示に従うためのファインチューニング                    | - [ch07.ipynb](ch07/01_main-chapter-code/ch07.ipynb)<br/>- [gpt_instruction_finetuning.py](ch07/01_main-chapter-code/gpt_instruction_finetuning.py)（まとめ）<br/>- [ollama_evaluate.py](ch07/01_main-chapter-code/ollama_evaluate.py)（まとめ）<br/>- [exercise-solutions.ipynb](ch07/01_main-chapter-code/exercise-solutions.ipynb) | [./ch07](./ch07)  |
| 付録 A: PyTorch 入門                        | - [code-part1.ipynb](appendix-A/01_main-chapter-code/code-part1.ipynb)<br/>- [code-part2.ipynb](appendix-A/01_main-chapter-code/code-part2.ipynb)<br/>- [DDP-script.py](appendix-A/01_main-chapter-code/DDP-script.py)<br/>- [exercise-solutions.ipynb](appendix-A/01_main-chapter-code/exercise-solutions.ipynb) | [./appendix-A](./appendix-A) |
| 付録 B: 参考文献と関連資料                 | コードなし                                                                                                                         | [./appendix-B](./appendix-B) |
| 付録 C: 演習問題の解答                             | - [演習問題の解答一覧](appendix-C)                                                                 | [./appendix-C](./appendix-C) |
| 付録 D: 学習ループに役立つ機能を追加する | - [appendix-D.ipynb](appendix-D/01_main-chapter-code/appendix-D.ipynb)                                                          | [./appendix-D](./appendix-D)  |
| 付録 E: LoRA によるパラメーター効率のよいファインチューニング       | - [appendix-E.ipynb](appendix-E/01_main-chapter-code/appendix-E.ipynb)                                                          | [./appendix-E](./appendix-E) |

<br>
&nbsp;

以下のメンタルモデルは、本書で扱う内容を要約したものです。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg" width="650px">


<br>
&nbsp;

## 前提知識

最も重要な前提は、Python プログラミングの確かな基礎力です。
この知識があれば、LLM の魅力的な世界を探求し、
本書で紹介する概念やコード例を理解するための準備が整います。

深層ニューラルネットワーク（deep neural networks）の経験がある方なら、いくつかの概念をより身近に感じられるでしょう。LLM はこれらのアーキテクチャーを土台にしているからです。

本書では、外部の LLM ライブラリーを使わず、PyTorch を使ってコードを一から実装します。PyTorch に習熟している必要はありませんが、PyTorch の基本に慣れていると便利です。PyTorch を初めて使う方は、付録 A に簡潔な PyTorch 入門を用意しています。あるいは、基礎を学ぶには私の書籍 [PyTorch in One Hour: From Tensors to Training Neural Networks on Multiple GPUs](https://sebastianraschka.com/teaching/pytorch-1h/) も役立つでしょう。



<br>
&nbsp;

## ハードウェア要件

本書のメイン章のコードは、通常のノート PC で妥当な時間内に実行できるように設計されており、特別なハードウェアは必要ありません。この方針により、幅広い読者が内容に取り組めるようになっています。また、コードは GPU が利用可能な場合、自動的に GPU を使用します。詳しい推奨事項については、[setup](https://github.com/rasbt/LLMs-from-scratch/blob/main/setup/README.md) のドキュメントを参照してください。


&nbsp;
## 動画コース

本書の各章を一緒にコードで実装していく、17 時間 15 分の[伴走動画コース](https://www.manning.com/livevideo/master-and-build-large-language-models)です。コースは本書の構成を反映した章とセクションでまとめられており、書籍に代わる単独の教材としても、書籍と並べてコードを書きながら学ぶ補足教材としても利用できます。

<a href="https://www.manning.com/livevideo/master-and-build-large-language-models"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/video-screenshot.webp?123" width="350px"></a>


&nbsp;


## 関連書籍／続編

[*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B) は単独でも読める書籍ですが、*Build A Large Language Model (From Scratch)* の続編と見なすこともできます。

この書籍は事前学習済みモデルから始め、推論時（inference-time）スケーリング、強化学習（reinforcement learning）、蒸留（distillation）など、さまざまな推論（reasoning）手法を実装してモデルの推論能力を向上させます。

*Build A Large Language Model (From Scratch)* と同様に、[*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B) もこれらの手法を一から実装する実践的なアプローチを取っています。

<a href="https://mng.bz/lZ5B"><img src="https://sebastianraschka.com/images/reasoning-from-scratch-images/cover.webp?123" width="120px"></a>

- [Amazon のページ](https://amzn.to/4aAKiFY)
- [Manning のページ](https://mng.bz/lZ5B)
- [GitHub リポジトリ](https://github.com/rasbt/reasoning-from-scratch)

<br>

&nbsp;
## 演習問題

本書の各章にはいくつかの演習問題があります。解答は付録 C にまとめてあり、対応するコードノートブックはこのリポジトリの各章のメインフォルダーにあります（例: [./ch02/01_main-chapter-code/exercise-solutions.ipynb](./ch02/01_main-chapter-code/exercise-solutions.ipynb)）。

コード演習に加えて、Manning のウェブサイトから、[Test Yourself On Build a Large Language Model (From Scratch)](https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch) という 170 ページの無料 PDF をダウンロードできます。各章につき約 30 問のクイズと解答が収録されており、理解度を確認するのに役立ちます。

<a href="https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/test-yourself-cover.jpg?123" width="150px"></a>

&nbsp;
## 追加教材

いくつかのフォルダーには、興味のある読者向けの追加教材として任意の資料が含まれています。
- **セットアップ**
  - [Python セットアップのヒント](setup/01_optional-python-setup-preferences)
  - [本書で使用する Python パッケージとライブラリーのインストール](setup/02_installing-python-libraries)
  - [Docker 環境のセットアップガイド](setup/03_optional-docker-environment)

- **第 2 章: テキストデータの扱い**
  - [Byte Pair Encoding（BPE）トークナイザー（tokenizer）を一から実装](ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb)
  - [さまざまな Byte Pair Encoding（BPE）実装の比較](ch02/02_bonus_bytepair-encoder)
  - [埋め込み層（embedding layers）と線形層（linear layers）の違いを理解する](ch02/03_bonus_embedding-vs-matmul)
  - [簡単な数値でデータローダー（dataloader）の直感を身につける](ch02/04_bonus_dataloader-intuition)
  - [BPE をゼロから実装](ch02/05_bpe-from-scratch)
  - [SimpleTokenizerV3 のバリアント](ch02/06_bonus_simple-tokenizer-v3)
  - [PyTorch のテンソルビューを使ったスライディングウィンドウによるデータ読み込み](ch02/07_bonus_efficient-data-loader)。[Dmitry Labazkin 氏の提案](https://github.com/rasbt/LLMs-from-scratch/discussions/745) に基づいています。

- **第 3 章: アテンション機構の実装**
  - [効率的なマルチヘッドアテンション（multi-head attention）実装の比較](ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb)
  - [PyTorch のバッファー（buffers）を理解する](ch03/03_understanding-buffers/understanding-buffers.ipynb)

- **第 4 章: GPT モデルをゼロから実装する**
  - [FLOPs 分析](ch04/02_performance-analysis/flops-analysis.ipynb)
  - [KV キャッシュ（KV cache）](ch04/03_kv-cache)
  - [アテンションの代替手法](ch04/#attention-alternatives)
    - [グループ化クエリ・アテンション（Grouped-Query Attention）](ch04/04_gqa)
    - [マルチヘッド潜在アテンション（Multi-Head Latent Attention）](ch04/05_mla)
    - [スライディングウィンドウ・アテンション（Sliding Window Attention）](ch04/06_swa)
    - [ゲート付き DeltaNet（Gated DeltaNet）](ch04/08_deltanet)
    - [DeepSeek スパースアテンション（DeepSeek Sparse Attention、DSA）](ch04/09_dsa)
    - [層間 KV 共有（Cross-Layer KV Sharing）](ch04/10_kv-sharing)
  - [混合エキスパート（Mixture-of-Experts、MoE）](ch04/07_moe)

- **第 5 章: ラベルなしデータでの事前学習**
  - [重み読み込みの代替手法](ch05/02_alternative_weight_loading/)
  - [Project Gutenberg データセットで GPT を事前学習する](ch05/03_bonus_pretraining_on_gutenberg)
  - [学習ループに役立つ機能を追加する](ch05/04_learning_rate_schedulers)
  - [CPU と MPS デバイス間の差異](ch05/19_cpu_mps_differences)
  - [事前学習のためのハイパーパラメーターの最適化](ch05/05_bonus_hparam_tuning)
  - [事前学習済み LLM と対話するユーザーインターフェースの構築](ch05/06_user_interface)
  - [GPT を Llama に変換する](ch05/07_gpt_to_llama)
  - [メモリー効率のよいモデル重みの読み込み](ch05/08_memory_efficient_weight_loading/memory-efficient-state-dict.ipynb)
  - [Tiktoken の BPE トークナイザーに新しいトークンを追加して拡張する](ch05/09_extending-tokenizers/extend-tiktoken.ipynb)
  - [LLM 学習を高速化する PyTorch パフォーマンスのヒント](ch05/10_llm-training-speed)
  - [LLM アーキテクチャー](ch05/#llm-architectures-from-scratch)
    - [Llama 3.2 をゼロから実装](ch05/07_gpt_to_llama/standalone-llama32.ipynb)
    - [Qwen3 の Dense モデルと Mixture-of-Experts（MoE）モデルをゼロから実装](ch05/11_qwen3/)
    - [Gemma 3 をゼロから実装](ch05/12_gemma3/)
    - [Olmo 3 をゼロから実装](ch05/13_olmo3/)
    - [Tiny Aya をゼロから実装](ch05/15_tiny-aya/)
    - [Qwen3.5 をゼロから実装](ch05/16_qwen3.5/)
    - [Gemma 4 E2B と E4B をゼロから実装](ch05/17_gemma4/)
  - [他の LLM をドロップイン代替として使った第 5 章（例: Llama 3、Qwen 3）](ch05/14_ch05_with_other_llms/)
- **第 6 章: 分類のためのファインチューニング**
  - [異なる層のファインチューニングとより大規模なモデルの使用に関する追加実験](ch06/02_bonus_additional-experiments)
  - [5 万件の IMDb 映画レビューデータセットでさまざまなモデルをファインチューニングする](ch06/03_bonus_imdb-classification)
  - [GPT ベースのスパム分類器と対話するユーザーインターフェースの構築](ch06/04_user_interface)
- **第 7 章: 指示に従うためのファインチューニング**
  - [ほぼ重複する項目の検出と受動態エントリー作成のためのデータセットユーティリティ](ch07/02_dataset-utilities)
  - [OpenAI API と Ollama を使った指示への応答の評価](ch07/03_model-evaluation)
  - [指示ファインチューニング用のデータセットを生成する](ch07/05_dataset-generation/llama3-ollama.ipynb)
  - [指示ファインチューニング用のデータセットを改善する](ch07/05_dataset-generation/reflection-gpt4.ipynb)
  - [Llama 3.1 70B と Ollama を使って選好データセットを生成する](ch07/04_preference-tuning-with-dpo/create-preference-data-ollama.ipynb)
  - [直接選好最適化（Direct Preference Optimization、DPO）による LLM のアラインメント](ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb)
  - [指示でファインチューニングした GPT モデルと対話するユーザーインターフェースの構築](ch07/06_user_interface)

[Reasoning From Scratch](https://github.com/rasbt/reasoning-from-scratch) リポジトリの追加教材:

- **Qwen3（ゼロから実装）の基本**
  - [Qwen3 ソースコードの解説](https://github.com/rasbt/reasoning-from-scratch/blob/main/chC/01_main-chapter-code/chC_main.ipynb)
  - [最適化された Qwen3](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch02/03_optimized-LLM)

- **評価**
  - [検証器ベースの評価（MATH-500）](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch03)
  - [多肢選択評価（MMLU）](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/02_mmlu)
  - [LLM リーダーボード評価](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/03_leaderboards)
  - [LLM を審査役にする評価（LLM-as-a-Judge）](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/04_llm-judge)
- **推論スケーリング**
  - [自己整合性（Self-Consistency）](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch04/01_main-chapter-code/ch04_main.ipynb)
  - [自己改善（Self-Refinement）](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch05/01_main-chapter-code/ch05_main.ipynb)

- **強化学習**（RL）
  - [GRPO を使った RLVR をゼロから実装](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch06/01_main-chapter-code/ch06_main.ipynb)


<br>
&nbsp;

## 質問・フィードバック・リポジトリへの貢献


あらゆる種類のフィードバックを歓迎します。[Manning フォーラム](https://livebook.manning.com/forum?product=raschka&page=1) または [GitHub Discussions](https://github.com/rasbt/LLMs-from-scratch/discussions) を通じて共有していただくのが最適です。同様に、質問がある場合や、他の人とアイデアを出し合いたい場合も、遠慮なくフォーラムに投稿してください。

このリポジトリは印刷書籍に対応するコードを含んでいるため、現在のところ、メイン章のコードの内容を拡張する貢献は受け付けられません。印刷書籍との差異が生じるためです。一貫性を保つことで、すべての読者が快適に学べるようにしています。


&nbsp;
## 引用

本書またはコードが研究に役立つ場合は、引用を検討していただければ幸いです。

シカゴ形式の引用:

> Raschka, Sebastian. *Build A Large Language Model (From Scratch)*. Manning, 2024. ISBN: 978-1633437166.

BibTeX エントリー:

```
@book{build-llms-from-scratch-book,
  author       = {Sebastian Raschka},
  title        = {Build A Large Language Model (From Scratch)},
  publisher    = {Manning},
  year         = {2024},
  isbn         = {978-1633437166},
  url          = {https://www.manning.com/books/build-a-large-language-model-from-scratch},
  github       = {https://github.com/rasbt/LLMs-from-scratch}
}
```
