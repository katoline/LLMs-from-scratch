# Project Gutenberg データセットで GPT を事前学習する

このディレクトリには、Project Gutenberg が提供する無料の書籍を使って小規模な GPT モデルを学習するためのコードが含まれています。

Project Gutenberg のウェブサイトにあるとおり、「Project Gutenberg の電子書籍の大部分は、米国ではパブリックドメインです」。

Project Gutenberg が提供するリソースの利用に関する詳細は、[Project Gutenberg Permissions, Licensing and other Common Requests](https://www.gutenberg.org/policy/permission.html) ページをお読みください。

&nbsp;
## このコードの使い方

&nbsp;

### 1) データセットをダウンロードする

このセクションでは、GitHub リポジトリ [`pgcorpus/gutenberg`](https://github.com/pgcorpus/gutenberg) のコードを使って Project Gutenberg から書籍をダウンロードします。

執筆時点では、約 50 GB のディスク容量が必要で、完了までに 10〜15 時間ほどかかります。ただし、その後に Project Gutenberg がどれだけ拡大したかによっては、さらに時間がかかる場合があります。

&nbsp;
#### Linux と macOS ユーザー向けのダウンロード手順


Linux と macOS のユーザーは、次の手順でデータセットをダウンロードできます（Windows ユーザーの場合は、後述の注意を参照してください）。

1. `gutenberg` リポジトリをこのフォルダー内にローカルクローンするため、`03_bonus_pretraining_on_gutenberg` フォルダーを作業ディレクトリに設定します（提供されているスクリプト `prepare_dataset.py` と `pretraining_simple.py` を実行するために必要です）。たとえば、`LLMs-from-scratch` リポジトリのフォルダーにいる場合は、次のようにして *03_bonus_pretraining_on_gutenberg* フォルダーへ移動します:
```bash
cd ch05/03_bonus_pretraining_on_gutenberg
```

2. その中で `gutenberg` リポジトリをクローンします:
```bash
git clone https://github.com/pgcorpus/gutenberg.git
```

3. ローカルにクローンした `gutenberg` リポジトリのフォルダーへ移動します:
```bash
cd gutenberg
```

4. `gutenberg` リポジトリのフォルダーから、*requirements.txt* に定義されている必要なパッケージをインストールします:
```bash
pip install -r requirements.txt
```

5. データをダウンロードします:
```bash
python get_data.py
```

6. `03_bonus_pretraining_on_gutenberg` フォルダーに戻ります
```bash
cd ..
```

&nbsp;
#### Windows ユーザー向けの補足手順

[`pgcorpus/gutenberg`](https://github.com/pgcorpus/gutenberg) のコードは Linux と macOS の両方に対応しています。ただし、Windows ユーザーは、`subprocess` の呼び出しに `shell=True` を追加したり、`rsync` を置き換えたりするなど、小さな調整が必要です。

あるいは、Windows でこのコードをより簡単に実行する方法として、「Windows Subsystem for Linux」（WSL）機能を使う方法があります。これにより、Windows 上で Ubuntu を使った Linux 環境を実行できます。詳細については、[Microsoft の公式インストール手順](https://learn.microsoft.com/en-us/windows/wsl/install) と [チュートリアル](https://learn.microsoft.com/en-us/training/modules/wsl-introduction/) をお読みください。

WSL を使う場合は、Python 3 がインストールされていることを確認し（`python3 --version` で確認するか、Python 3.10 の場合は `sudo apt-get install -y python3.10` などでインストールします）、以下のパッケージを WSL 環境にインストールしてください:

```bash
sudo apt-get update && \
sudo apt-get upgrade -y && \
sudo apt-get install -y python3-pip && \
sudo apt-get install -y python-is-python3 && \
sudo apt-get install -y rsync
```

> **注:**
> Python のセットアップとパッケージのインストール方法については、[Python のセットアップのヒント](../../setup/01_optional-python-setup-preferences/README.md) と [本書で使う Python パッケージとライブラリのインストール](../../setup/02_installing-python-libraries/README.md) を参照してください。
>
> オプションとして、このリポジトリには Ubuntu を実行する Docker イメージも用意されています。提供されている Docker イメージでコンテナを実行する方法については、[Docker 環境のセットアップガイド](../../setup/03_optional-docker-environment/README.md) を参照してください。

&nbsp;
### 2) データセットを準備する

次に、`prepare_dataset.py` スクリプトを実行します。このスクリプトは、（執筆時点で 60,173 個ある）テキストファイルをより少ない大きなファイルに結合し、転送とアクセスをより効率的に行えるようにします:

```bash
python prepare_dataset.py \
  --data_dir gutenberg/data/raw \
  --max_size_mb 500 \
  --output_dir gutenberg_preprocessed
```

```
...
Skipping gutenberg/data/raw/PG29836_raw.txt as it does not contain primarily English text.                                     Skipping gutenberg/data/raw/PG16527_raw.txt as it does not contain primarily English text.                                     100%|██████████████████████████████████████████████████████████| 57250/57250 [25:04<00:00, 38.05it/s]
42 file(s) saved in /Users/sebastian/Developer/LLMs-from-scratch/ch05/03_bonus_pretraining_on_gutenberg/gutenberg_preprocessed
```


> **ヒント:**
> 生成されるファイルは、簡潔さを優先してプレーンテキスト形式で保存されており、事前にトークン化（tokenize）はされていません。ただし、データセットをより頻繁に使う場合や複数のエポックにわたって学習する場合は、計算時間を節約するために、データセットを事前にトークン化した形式で保存するようコードを更新するとよいでしょう。詳細は、このページ末尾の *設計上の判断と改善点* を参照してください。

> **ヒント:**
> ファイルサイズをより小さくすることもできます（例: 50 MB）。その場合はファイル数が増えますが、少数のファイルでテスト目的の短い事前学習をすばやく実行したい場合に便利です。


&nbsp;
### 3) 事前学習スクリプトを実行する

次のようにして事前学習スクリプトを実行できます。なお、追加のコマンドライン引数は、説明のために既定値を示しています:

```bash
python pretraining_simple.py \
  --data_dir "gutenberg_preprocessed" \
  --n_epochs 1 \
  --batch_size 4 \
  --output_dir model_checkpoints
```

出力は次のように表示されます:

> Total files: 3
> Tokenizing file 1 of 3: data_small/combined_1.txt
> Training ...
> Ep 1 (Step 0): Train loss 9.694, Val loss 9.724
> Ep 1 (Step 100): Train loss 6.672, Val loss 6.683
> Ep 1 (Step 200): Train loss 6.543, Val loss 6.434
> Ep 1 (Step 300): Train loss 5.772, Val loss 6.313
> Ep 1 (Step 400): Train loss 5.547, Val loss 6.249
> Ep 1 (Step 500): Train loss 6.182, Val loss 6.155
> Ep 1 (Step 600): Train loss 5.742, Val loss 6.122
> Ep 1 (Step 700): Train loss 6.309, Val loss 5.984
> Ep 1 (Step 800): Train loss 5.435, Val loss 5.975
> Ep 1 (Step 900): Train loss 5.582, Val loss 5.935
> ...
> Ep 1 (Step 31900): Train loss 3.664, Val loss 3.946
> Ep 1 (Step 32000): Train loss 3.493, Val loss 3.939
> Ep 1 (Step 32100): Train loss 3.940, Val loss 3.961
> Book processed 3h 46m 55s
> Total time elapsed 3h 46m 55s
> ETA for remaining books: 7h 33m 50s
> Tokenizing file 2 of 3: data_small/combined_2.txt
> Training ...
> Ep 1 (Step 32200): Train loss 2.982, Val loss 4.094
> Ep 1 (Step 32300): Train loss 3.920, Val loss 4.097
> ...


&nbsp;
> **ヒント:**
> 実際には、macOS または Linux を使っている場合は、`tee` コマンドを使って、端末への表示に加えてログ出力を `log.txt` ファイルに保存することをおすすめします:

```bash
python -u pretraining_simple.py | tee log.txt
```

&nbsp;
> **警告:**
> `gutenberg_preprocessed` フォルダー内の約 500 MB のテキストファイル 1 つに対する学習には、V100 GPU で約 4 時間かかります。
> このフォルダーには 47 個のファイルがあり、すべてを完了するには約 200 時間（1 週間以上）かかります。より少数のファイルで実行することをおすすめします。


&nbsp;
## 設計上の判断と改善点

このコードは、教育目的で物事をシンプルかつ最小限に保つことに重点を置いています。モデリング性能と学習効率を向上させるために、次のようにコードを改善できます:

1. `prepare_dataset.py` スクリプトを変更し、各書籍ファイルから Gutenberg の定型文（boilerplate text）を取り除く。
2. データ準備と読み込みのユーティリティを更新し、データセットを事前にトークン化してトークン化済みの形式で保存する。こうすれば、事前学習スクリプトを呼び出すたびに再トークン化する必要がなくなります。
3. `train_model_simple` スクリプトを更新し、[付録 D: 学習ループに役立つ機能を追加する](../../appendix-D/01_main-chapter-code/appendix-D.ipynb) で紹介されている機能、すなわちコサイン減衰（cosine decay）、線形ウォームアップ（linear warmup）、勾配クリッピング（gradient clipping）を追加する。
4. 事前学習スクリプトを更新してオプティマイザーの状態を保存し（第5章の *5.4 PyTorch での重みの読み込みと保存*、[ch05.ipynb](../../ch05/01_main-chapter-code/ch05.ipynb) を参照）、学習が中断された場合に既存のモデルとオプティマイザーのチェックポイントを読み込んで学習を再開できるオプションを追加する。
5. より高度なロガー（例: Weights and Biases）を追加し、損失と検証の曲線をリアルタイムで確認できるようにする
6. 分散データ並列（Distributed Data Parallel、DDP）を追加し、複数の GPU でモデルを学習する（付録 A の *A.9.3 複数の GPU を使った学習*、[DDP-script.py](../../appendix-A/01_main-chapter-code/DDP-script.py) を参照）。
7. `previous_chapter.py` スクリプトのゼロから実装した `MultiheadAttention` クラスを、[効率的なマルチヘッドアテンションの実装](../../ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb) の追加教材で実装されている効率的な `MHAPyTorchScaledDotProduct` クラスに置き換える。このクラスは PyTorch の `nn.functional.scaled_dot_product_attention` 関数を通じて Flash Attention を使用しています。
8. モデルを [torch.compile](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)（`model = torch.compile`）または [thunder](https://github.com/Lightning-AI/lightning-thunder)（`model = thunder.jit(model)`）で最適化して学習を高速化する。
9. 勾配低ランク射影（Gradient Low-Rank Projection、GaLore）を実装して、事前学習プロセスをさらに高速化する。これは、`AdamW` オプティマイザーを [GaLore Python ライブラリ](https://github.com/jiaweizzhao/GaLore) で提供されている `GaLoreAdamW` に置き換えるだけで実現できます。
