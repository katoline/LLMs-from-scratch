# オプションのセットアップ手順


このドキュメントでは、お使いのマシンをセットアップしてこのリポジトリのコードを利用するための、いくつかの方法を紹介します。上から順に各セクションを見て、自分のニーズに最も合う方法を選ぶことをおすすめします。

&nbsp;

## クイックスタート

すでにマシンに Python がインストールされている場合、最も手早く始める方法は、このコードリポジトリのルートディレクトリで次の pip インストールコマンドを実行し、[../requirements.txt](../requirements.txt) ファイルに記載されたパッケージの要件（requirements）をインストールすることです:

```bash
pip install -r requirements.txt
```

<br>

> **注:** Google Colab でノートブックを実行していて依存関係（dependencies）をインストールしたい場合は、ノートブックの先頭に新しいセルを作り、次のコードを実行するだけで済みます:
> `pip install uv && uv pip install --system -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt`
> なお、リポジトリをクローンした後、プロジェクトのルートで `uv pip install --group bonus` を実行すると、すべてのボーナス資料用の依存関係をインストールできます。後からオプションのボーナス資料を個別に確認する際に、その都度インストールしたくない場合に便利です。



下の動画では、私がパソコンで実践している Python 環境のセットアップ方法を紹介しています:

<br>
<br>

[![Link to the video](https://img.youtube.com/vi/yAcWnfsZhzo/0.jpg)](https://www.youtube.com/watch?v=yAcWnfsZhzo)


&nbsp;
# ローカル環境でのセットアップ

このセクションでは、本書のコードをローカル環境で実行するためのおすすめの方法を説明します。本書のメインの章のコードは、一般的なノートパソコンで妥当な時間内に実行できるように設計されており、特別なハードウェアは必要ありません。すべてのメインの章を M3 MacBook Air でテストしました。また、お使いのノートパソコンやデスクトップに NVIDIA の GPU が搭載されている場合、コードは自動的に GPU を利用します。

&nbsp;
## Python のセットアップ

マシンにまだ Python がセットアップされていない場合は、次のディレクトリに、私個人の Python セットアップの好みをまとめています:

- [01_optional-python-setup-preferences](./01_optional-python-setup-preferences)
- [02_installing-python-libraries](./02_installing-python-libraries)

後述の「*Docker DevContainer の使用*」セクションでは、プロジェクトの依存関係をマシンにインストールする別の方法を概説しています。

&nbsp;

## Docker DevContainer の使用

上記の「*Python のセットアップ*」セクションの代わりとして、プロジェクトの依存関係や設定を分離した開発環境を好む場合は、Docker を使う方法が非常に効果的です。この方法ならソフトウェアパッケージやライブラリを手動でインストールする必要がなくなり、一貫した開発環境を確保できます。Docker のセットアップと DevContainer の利用についての詳しい手順は次のファイルにあります:

- [03_optional-docker-environment](03_optional-docker-environment)

&nbsp;

## Visual Studio Code エディタ

コードエディタにはさまざまな優れた選択肢があります。私のおすすめは、人気のあるオープンソースの [Visual Studio Code（VSCode）](https://code.visualstudio.com) エディタです。便利なプラグインや拡張機能を追加して機能を拡張できます（詳細は下の「*VSCode 拡張機能*」セクションを参照）。macOS、Linux、Windows 向けのダウンロード方法は [VSCode の公式サイト](https://code.visualstudio.com) にあります。

&nbsp;

## VSCode 拡張機能

Visual Studio Code（VSCode）をメインのコードエディタとして使う場合は、`.vscode` サブフォルダに推奨拡張機能がまとめられています。これらの拡張機能は、このリポジトリでの作業に役立つ機能やツールを追加してくれます。

インストールするには、VSCode でこの "setup" フォルダを開き（File -> Open Folder...）、右下に表示されるポップアップメニューの "Install" ボタンをクリックします。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/vs-code-extensions.webp?1" alt="1" width="700">

別の方法として、`.vscode` 拡張機能フォルダをこの GitHub リポジトリのルートディレクトリへ移動することもできます:

```bash
mv setup/.vscode ./
```

そうすると、`LLMs-from-scratch` のメインフォルダを開くたびに、VSCode が推奨拡張機能のインストール済みかどうかを自動的に確認します。

&nbsp;

# クラウドリソース

このセクションでは、本書で紹介するコードを実行するためのクラウド上の選択肢を説明します。

このコードは専用の GPU を持たない一般的なノートパソコンやデスクトップでも実行できますが、NVIDIA の GPU を備えたクラウドプラットフォームを使うと実行時間を大幅に短縮できます。特に第 5 章から第 7 章で効果的です。

&nbsp;

## Lightning Studio の使用

クラウドで快適に開発したい場合は、[Lightning AI Studio](https://lightning.ai/) プラットフォームをおすすめします。ここでは、永続的な環境をセットアップして、クラウド上の CPU と GPU で VSCode と Jupyter Lab の両方を利用できます。

新しい Studio を起動したら、ターミナルを開いて次のセットアップ手順を実行し、リポジトリをクローンして依存関係をインストールします:

```bash
git clone https://github.com/rasbt/LLMs-from-scratch.git
cd LLMs-from-scratch
pip install -r requirements.txt
```

（Google Colab と違い、Lightning AI Studio の環境は永続的であり、CPU マシンと GPU マシンを切り替えても維持されるため、これらの手順は一度実行するだけで済みます。）

次に、実行したい Python スクリプトまたは Jupyter Notebook に移動します。必要に応じて GPU を接続してコードの実行を高速化することもできます。例えば、第 5 章で LLM を事前学習するときや、第 6 章・第 7 章でファインチューニングするときに役立ちます。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/studio.webp" alt="1" width="700">

&nbsp;

## Google Colab の使用

クラウドの Google Colab 環境を使うには、[https://colab.research.google.com/](https://colab.research.google.com/) にアクセスし、GitHub のメニューから該当する章のノートブックを開くか、下の図に示すようにノートブックを *Upload* 欄にドラッグ＆ドロップします。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/colab_1.webp" alt="1" width="700">


また、下に示すように、関連するファイル（データセットファイルや、ノートブックがインポートしている .py ファイル）も Colab 環境にアップロードするようにしてください。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/colab_2.webp" alt="2" width="700">


オプションとして、下の図のように *Runtime* を変更して、コードを GPU で実行することもできます。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/README/colab_3.webp" alt="3" width="700">


&nbsp;

# 質問がありますか？

ご質問がある場合は、この GitHub リポジトリの [Discussions](https://github.com/rasbt/LLMs-from-scratch/discussions) フォーラムからお気軽にお問い合わせください。
