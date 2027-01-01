# pixi を使ったネイティブな Python およびパッケージ管理

このチュートリアルは、`conda` や `pip` のような従来の環境・パッケージ管理ツールよりも `pixi` のネイティブなコマンドを好む人向けに、[`./native-uv.md`](native-uv.md) ドキュメントの代替として用意されています。

なお、[`./native-uv.md`](native-uv.md) で説明しているとおり、pixi は内部的に `uv add` を使用します。

Pixi と uv はどちらも Python 向けのモダンなパッケージ・環境管理ツールですが、pixi は Python だけでなく他の言語も管理できる（conda に似た）多言語対応のパッケージマネージャであり、一方の uv は超高速な依存関係の解決とパッケージインストールに最適化された Python 専用のツールです。

複数言語（Python だけではない）をサポートする多言語対応のパッケージマネージャが必要な場合や、conda に似た宣言的な環境管理のアプローチを好む場合は、uv より pixi を選ぶとよいでしょう。詳しくは公式の [pixi ドキュメント](https://pixi.sh/latest/) を参照してください。

このチュートリアルでは macOS を実行するコンピュータを使っていますが、このワークフローは Linux マシンでも同様で、他のオペレーティングシステムでも動作する可能性があります。

&nbsp;
## 1. pixi のインストール

pixi はお使いのオペレーティングシステムに応じて次のようにインストールできます。

<br>

**macOS と Linux**

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

または

```bash
wget -qO- https://pixi.sh/install.sh | sh
```

<br>

**Windows**

公式 [ドキュメント](https://pixi.sh/latest/installation/#__tabbed_1_2) からインストーラをダウンロードするか、記載されている PowerShell コマンドを実行してください。



> **注:**
> その他のインストール方法については、公式の [pixi ドキュメント](https://pixi.sh/latest/) を参照してください。


&nbsp;
## 2. Python のインストール

pixi を使って Python をインストールできます:

```bash
pixi add python=3.10
```

> **注:**
> PyTorch との互換性を確保するため、最新リリースより少なくとも 2 バージョン古い Python をインストールすることをおすすめします。例えば、最新バージョンが Python 3.13 の場合、バージョン 3.10 または 3.11 をおすすめします。最新の Python バージョンは [python.org](https://www.python.org) で確認できます。

&nbsp;
## 3. Python パッケージと依存関係のインストール

`pixi.toml` ファイル（この GitHub リポジトリのトップレベルにあるものなど）から必要なすべてのパッケージをインストールするには、ファイルがターミナルの作業ディレクトリと同じディレクトリにある前提で、次のコマンドを実行します:

```bash
pixi install
```

> **注:**
> 依存関係で問題が発生した場合（例えば Windows を使っている場合）は、いつでも pip に切り替えられます: `pixi run pip install -U -r requirements.txt`

デフォルトでは、`pixi install` はプロジェクト専用の仮想環境を別途作成します。

`pixi.toml` に記載されていない新しいパッケージは、`pixi add` でインストールできます。例えば:

```bash
pixi add packaging
```

また、`pixi remove` でパッケージを削除できます。例えば:

```bash
pixi remove packaging
```

&nbsp;
## 4. Python コードの実行

これで環境はリポジトリのコードを実行できる準備が整ったはずです。

必要に応じて、このリポジトリの `python_environment_check.py` スクリプトを実行して環境チェックを行えます:

```bash
pixi run python setup/02_installing-python-libraries/python_environment_check.py
```

<br>

**JupyterLab の起動**

次のコマンドで JupyterLab インスタンスを起動できます:

```bash
pixi run jupyter lab
```


---

質問がありますか？ [ディスカッションフォーラム](https://github.com/rasbt/LLMs-from-scratch/discussions) でお気軽にお問い合わせください。
