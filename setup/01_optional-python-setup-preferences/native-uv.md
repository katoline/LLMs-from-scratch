# uv を使ったネイティブな Python およびパッケージ管理

このチュートリアルは、`uv pip` インターフェースよりも `uv` のネイティブなコマンドを好む人向けに、[README.md](./README.md) ドキュメントの「*オプション 1: uv を使う*」の代替として用意されています。`uv pip` は純粋な `pip` より高速ですが、`uv` のネイティブインターフェースはオーバーヘッドが少なく、PyPy のパッケージ依存関係管理に対するレガシーサポートを扱う必要がないため、`uv pip` よりもさらに高速です。

下の表は、さまざまな依存関係・パッケージ管理のアプローチの速度を比較したものです。この速度比較は、インストール時のパッケージ依存関係の解決に関するもので、インストールされたパッケージの実行性能ではありません。なお、パッケージのインストールはこのプロジェクトでは一度だけ行う処理なので、インストール速度だけでなく総合的な使いやすさで好みの方法を選ぶのが妥当です。


| コマンド              | 速度の比較 |
|-----------------------|-----------------|
| `conda install <pkg>` | 最も遅い（基準） |
| `pip install <pkg>`   | 上より 2〜10 倍高速 |
| `uv pip install <pkg>`| 上より 5〜10 倍高速 |
| `uv add <pkg>`        | 上より 2〜5 倍高速 |

このチュートリアルでは `uv add` に焦点を当てます。


それ以外は、[README.md](./README.md) の「*オプション 1: uv を使う*」と同様に、`uv` を使って Python をセットアップし、パッケージをインストールする手順を案内します。

このチュートリアルでは macOS を実行するコンピュータを使っていますが、このワークフローは Linux マシンでも同様で、他のオペレーティングシステムでも動作する可能性があります。


&nbsp;
## 1. uv のインストール

uv はお使いのオペレーティングシステムに応じて次のようにインストールできます。

<br>

**macOS と Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

または

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

<br>

**Windows**

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

&nbsp;

> **注:**
> その他のインストール方法については、公式の [uv ドキュメント](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer) を参照してください。

&nbsp;
## 2. Python パッケージと依存関係のインストール

`pyproject.toml` ファイル（この GitHub リポジトリのトップレベルにあるものなど）から必要なすべてのパッケージをインストールするには、ファイルがターミナルの作業ディレクトリと同じディレクトリにある前提で、次のコマンドを実行します:

```bash
uv sync --dev --python 3.11
```

> **注:**
> システムに Python 3.11 がない場合、uv がダウンロードしてインストールします。
> PyTorch との互換性を確保するため、最新リリースより 1〜3 バージョン古い Python を使うことをおすすめします。例えば、最新バージョンが Python 3.13 の場合、バージョン 3.10、3.11、3.12 をおすすめします。最新の Python バージョンは [python.org](https://www.python.org/downloads/) で確認できます。

> **注:**
> 上記のコマンドで特定の依存関係が原因で問題が起きる場合（例えば Windows を使っている場合）は、通常の pip に戻ることもできます:
> `uv add pip`
> `uv run python -m pip install -U -r requirements.txt`


なお、上記の `uv sync` コマンドは `.venv` サブフォルダに専用の仮想環境を作成します。（環境を一から作り直したい場合は、`.venv` フォルダを削除するだけで済みます。）

`pyproject.toml` に記載されていない新しいパッケージは、`uv add` でインストールできます。例えば:

```bash
uv add packaging
```

また、`uv remove` でパッケージを削除できます。例えば:

```bash
uv remove packaging
```



&nbsp;
## 3. Python コードの実行

<br>

これで環境はリポジトリのコードを実行できる準備が整ったはずです。

必要に応じて、このリポジトリの `python_environment_check.py` スクリプトを実行して環境チェックを行えます:

```bash
uv run python setup/02_installing-python-libraries/python_environment_check.py
```



<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/uv-run-check.png?1" width="700" height="auto" alt="Uv install">


<br>

**JupyterLab の起動**

次のコマンドで JupyterLab インスタンスを起動できます:

```bash
uv run jupyter lab
```

**`uv run` コマンドの省略**

`uv run` と入力するのが面倒な場合は、以下で説明するとおり仮想環境を手動で有効化できます。

macOS/Linux の場合:

```bash
source .venv/bin/activate
```

Windows（PowerShell）の場合:

```bash
.venv\Scripts\activate
```

続けて、次のコマンドでスクリプトを実行できます:

```bash
python script.py
```

そして、次のコマンドで JupyterLab を起動できます:

```bash
jupyter lab
```

&nbsp;
> **注:**
> jupyter lab コマンドで問題が起きる場合は、仮想環境内のフルパスを使って起動することもできます。例えば、Linux/macOS では `.venv/bin/jupyter lab`、Windows では `.venv\Scripts\jupyter-lab` を使います。

&nbsp;


&nbsp;

## オプション: 仮想環境を手動で管理する

別の方法として、`uv pip install` を使ってリポジトリから直接依存関係をインストールすることもできます。ただし、`uv add` のように依存関係を `uv.lock` ファイルに記録しない点に注意してください。また、仮想環境を手動で作成して有効化する必要があります:

<br>

**1. 新しい仮想環境の作成**

次のコマンドを実行して新しい仮想環境を手動で作成します。これは新しい `.venv` サブフォルダとして保存されます:

```bash
uv venv --python=python3.10
```

<br>

**2. 仮想環境の有効化**

次に、この新しい仮想環境を有効化します。

macOS/Linux の場合:

```bash
source .venv/bin/activate
```

Windows（PowerShell）の場合:

```bash
.venv\Scripts\activate
```

<br>

**3. 依存関係のインストール**

最後に、`uv pip` インターフェースを使ってリモートの場所から依存関係をインストールできます:

```bash
uv pip install -U -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt
```



---

質問がありますか？ [ディスカッションフォーラム](https://github.com/rasbt/LLMs-from-scratch/discussions) でお気軽にお問い合わせください。
