# Python のセットアップのヒント



Python をインストールして計算環境を整える方法はいくつかあります。ここでは私個人のおすすめを紹介します。

<br>

> **注:**
> Google Colab でノートブックを実行していて依存関係（dependencies）をインストールしたい場合は、ノートブックの先頭に新しいセルを作って次のコードを実行し、このチュートリアルの残りはスキップしてください:
> `pip install uv && uv pip install --system -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt`

以下の残りのセクションでは、ローカルマシンで Python 環境とパッケージを管理する方法を説明します。

私は長い間 [Conda](https://anaconda.org/anaconda/conda) と [pip](https://pypi.org/project/pip/) を使っていましたが、最近はパッケージをより速く効率的にインストールし、依存関係を解決できる [uv](https://github.com/astral-sh/uv) パッケージが急速に注目を集めています。

2025 年時点でよりモダンな方法である「*オプション 1: uv を使う*」から始めることをおすすめします。「*オプション 1*」で問題が起きた場合は、「*オプション 2: Conda を使う*」を検討してください。

このチュートリアルでは macOS を実行するコンピュータを使っていますが、このワークフローは Linux マシンでも同様で、他のオペレーティングシステムでも動作する可能性があります。


&nbsp;
# オプション 1: uv を使う

このセクションでは、`uv` の `uv pip` インターフェースを使って Python をセットアップし、パッケージをインストールする手順を案内します。`uv pip` インターフェースは、これまで pip を使ったことがある Python ユーザーの多くにとって、ネイティブな `uv` コマンドよりも馴染みやすいと感じられるでしょう。

&nbsp;
> **注:**
> Python をインストールして `uv` を使う方法は他にもあります。例えば、`uv` から直接 Python をインストールし、`uv pip install` の代わりに `uv add` を使うと、パッケージ管理がさらに速くなります。
>
> macOS または Linux を使っていて、ネイティブな `uv` コマンドを好む場合は、[./native-uv.md のチュートリアル](./native-uv.md) を参照してください。公式の [`uv` ドキュメント](https://docs.astral.sh/uv/) も確認することをおすすめします。
>
> `uv add` の構文は Windows ユーザーにも当てはまります。ただし、`pyproject.toml` に含まれる一部の依存関係は Windows で問題を引き起こすことがありました。そのため、Windows ユーザーには、`uv add` と似た `pixi add` のワークフローを持つ `pixi` をおすすめします。詳しくは [./native-pixi.md のチュートリアル](./native-pixi.md) を参照してください。
>
> `uv add` と `pixi add` はさらなる速度面の利点を提供しますが、`uv pip` のほうが少しユーザーフレンドリーで、初心者が始めるのに良い入門になると考えています。しかし、Python のパッケージ管理に初めて触れる人にとっては、ネイティブな `uv` インターフェースも最初から学べる良い機会です。私自身も今はそのように `uv` を使っていますが、`pip` や `conda` から移行する人にとっては参入のハードルが少し高いと感じています。




&nbsp;
## 1. Python のインストール（未インストールの場合）

これまでに手動で Python をシステムにインストールしたことがない場合は、インストールすることを強くおすすめします。そうすることで、オペレーティングシステムに組み込まれた Python との潜在的な競合を避けられ、問題を防げます。

ただし、これまでに Python をインストールしたことがある場合でも、ターミナルで次のコードを実行して、新しいバージョンの Python（3.10 以降をおすすめします）がインストールされているか確認してください:

```bash
python --version
```
3.10 以降が返れば、追加の作業は必要ありません。

&nbsp;
> **注:**
> `python --version` で Python のバージョンがインストールされていないと表示された場合は、システムが `python3` コマンドを使うように設定されている可能性があるため、`python3 --version` も確認してください。

&nbsp;
> **注:**
> PyTorch の互換性を確保するため、最新リリースより少なくとも 2 バージョン古い Python をインストールすることをおすすめします。例えば、最新バージョンが Python 3.13 の場合、バージョン 3.10 または 3.11 をおすすめします。

そのほか、Python がインストールされていない場合や古いバージョンの場合は、以下のとおりお使いのオペレーティングシステム向けにインストールできます。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/python-not-found.png" width="500" height="auto" alt="No Python Found">

<br>

**Linux（Ubuntu/Debian）**

```bash
sudo apt update
sudo apt install python3.10 python3.10-venv python3.10-dev
```

<br>

**macOS**

Homebrew を使っている場合は、次のコマンドで Python をインストールします:

```bash
brew install python@3.10
```

または、公式サイト [https://www.python.org/downloads/](https://www.python.org/downloads/) からインストーラをダウンロードして実行します。


<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/python-version.png" width="700" height="auto" alt="Python version">

<br>

**Windows**

公式サイト [https://www.python.org/downloads/](https://www.python.org/downloads/) からインストーラをダウンロードして実行します。


&nbsp;

## 2. 仮想環境の作成

システム全体のパッケージ（OS が依存している可能性があります）を変更しないように、Python パッケージは専用の仮想環境（virtual environment）にインストールすることを強くおすすめします。現在のフォルダに仮想環境を作成するには、次の 3 つの手順に従ってください。

<br>

**1. uv をインストールする**

```bash
pip install uv
```

<br>

**2. 仮想環境を作成する**

```bash
uv venv --python=python3.10
```

<br>

**3. 仮想環境を有効化する**

```bash
source .venv/bin/activate
```

&nbsp;
> **注:**
> Windows を使っている場合は、上記のコマンドを `source .venv/Scripts/activate` または `.venv/Scripts/activate` に置き換える必要があるかもしれません。



なお、新しいターミナルセッションを開始するたびに仮想環境を有効化する必要があります。例えば、ターミナルやコンピュータを再起動して翌日もプロジェクトの作業を続けたい場合は、プロジェクトのフォルダで `source .venv/bin/activate` を実行して仮想環境を再有効化してください。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/venv-activate-1.png" width="600" height="auto" alt="Venv activated">

必要に応じて、`deactivate` コマンドを実行して環境を無効化することもできます。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/venv-activate-2.png" width="800" height="auto" alt="Venv deactivated">

&nbsp;
## 3. パッケージのインストール

仮想環境を有効化したら、`uv` を使って Python パッケージをインストールできます。例えば:

```bash
uv pip install packaging
```

`requirements.txt` ファイル（この GitHub リポジトリのトップレベルにあるものなど）から必要なすべてのパッケージをインストールするには、ファイルがターミナルの作業ディレクトリと同じディレクトリにある前提で、次のコマンドを実行します:

```bash
uv pip install -r requirements.txt
```


または、リポジトリから最新の依存関係を直接インストールします:

```bash
uv pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt
```


<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/uv-install.png" width="700" height="auto" alt="Uv install">

&nbsp;

> **注:**
> 上記のコマンドで特定の依存関係が原因で問題が起きる場合（例えば Windows を使っている場合）は、通常の pip に戻ることもできます:
> `pip install -r requirements.txt`
> または
> `pip install -U -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/refs/heads/main/requirements.txt`

&nbsp;

> **ボーナス資料用のオプションの依存関係:**
> ボーナス資料全体で使われるオプションの依存関係も含めるには、プロジェクトのルートから `bonus` 依存グループをインストールします:
>  `uv pip install --group bonus`
> 後からオプションのボーナス資料を個別に確認する際に、その都度インストールしたくない場合に便利です。

<br>

**セットアップの仕上げ**

これで完了です！これで環境はリポジトリのコードを実行する準備が整ったはずです。

必要に応じて、このリポジトリの `python_environment_check.py` スクリプトを実行して環境チェックを行えます:

```bash
python setup/02_installing-python-libraries/python_environment_check.py
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/env-check.png" width="700" height="auto" alt="Environment check">

特定のパッケージで問題が発生した場合は、次のように再インストールを試してください:

```bash
uv pip install packagename
```

（ここで `packagename` はプレースホルダー名で、問題が起きているパッケージ名に置き換える必要があります。）

問題が解決しない場合は、GitHub で[ディスカッションを開始](https://github.com/rasbt/LLMs-from-scratch/discussions)するか、後述の「*オプション 2: Conda を使う*」セクションに進んでみてください。

<br>

**コードの作業を始める**

セットアップが完了したら、コードファイルを使って作業を開始できます。例えば、次のコマンドを実行して [JupyterLab](https://jupyterlab.readthedocs.io/en/latest/) を起動します:

```bash
jupyter lab
```

&nbsp;
> **注:**
> jupyter lab コマンドで問題が起きる場合は、仮想環境内のフルパスを使って起動することもできます。例えば、Linux/macOS では `.venv/bin/jupyter lab`、Windows では `.venv\Scripts\jupyter-lab` を使います。

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/uv-setup/jupyter.png" width="900" height="auto" alt="Uv install">

&nbsp;
<br>
<br>
&nbsp;

# オプション 2: Conda を使う



このセクションでは、[miniforge](https://github.com/conda-forge/miniforge) を介して [`conda`](https://anaconda.org/anaconda/conda) を使って Python をセットアップし、パッケージをインストールする手順を案内します。

このチュートリアルでは macOS を実行するコンピュータを使っていますが、このワークフローは Linux マシンでも同様で、他のオペレーティングシステムでも動作する可能性があります。


&nbsp;
## 1. Miniforge のダウンロードとインストール

[こちら](https://github.com/conda-forge/miniforge) の GitHub リポジトリから miniforge をダウンロードします。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/download.png" alt="download" width="600px">

お使いのオペレーティングシステムに応じて、`.sh`（macOS、Linux）または `.exe`（Windows）ファイルがダウンロードされるはずです。

`.sh` ファイルの場合は、コマンドラインターミナルを開いて次のコマンドを実行します:

```bash
sh ~/Desktop/Miniforge3-MacOSX-arm64.sh
```

ここで `Desktop/` は Miniforge インストーラのダウンロード先フォルダです。環境によっては `Downloads/` に置き換える必要があるかもしれません。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/miniforge-install.png" alt="miniforge-install" width="600px">

次に、ダウンロードの指示に従って進み、"Enter" で確認します。


&nbsp;
## 2. 新しい仮想環境の作成

インストールが正常に完了したら、`LLMs` という名前の新しい仮想環境を作成することをおすすめします。次のコマンドで作成できます:

```bash
conda create -n LLMs python=3.10
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/new-env.png" alt="new-env" width="600px">

> 科学計算系のライブラリの多くは、最新バージョンの Python にすぐには対応しません。そのため、PyTorch をインストールする際は、1〜2 リリース前の Python を使うのが賢明です。例えば、Python の最新バージョンが 3.13 なら、Python 3.10 または 3.11 をおすすめします。

次に、新しい仮想環境を有効化します（新しいターミナルウィンドウやタブを開くたびに実行する必要があります）:

```bash
conda activate LLMs
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/activate-env.png" alt="activate-env" width="600px">


&nbsp;
## オプション: ターミナルの見た目をカスタマイズする

どの仮想環境が有効になっているか分かるように、私と似た見た目にターミナルをカスタマイズしたい場合は、[Oh My Zsh](https://github.com/ohmyzsh/ohmyzsh) プロジェクトをチェックしてみてください。

&nbsp;
## 3. 新しい Python ライブラリのインストール



新しい Python ライブラリをインストールするには、`conda` パッケージインストーラを使えます。例えば、[JupyterLab](https://jupyter.org/install) と [watermark](https://github.com/rasbt/watermark) は次のようにインストールできます:

```bash
conda install jupyterlab watermark
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/conda-install.png" alt="conda-install" width="600px">



ライブラリのインストールに `pip` を使うこともできます。デフォルトでは、`pip` は新しい `LLMs` conda 環境にリンクされているはずです:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/check-pip.png" alt="check-pip" width="600px">

&nbsp;
## 4. PyTorch のインストール

PyTorch は他の Python ライブラリやパッケージと同様に pip でインストールできます。例えば:

```bash
pip install torch
```

ただし、PyTorch は CPU と GPU の両方に対応したコードを含む包括的なライブラリなので、インストールには追加の設定や説明が必要な場合があります（詳しくは本書の *A.1.3 Installing PyTorch* を参照してください）。

PyTorch 公式サイトのインストールガイドのメニュー（[https://pytorch.org](https://pytorch.org)）も確認することを強くおすすめします。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/01_optional-python-setup-preferences/pytorch-installer.jpg" width="600px">

&nbsp;
## 5. 本書で使う Python パッケージとライブラリのインストール

必要なライブラリのインストール手順については、[本書で使う Python パッケージとライブラリのインストール](../02_installing-python-libraries/README.md) ドキュメントを参照してください。

<br>

---




質問がありますか？ [ディスカッションフォーラム](https://github.com/rasbt/LLMs-from-scratch/discussions) でお気軽にお問い合わせください。
