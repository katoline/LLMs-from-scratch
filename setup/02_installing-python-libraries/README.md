# 本書で使う Python パッケージとライブラリのインストール

このドキュメントでは、インストールした Python のバージョンとパッケージを再確認する方法を詳しく説明します。（Python と Python パッケージのインストールについては、[../01_optional-python-setup-preferences](../01_optional-python-setup-preferences) フォルダを参照してください。）

本書では、[こちら](https://github.com/rasbt/LLMs-from-scratch/blob/main/requirements.txt) に記載のライブラリを使用しました。これらのライブラリは新しいバージョンでも互換性がある可能性が高いです。ただし、コードに問題が起きた場合は、ここに記載のライブラリのバージョンをフォールバックとして試してみてください。



> **注:**
> [オプション 1: uv を使う](../01_optional-python-setup-preferences/README.md) で説明したとおり `uv` を使っている場合は、以下のコマンドの `pip` を `uv pip` に置き換えられます。例えば、`pip install -r requirements.txt` は `uv pip install -r requirements.txt` になります。



これらの要件を最も簡単にインストールするには、このコードリポジトリのルートディレクトリにある `requirements.txt` ファイルを使って、次のコマンドを実行します:

```bash
pip install -r requirements.txt
```

または、次のように GitHub の URL からインストールすることもできます:

```bash
pip install -r https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/requirements.txt
```


その後、インストールが完了したら、次のコマンドでパッケージがすべてインストールされ最新状態であることを確認してください:

```bash
python python_environment_check.py
```

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/check_1.jpg" width="600px">

このディレクトリにある `python_environment_check.ipynb` を実行して JupyterLab 内でバージョンを確認することもおすすめします。理想的には上記と同じ結果が得られるはずです。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/check_2.jpg" width="500px">

次のような問題が表示される場合は、JupyterLab インスタンスが誤った conda 環境に接続している可能性が高いです:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/jupyter-issues.jpg" width="450px">

その場合は、`watermark` を使って、JupyterLab インスタンスを正しい conda 環境で開いているか確認するとよいでしょう（`--conda` フラグを使います）:

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/watermark.jpg" width="350px">


&nbsp;
## PyTorch のインストール

PyTorch は他の Python ライブラリやパッケージと同様に pip でインストールできます。例えば:

```bash
pip install torch
```

ただし、PyTorch は CPU と GPU の両方に対応したコードを含む包括的なライブラリなので、インストールには追加の設定や説明が必要な場合があります（詳しくは本書の *A.1.3 Installing PyTorch* を参照してください）。

PyTorch 公式サイトのインストールガイドのメニュー（[https://pytorch.org](https://pytorch.org)）も確認することを強くおすすめします。

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/setup/02_installing-python-libraries/pytorch-installer.jpg" width="600px">

<br>



&nbsp;
## JupyterLab のヒント

Notebook のコードを VSCode ではなく JupyterLab で表示する場合は、JupyterLab（デフォルト設定）の最近のバージョンにスクロールの不具合がある点に注意してください。私のおすすめは Settings -> Settings Editor に移動して "Windowing mode" を "none" に変更することです（下図参照）。これで問題が解決するようです。


![Jupyter Glitch 1](https://sebastianraschka.com/images/reasoning-from-scratch-images/bonus/setup/jupyter_glitching_1.webp)

<br>

![Jupyter Glitch 2](https://sebastianraschka.com/images/reasoning-from-scratch-images/bonus/setup/jupyter_glitching_2.webp)

<br>

---



質問がありますか？ [ディスカッションフォーラム](https://github.com/rasbt/LLMs-from-scratch/discussions) でお気軽にお問い合わせください。
