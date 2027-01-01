# 事前学習済みの LLM と対話するユーザーインターフェースの構築



この追加教材フォルダーには、下に示すように、第5章の事前学習済み LLM と対話するための ChatGPT のようなユーザーインターフェースを実行するコードが含まれています。



![Chainlit のユーザーインターフェースの例](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/chainlit/chainlit-orig.webp)



このユーザーインターフェースを実装するために、オープンソースの [Chainlit Python パッケージ](https://github.com/Chainlit/chainlit) を使用します。

&nbsp;
## ステップ 1: 依存関係をインストールする

まず、次のコマンドで `chainlit` パッケージをインストールします:

```bash
pip install chainlit
```

（代わりに `pip install -r requirements-extra.txt` を実行してもかまいません。）

&nbsp;
## ステップ 2: `app` コードを実行する

このフォルダーには 2 つのファイルがあります:

1. [`app_orig.py`](app_orig.py): OpenAI の元の GPT-2 の重みを読み込んで使用します。
2. [`app_own.py`](app_own.py): 第5章で生成した GPT-2 の重みを読み込んで使用します。このファイルを使うには、先に [`../01_main-chapter-code/ch05.ipynb`](../01_main-chapter-code/ch05.ipynb) を実行しておく必要があります。

（詳細を知るには、これらのファイルを開いて確認してください。）

ターミナルから次のいずれかのコマンドを実行して、UI サーバーを起動します:

```bash
chainlit run app_orig.py
```

または

```bash
chainlit run app_own.py
```

上記のいずれかのコマンドを実行すると、新しいブラウザータブが開き、モデルと対話できるはずです。ブラウザータブが自動的に開かない場合は、ターミナルのコマンド出力を確認し、ローカルアドレスをブラウザーのアドレスバーにコピーしてください（通常、アドレスは `http://localhost:8000` です）。
