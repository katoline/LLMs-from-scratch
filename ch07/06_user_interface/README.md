# 指示でファインチューニングした GPT モデルと対話するためのユーザーインターフェースの構築



この追加教材フォルダーには、下に示すように、第7章の指示でファインチューニングした GPT と対話するための ChatGPT のようなユーザーインターフェースを実行するコードが含まれています。



![Chainlit のユーザーインターフェースの例](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/chainlit/chainlit-sft.webp?2)



このユーザーインターフェースを実装するために、オープンソースの [Chainlit Python パッケージ](https://github.com/Chainlit/chainlit) を使用します。

&nbsp;
## ステップ 1: 依存関係をインストールする

まず、次のコマンドで `chainlit` パッケージをインストールします。

```bash
pip install chainlit
```

（代わりに `pip install -r requirements-extra.txt` を実行してもかまいません。）

&nbsp;
## ステップ 2: `app` コードを実行する

[`app.py`](app.py) ファイルには UI のコードが含まれています。詳細を知るには、このファイルを開いて確認してください。

このファイルは、第7章で生成した GPT-2 の重みを読み込んで使用します。そのためには、先に [`../01_main-chapter-code/ch07.ipynb`](../01_main-chapter-code/ch07.ipynb) を実行しておく必要があります。

UI サーバーを起動するには、ターミナルから次のコマンドを実行します:

```bash
chainlit run app.py
```

上記のコマンドを実行すると、新しいブラウザータブが開き、モデルと対話できるはずです。ブラウザータブが自動的に開かない場合は、ターミナルのコマンド出力を確認し、ローカルアドレスをブラウザーのアドレスバーにコピーしてください（通常、アドレスは `http://localhost:8000` です）。