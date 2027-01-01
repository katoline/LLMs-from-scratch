# チャットインターフェースを使った Qwen3 のゼロからの実装



この追加教材フォルダーには、事前学習済みの Qwen3 モデルと対話するための ChatGPT 風のユーザーインターフェースを実行するコードが含まれています。



![Chainlit UI example](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen3-chainlit.gif)



このユーザーインターフェースの実装には、オープンソースの [Chainlit Python package](https://github.com/Chainlit/chainlit) を使用します。

&nbsp;
## ステップ 1: 依存パッケージのインストール

まず、[requirements-extra.txt](requirements-extra.txt) に記載された `chainlit` パッケージと依存パッケージを次のコマンドでインストールします:

```bash
pip install -r requirements-extra.txt
```

`uv` を使っている場合は次のコマンドです:

```bash
uv pip install -r requirements-extra.txt
```



&nbsp;

## ステップ 2: `app` コードの実行

このフォルダーには 2 つのファイルがあります:

1. [`qwen3-chat-interface.py`](qwen3-chat-interface.py): Qwen3 0.6B モデルを thinking モードで読み込んで使用するファイルです。 
2. [`qwen3-chat-interface-multiturn.py`](qwen3-chat-interface-multiturn.py): 上と同じですが、メッセージ履歴を記憶するように設定されています。

（詳しく知るには、これらのファイルを開いて確認してください。）

ターミナルから次のいずれかのコマンドを実行して UI サーバーを起動します:

```bash
chainlit run qwen3-chat-interface.py
```

`uv` を使っている場合は次のコマンドです:

```bash
uv run chainlit run qwen3-chat-interface.py
```

上記のいずれかのコマンドを実行すると、ブラウザーの新しいタブが開き、モデルと対話できます。ブラウザーのタブが自動で開かない場合は、ターミナルの出力を確認し、ローカルアドレスをブラウザーのアドレスバーにコピーしてください（通常、アドレスは `http://localhost:8000` です）。
