# 第5章: ラベルなしデータでの事前学習

### メイン章のコード

- [ch05.ipynb](ch05.ipynb) には、章に掲載されているすべてのコードが含まれています
- [previous_chapters.py](previous_chapters.py) は、前の章の `MultiHeadAttention` モジュールと `GPTModel` クラスを含む Python モジュールです。これを [ch05.ipynb](ch05.ipynb) でインポートして GPT モデルを事前学習します
- [gpt_download.py](gpt_download.py) には、事前学習済みの GPT モデルの重みをダウンロードするためのユーティリティ関数が含まれています
- [exercise-solutions.ipynb](exercise-solutions.ipynb) には、この章の演習問題の解答が含まれています

OpenAI からのダウンロードが遅い場合は、`download_and_load_gpt2("124M", models_dir="gpt2", source="hf")` を使って [Hugging Face](https://huggingface.co/rasbt/gpt2-tensorflow) から直接ダウンロードしてください。`"openai"` や `"backblaze"` も選択できます。`source` を省略すると、ダウンローダーはまず OpenAI を試し、ダウンロードに失敗した場合は Hugging Face、次に Backblaze の順に試します。

### オプションのコード

- [gpt_train.py](gpt_train.py) は、[ch05.ipynb](ch05.ipynb) で実装した GPT モデルを学習するコードをまとめた、スタンドアローンの Python スクリプトファイルです（この章を要約したコードファイルと考えるとよいでしょう）
- [gpt_generate.py](gpt_generate.py) は、[ch05.ipynb](ch05.ipynb) で実装した、OpenAI の事前学習済みモデルの重みを読み込んで使用するコードをまとめた、スタンドアローンの Python スクリプトファイルです
