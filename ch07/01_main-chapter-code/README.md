# 第7章: 指示に従うためのファインチューニング

### メイン章のコード

- [ch07.ipynb](ch07.ipynb) には、章に掲載されているすべてのコードが含まれています
- [previous_chapters.py](previous_chapters.py) は、前の章で実装して学習した GPT モデルと、この章で再利用する多くのユーティリティ関数を含む Python モジュールです
- [gpt_download.py](gpt_download.py) には、事前学習済みの GPT モデルの重みをダウンロードするためのユーティリティ関数が含まれています
- [exercise-solutions.ipynb](exercise-solutions.ipynb) には、この章の演習問題の解答が含まれています


### オプションのコード

- [load-finetuned-model.ipynb](load-finetuned-model.ipynb) は、この章で作成した指示ファインチューニング済みモデルを読み込むためのスタンドアローンの Jupyter ノートブックです

- [gpt_instruction_finetuning.py](gpt_instruction_finetuning.py) は、メイン章で説明した手順でモデルを指示ファインチューニングするためのスタンドアローンの Python スクリプトです（ファインチューニングの部分に焦点を当てて章を要約したものと考えるとよいでしょう）

使い方:

```bash
python gpt_instruction_finetuning.py
```

```
matplotlib version: 3.9.0
tiktoken version: 0.7.0
torch version: 2.3.1
tqdm version: 4.66.4
tensorflow version: 2.16.1
--------------------------------------------------
Training set length: 935
Validation set length: 55
Test set length: 110
--------------------------------------------------
Device: cpu
--------------------------------------------------
File already exists and is up-to-date: gpt2/355M/checkpoint
File already exists and is up-to-date: gpt2/355M/encoder.json
File already exists and is up-to-date: gpt2/355M/hparams.json
File already exists and is up-to-date: gpt2/355M/model.ckpt.data-00000-of-00001
File already exists and is up-to-date: gpt2/355M/model.ckpt.index
File already exists and is up-to-date: gpt2/355M/model.ckpt.meta
File already exists and is up-to-date: gpt2/355M/vocab.bpe
Loaded model: gpt2-medium (355M)
--------------------------------------------------
Initial losses
   Training loss: 3.839039182662964
   Validation loss: 3.7619192123413088
Ep 1 (Step 000000): Train loss 2.611, Val loss 2.668
Ep 1 (Step 000005): Train loss 1.161, Val loss 1.131
Ep 1 (Step 000010): Train loss 0.939, Val loss 0.973
...
Training completed in 15.66 minutes.
Plot saved as loss-plot-standalone.pdf
--------------------------------------------------
Generating responses
100%|█████████████████████████████████████████████████████████| 110/110 [06:57<00:00,  3.80s/it]
Responses saved as instruction-data-with-response-standalone.json
Model saved as gpt2-medium355M-sft-standalone.pth
```

- [ollama_evaluate.py](ollama_evaluate.py) は、メイン章で説明した手順でファインチューニング済みモデルの応答を評価するためのスタンドアローンの Python スクリプトです（評価の部分に焦点を当てて章を要約したものと考えるとよいでしょう）

使い方:

```bash
python ollama_evaluate.py --file_path instruction-data-with-response-standalone.json
```

```
Ollama running: True
Scoring entries: 100%|███████████████████████████████████████| 110/110 [01:08<00:00,  1.62it/s]
Number of scores: 110 of 110
Average score: 51.75
```

- [exercise_experiments.py](exercise_experiments.py) は、演習問題の解答を実装したオプションのスクリプトです。詳しくは [exercise-solutions.ipynb](exercise-solutions.ipynb) を参照してください
