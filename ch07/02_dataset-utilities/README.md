# 第7章: 指示に従うためのファインチューニング

このフォルダーには、指示データセットを準備するために使えるユーティリティコードが含まれています。

追加のパッケージ要件をインストールするには、次のコマンドを実行します:

```bash
pip install -r requirements-extra.txt
```





### ほぼ重複する項目の検出

`find-near-duplicates.py` 関数は、指示データセット内の重複やほぼ重複する項目を特定するために使えます。例:



```bash
python find-near-duplicates.py --json_file instruction-examples.json
```

```
scikit-learn version: 1.3.1


==================================================
Searching 'instruction' for duplicates ...
==================================================
Duplicate pair found with similarity 0.94:
1. Edit the following sentence to make it more formal.
2. Edit the sentence to make it more formal.

Duplicate pair found with similarity 1.00:
1. Name a dwarf planet in our solar system.
2. Name a dwarf planet in our solar system.

Duplicate pair found with similarity 0.91:
1. Change the sentences from active voice to passive voice.
2. Change the sentence from passive to active voice.



==================================================
Searching 'input' for duplicates ...
==================================================
No duplicates found


==================================================
Searching 'output' for duplicates ...
==================================================
Duplicate pair found with similarity 1.00:
1. One dwarf planet in our solar system is Pluto.
2. One dwarf planet in our solar system is Pluto.


```

&nbsp;
`--threshold` 設定で 0 から 1 の値を指定すると、感度を下げたり上げたりできます。
デフォルトのしきい値は 0.9 です。



&nbsp;
 ## 受動態エントリーの作成

 - [create-passive-voice-entries.ipynb](create-passive-voice-entries.ipynb) ノートブックは、下の例に示すように、OpenAI の GPT-4 を使って指示データセットの「受動態（passive voice）」エントリーを作成します

 ```python
 {  
    'instruction': 'Identify the verb in the following sentence',
    'input': 'The cat sleeps on the couch.',
    'output': 'The verb in the sentence is "sleeps."',
    'output_2': 'The sentence is "sleeps."'   #  <---- 新しく作成されたエントリー
 }  
 ```
