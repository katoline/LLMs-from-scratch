# 第7章: 指示に従うためのファインチューニング

このフォルダーには、モデルの評価に使えるユーティリティコードが含まれています。



&nbsp;
## OpenAI API を使った指示への応答の評価


- [llm-instruction-eval-openai.ipynb](llm-instruction-eval-openai.ipynb) ノートブックは、OpenAI の GPT-4 を使って、指示ファインチューニング済みモデルが生成した応答を評価します。次の形式の JSON ファイルに対応しています:

```python
{
    "instruction": "What is the atomic number of helium?",
    "input": "",
    "output": "The atomic number of helium is 2.",               # <-- テストセットに含まれる正解
    "model 1 response": "\nThe atomic number of helium is 2.0.", # <-- LLM による応答
    "model 2 response": "\nThe atomic number of helium is 3."    # <-- 2 つ目の LLM による応答
},
```

&nbsp;
## Ollama を使ってローカルで指示への応答を評価する

- [llm-instruction-eval-ollama.ipynb](llm-instruction-eval-ollama.ipynb) ノートブックは、上のノートブックの代替として、Ollama を介してローカルにダウンロードした Llama 3 モデルを利用します。