# 5万件の IMDb 映画レビューの感情を分類する追加実験

## 概要

このフォルダーには、第6章の（デコーダー型の）GPT-2（2018）モデルを、[BERT（2018）](https://arxiv.org/abs/1810.04805)、[RoBERTa（2019）](https://arxiv.org/abs/1907.11692)、[ModernBERT（2024）](https://arxiv.org/abs/2412.13663) のようなエンコーダー型の LLM と比較するための追加実験が含まれています。第6章の小さな SPAM データセットの代わりに、IMDb の5万件の映画レビューデータセット（[データセットの配布元](https://ai.stanford.edu/~amaas/data/sentiment/)）を使用し、レビュー投稿者が映画を気に入ったかどうかを予測する二値分類（binary classification）を目的としています。このデータセットはクラスの偏りがないため、ランダムに予測すると正解率は 50% になります。





|         | モデル                           | テスト精度 |
| ------- | ------------------------------- | ------------- |
| **1.1** | 124M GPT-2 ベースライン             | 91.88%        |
| **1.2** | 124M GPT-2 ベースライン（Muon 使用） | 92.40%        |
| **2**   | 340M BERT                       | 90.89%        |
| **3**   | 66M DistilBERT                  | 91.40%        |
| **4**   | 355M RoBERTa                    | 92.95%        |
| **5**   | 304M DeBERTa-v3                 | 94.69%        |
| **6**   | 149M ModernBERT Base            | 93.79%        |
| **7**   | 395M ModernBERT Large           | 95.07%        |
| **8**   | ロジスティック回帰ベースライン    | 88.85%        |






&nbsp;
## ステップ 1: 依存関係をインストールする

追加の依存関係を次のコマンドでインストールします:

```bash
pip install -r requirements-extra.txt
```

&nbsp;
## ステップ 2: データセットをダウンロードする

このコードでは、IMDb の5万件の映画レビュー（[データセットの配布元](https://ai.stanford.edu/~amaas/data/sentiment/)）を使用して、映画レビューがポジティブかネガティブかを予測します。

次のコードを実行して、`train.csv`、`validation.csv`、`test.csv` データセットを作成します:

```bash
python download_prepare_dataset.py
```


&nbsp;
## ステップ 3: モデルを実行する

&nbsp;
### 1) 124M GPT-2 ベースライン

第6章で使用した 124M の GPT-2 モデルを、事前学習済みの重みから開始してすべての重みをファインチューニングします:

```bash
python train_gpt.py --trainable_layers "all" --num_epochs 1
```

```
Ep 1 (Step 000000): Train loss 3.706, Val loss 3.853
Ep 1 (Step 000050): Train loss 0.682, Val loss 0.706
...
Ep 1 (Step 004300): Train loss 0.199, Val loss 0.285
Ep 1 (Step 004350): Train loss 0.188, Val loss 0.208
Training accuracy: 95.62% | Validation accuracy: 95.00%
Training completed in 9.48 minutes.

Evaluating on the full datasets ...

Training accuracy: 95.64%
Validation accuracy: 92.32%
Test accuracy: 91.88%
```

<br>

代替スクリプト [train_gpt_muon.py](train_gpt_muon.py) は、同じコードを PyTorch の新しい Muon オプティマイザーで実行します（埋め込み層以外の層が対象です）。Muon の詳細については、元の[論文](https://arxiv.org/abs/2502.16982)と [../../ch05/18_muon](../../ch05/18_muon) を参照してください。


```bash
python train_gpt_muon.py --trainable_layers "all" --num_epochs 1
```

```
Ep 1 (Step 000000): Train loss 2.659, Val loss 3.237
Ep 1 (Step 000050): Train loss 0.919, Val loss 0.799
...
Training accuracy: 98.12% | Validation accuracy: 91.88%
Training completed in 23.01 minutes.

Evaluating on the full datasets ...

Training accuracy: 97.45%
Validation accuracy: 92.52%
Test accuracy: 92.40%
```


観察: Muon のほうがより良く／速く最適化できるように見えますが、ここではその分、学習セットに対する過学習が増えています。

補足: この学習時間は別の GPU で実行したものなので、直接比較できるものではありません。

<br>

---

<br>

&nbsp;
### 2) 340M BERT


340M パラメーターのエンコーダー型 [BERT](https://arxiv.org/abs/1810.04805) モデルです:

```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "bert"
```

```
Ep 1 (Step 000000): Train loss 0.848, Val loss 0.775
Ep 1 (Step 000050): Train loss 0.655, Val loss 0.682
...
Ep 1 (Step 004300): Train loss 0.146, Val loss 0.318
Ep 1 (Step 004350): Train loss 0.204, Val loss 0.217
Training accuracy: 92.50% | Validation accuracy: 88.75%
Training completed in 7.65 minutes.

Evaluating on the full datasets ...

Training accuracy: 94.35%
Validation accuracy: 90.74%
Test accuracy: 90.89%
```

<br>

---

<br>

&nbsp;
### 3) 66M DistilBERT

340M パラメーターの BERT モデルから蒸留（distillation）して小さくした、66M パラメーターのエンコーダー型 [DistilBERT](https://arxiv.org/abs/1910.01108) モデルです。事前学習済みの重みから開始し、最後のトランスフォーマーブロックと出力層だけを学習します:



```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "distilbert"
```

```
Ep 1 (Step 000000): Train loss 0.693, Val loss 0.688
Ep 1 (Step 000050): Train loss 0.452, Val loss 0.460
...
Ep 1 (Step 004300): Train loss 0.179, Val loss 0.272
Ep 1 (Step 004350): Train loss 0.199, Val loss 0.182
Training accuracy: 95.62% | Validation accuracy: 91.25%
Training completed in 4.26 minutes.

Evaluating on the full datasets ...

Training accuracy: 95.30%
Validation accuracy: 91.12%
Test accuracy: 91.40%
```
<br>

---

<br>

&nbsp;
### 4) 355M RoBERTa

355M パラメーターのエンコーダー型 [RoBERTa](https://arxiv.org/abs/1907.11692) モデルです。事前学習済みの重みから開始し、最後のトランスフォーマーブロックと出力層だけを学習します:


```bash
python train_bert_hf.py --trainable_layers "last_block" --num_epochs 1 --model "roberta"
```

```
Ep 1 (Step 000000): Train loss 0.695, Val loss 0.698
Ep 1 (Step 000050): Train loss 0.670, Val loss 0.690
...
Ep 1 (Step 004300): Train loss 0.083, Val loss 0.098
Ep 1 (Step 004350): Train loss 0.170, Val loss 0.086
Training accuracy: 98.12% | Validation accuracy: 96.88%
Training completed in 11.22 minutes.

Evaluating on the full datasets ...

Training accuracy: 96.23%
Validation accuracy: 94.52%
Test accuracy: 94.69%
```

<br>

---

<br>

&nbsp;
### 5) 304M DeBERTa-v3

304M パラメーターのエンコーダー型 [DeBERTa-v3](https://arxiv.org/abs/2111.09543) モデルです。DeBERTa-v3 は、分離アテンション（disentangled attention）と改良された位置エンコーディング（position encoding）によって、以前のバージョンから改善されています。


```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "deberta-v3-base"
```

```
Ep 1 (Step 000000): Train loss 0.689, Val loss 0.694
Ep 1 (Step 000050): Train loss 0.673, Val loss 0.683
...
Ep 1 (Step 004300): Train loss 0.126, Val loss 0.149
Ep 1 (Step 004350): Train loss 0.211, Val loss 0.138
Training accuracy: 92.50% | Validation accuracy: 94.38%
Training completed in 7.20 minutes.

Evaluating on the full datasets ...

Training accuracy: 93.44%
Validation accuracy: 93.02%
Test accuracy: 92.95%
```

<br>

---

<br>



&nbsp;
### 6) 149M ModernBERT Base

[ModernBERT（2024）](https://arxiv.org/abs/2412.13663) は、並列残差接続（parallel residual connection）やゲート付き線形ユニット（gated linear unit、GLU）などのアーキテクチャーの改善を取り入れ、効率と性能を高めた BERT の最適化された再実装です。BERT 本来の事前学習目的を維持しつつ、現代的なハードウェアでより高速な推論と優れたスケーラビリティ（scalability）を実現します。

```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "modernbert-base"
```



```
Ep 1 (Step 000000): Train loss 0.699, Val loss 0.698
Ep 1 (Step 000050): Train loss 0.564, Val loss 0.606
...
Ep 1 (Step 004300): Train loss 0.086, Val loss 0.168
Ep 1 (Step 004350): Train loss 0.160, Val loss 0.131
Training accuracy: 95.62% | Validation accuracy: 93.75%
Training completed in 10.27 minutes.

Evaluating on the full datasets ...

Training accuracy: 95.72%
Validation accuracy: 94.00%
Test accuracy: 93.79%
```

<br>

---

<br>


&nbsp;
### 7) 395M ModernBERT Large

上記と同じですが、より大きな ModernBERT のバリアントを使用します。

```bash
python train_bert_hf.py --trainable_layers "all" --num_epochs 1 --model "modernbert-large"
```



```
Ep 1 (Step 000000): Train loss 0.666, Val loss 0.662
Ep 1 (Step 000050): Train loss 0.548, Val loss 0.556
...
Ep 1 (Step 004300): Train loss 0.083, Val loss 0.115
Ep 1 (Step 004350): Train loss 0.154, Val loss 0.116
Training accuracy: 96.88% | Validation accuracy: 95.62%
Training completed in 27.69 minutes.

Evaluating on the full datasets ...

Training accuracy: 97.04%
Validation accuracy: 95.30%
Test accuracy: 95.07%
```





<br>

---

<br>

&nbsp;
### 8) ロジスティック回帰ベースライン

比較の基準として、scikit-learn の[ロジスティック回帰](https://sebastianraschka.com/blog/2022/losses-learned-part1.html)分類器を使用します:


```bash
python train_sklearn_logreg.py
```

```
Dummy classifier:
Training Accuracy: 50.01%
Validation Accuracy: 50.14%
Test Accuracy: 49.91%


Logistic regression classifier:
Training Accuracy: 99.80%
Validation Accuracy: 88.62%
Test Accuracy: 88.85%
```
