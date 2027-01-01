# LLM 学習を高速化する PyTorch パフォーマンスのヒント



本書は教育目的で書かれているため、元のコードは意図的にシンプルに保たれています。これは読みやすさを高め、CPU や GPU など異なるハードウェアでの互換性を確保するためです。ただし、LLM の学習をより高速化するための、もう少し高度な PyTorch や GPU の機能に興味があるかもしれません。

このフォルダーには、第5章で紹介した LLM と学習関数の性能を最適化する方法を示す 3 つのコードファイルが含まれています:

1. [`00_orig.py`](00_orig.py): 第5章の元のコードで、CPU および単一 GPU での学習に対応しています。  
   ➤ 実行方法: `python 00_orig.py`

2. [`01_opt_single_gpu.py`](01_opt_single_gpu.py): 単一 GPU 学習向けに最適化したバージョンです。  
   ➤ 実行方法: `python 01_opt_single_gpu.py`

3. [`02_opt_multi_gpu_ddp.py`](02_opt_multi_gpu_ddp.py): 分散データ並列（Distributed Data Parallel、DDP）を使ってマルチ GPU 学習向けに最適化したバージョンです。  
   ➤ 実行方法: `torchrun --nproc_per_node=4 02_opt_multi_gpu_ddp.py`  
   (**注:** `01_opt_single_gpu.py` との差分を最小限に抑えるため、このスクリプトのマルチプロセス実行は上記のように `torchrun` 経由でのみサポートしています。つまり、`python 02_opt_multi_gpu_ddp.py` によるマルチ GPU 学習は **サポートしていません**)

**これらの変更により、学習速度は 12,525 トークン/秒（A100 1 基）から、142,156 トークン/秒（A100 1 基）、419,259 トークン/秒（A100 4 基）へと向上します。**

将来的には、これらの違いについてより詳細な解説を書きたいと考えています。現時点では、コードにどのような改善が加えられたかを最も手軽に確認する方法は、Visual Studio Code でファイルを開き、「Compare Selected」機能で差分を見ることです。

![VS compare](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/llm-training-speed/vs-code-compare.png)

![PyTorch Tips](https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/pytorch-tips/pytorch-tips.webp?1)


&nbsp;
## 単一 GPU での速度比較

前述のように、将来的には変更点についてさらに詳しく説明する予定です。ひとまず、このセクションでは各変更ごとの性能をトークン/秒で簡単に比較します。すべての実験は A100 GPU で実行しました。

&nbsp;
### ベースライン

`00_orig.py` はベースラインとして機能し、大きな変更は加えられていません。次の点を除けば、第5章のコードをそのまま使っています:

- コンテキスト長（context length）を 4 倍に拡大（これが、第5章と比べて `00_orig.py` のメモリ使用量が比較的大きい理由です）
- バッチサイズ（batch size）を 4 倍に変更（これも `00_orig.py` のメモリ使用量が比較的大きくなる要因です）
- 学習データのサイズを増やすために、より大きなパブリックドメインの書籍を使用

ハイパーパラメーター（hyperparameter）は損失を最小化して過学習を抑えるために十分に最適化されているわけではなく、学習の最終段階で LLM が生成するテキストもそれほど洗練されていないかもしれません。ただし、ここでの主なポイントは速度の指標としての `tok/sec`（高いほどよい）なので、気にする必要はありません。

```bash
ubuntu@159-13-52-60:~$ python 00_orig.py
PyTorch version: 2.6.0+cu124
Using cuda
CUDA version: 12.4

Ep 1, Step 000000, Train: 9.535, Val: 9.609, Step tok/sec: 7238, Avg tok/sec: 0
Ep 1, Step 000015, Train: 6.201, Val: 6.152, Step tok/sec: 12545, Avg tok/sec: 12545
Ep 1, Step 000030, Train: 5.663, Val: 5.688, Step tok/sec: 12490, Avg tok/sec: 12517
Ep 1, Step 000045, Train: 5.316, Val: 5.362, Step tok/sec: 12541, Avg tok/sec: 12525
Every effort moves you, and's, and I am not be a

...

Ep 15, Step 000735, Train: 0.227, Val: 6.818, Step tok/sec: 11599, Avg tok/sec: 12248
Ep 15, Step 000750, Train: 0.300, Val: 6.895, Step tok/sec: 12530, Avg tok/sec: 12253
Ep 15, Step 000765, Train: 0.150, Val: 6.914, Step tok/sec: 12532, Avg tok/sec: 12259
Every effort moves you like best to think which he held in the room in him, the interest was the night, the realities of the affairs Bulstrode's duty, now!' the fact is another man, conquests

Allocated memory: 2.5069 GB
Reserved memory: 26.2617 GB
```

`01_opt_single_gpu.py` には、以下に順番に挙げるすべての変更が含まれていることに注意してください。

比較は、常に前のセクションの結果である 1 エポック終了後の平均 tok/sec と割り当てメモリに基づいています。

&nbsp;
### 1. 因果マスクをオンデマンドで生成する

- 因果マスク（causal mask）を保存する代わりに、使用時にその場で生成することでメモリ使用量を削減します（ここでは効果はほとんどありませんが、131k トークンの入力に対応する Llama 3.2 のような長いコンテキストのモデルでは積み重なって効いてくる可能性があります）

変更前:
- `Avg tok/sec: 12525`
- `Reserved memory: 26.2617 GB`

変更後:
- `Avg tok/sec: 12526`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 2. TF32 テンソルコアを使用する

- A100 などの Ampere 世代以降の GPU で、float32 の行列乗算に TF32 を有効にします。この設定は、手順 5 で導入する bfloat16 の行列乗算には影響しません。

変更前:
- `Avg tok/sec: 12526`
- `Reserved memory: 26.2422 GB`

変更後:
- `Avg tok/sec: 27648`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 3. フューズド AdamW オプティマイザー

- `fused=True` を設定して、`AdamW` にフューズドカーネル（fused kernel）を使用します

変更前:
- `Avg tok/sec: 27648`
- `Reserved memory: 26.2422 GB`

変更後:
- `Avg tok/sec: 28399`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 4. データローダーでのピン留めメモリ

- データローダー（data loader）で `pin_memory=True` を使い、GPU メモリを事前に割り当てて再利用します

変更前:
- `Avg tok/sec: 28399`
- `Reserved memory: 26.2422 GB`

変更後:
- `Avg tok/sec: 28402`
- `Reserved memory: 26.2422 GB`

&nbsp;
### 5. bfloat16 精度の使用

- 32 ビットの浮動小数点数から 16 ビットの brain float（bfloat16）精度に切り替えます（この話題の詳細は私の[こちらの記事](https://magazine.sebastianraschka.com/p/the-missing-bits-llama-2-weights)を参照してください）
- PyTorch は通常、TF32 を有効にしなくても、bfloat16 の行列乗算には（GPU が対応していれば）テンソルコアを自動的に使用することに注意してください

変更前:
- `Avg tok/sec: 28402`
- `Reserved memory: 26.2422 GB`

変更後:
- `Avg tok/sec: 45486`
- `Reserved memory: 13.7871 GB`

&nbsp;
### 6. ゼロから実装したコードを PyTorch のクラスに置き換える

- ゼロから実装した LayerNorm と GeLU を、PyTorch のネイティブ実装に置き換えます

変更前:
- `Avg tok/sec: 45486`
- `Reserved memory: 13.7871 GB`

変更後:
- `Avg tok/sec: 55256`
- `Reserved memory: 11.5645 GB`

&nbsp;
### 7. FlashAttention を使用する

- ゼロから実装したマルチヘッドアテンション（multi-head attention）の代わりに、FlashAttention を使った PyTorch の自己アテンション（self-attention）関数を使用します。


変更前:
- `Avg tok/sec: 55256`
- `Reserved memory: 11.5645 GB`

変更後:
- `Avg tok/sec: 91901`
- `Reserved memory: 5.9004 GB`

&nbsp;
### 8. `pytorch.compile` を使用する

- `torch.compile(model)` を使用します。最初のいくつかのイテレーションは速度が上がるまで必ず遅いことに注意してください。`Avg tok/sec` の測定値は平均計算のうち最初の行しか含まないため、ここではエポック 1 の終了時点の `Step tok/sec` を使用します。


変更前:
- `Avg tok/sec: 91901`
- `Reserved memory: 5.9004 GB`

変更後:
- `Step tok/sec: 112046`
- `Reserved memory: 6.1875 GB`

<br>

---

**Windows での注意点**

- Windows ではコンパイルがうまくいかないことがあります
- `torch.compile()` は Inductor を使用しており、これはカーネルを JIT コンパイルするため、動作する C/C++ ツールチェーンが必要です
- CUDA の場合、Inductor は Triton にも依存しており、コミュニティパッケージの `triton-windows` から利用できます
  - `cl not found` と表示される場合は、[「C++ ワークロード」を含む Visual Studio Build Tools をインストール](https://learn.microsoft.com/en-us/cpp/build/vscpp-step-0-installation?view=msvc-170)し、「x64 Native Tools」プロンプトから Python を実行してください
  - CUDA を使っていて `triton not found` と表示される場合は、`triton-windows` をインストールしてください（例: `uv pip install "triton-windows<3.4"`）。
- CPU の場合は、読者からさらに、こちらの [Windows 向け PyTorch Inductor ガイド](https://docs.pytorch.org/tutorials/unstable/inductor_windows.html)に従うことをおすすめする声もありました
  - この場合、UTF-8 エラーを避けるために、Visual Studio 2022 のインストール時には英語の言語パッケージをインストールすることが重要です
  - また、コードはノートブックではなく「Visual Studio 2022 Developer Command Prompt」から実行する必要がある点に注意してください
- このセットアップが難しい場合は、コンパイルをスキップしてもかまいません。**コンパイルは任意であり、すべてのコード例はコンパイルなしでも問題なく動作します**

---

&nbsp;
### 9. 語彙サイズのパディング

- ここでは、語彙サイズ（vocabulary size）を 50,257 から 50,304 へわずかに増やします。50,304 は 64 の倍数で最も近い値です。このヒントは元同僚の Carlos Mocholi 氏から教えてもらったもので、同氏によるともともとは Andrej Karpathy による提案だそうです（[この投稿](https://x.com/karpathy/status/1621578354024677377)からだと思われます）。Karpathy 氏の推奨は PyTorch チームとのやり取りに基づいており、[Bertrand Maher](https://www.linkedin.com/feed/update/urn:li:activity:7309569006057795584?commentUrn=urn%3Ali%3Acomment%3A%28activity%3A7309569006057795584%2C7309754284185669632%29&dashCommentUrn=urn%3Ali%3Afsd_comment%3A%287309754284185669632%2Curn%3Ali%3Aactivity%3A7309569006057795584%29) 氏が言及しているように、PyTorch チームが `torch.compile` について助言を行ったものです。良い参考資料としては [NVIDIA のテンソル形状に関するガイドライン](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html#tensor-core-shape)があり、バッチサイズや線形層の次元は特定の値の倍数として選ばれることがよくあります。さらに、語彙のパディングの技法は、はるか以前に NVIDIA の Megatron チームによっても説明されています（2019 年の [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) の論文を参照）。

変更前:
- `Step tok/sec: 112046`
- `Reserved memory: 6.1875 GB`

変更後:
- `Step tok/sec: 127345`
- `Reserved memory: 5.8906 GB`

&nbsp;
### 10. バッチサイズを大きくする

- 最後に、バッチサイズを GPU がサポートする最大の 2 のべき乗まで増やします

変更前:
- `Step tok/sec: 127345`
- `Reserved memory: 5.8906 GB`

変更後:
- `Step tok/sec: 142156`
- `Reserved memory: 22.5078 GB`


&nbsp;
## マルチ GPU での速度比較

この比較は、1 基ではなく 4 基の GPU を使っているため、完全に公平とは言えないかもしれません。しかし、分散データ並列（distributed data parallelism）は、学習が GPU メモリの不足によってボトルネックになっていない場合に使える最も高速なマルチ GPU 手法であり、当然、目に見えるほどの高速化が得られます:

変更前（単一 GPU）:
- `Step tok/sec: 142156`
- `Reserved memory: 22.5078 GB`

変更後（4 GPU）:
- `Step tok/sec: 419259`
- `Reserved memory: 22.7969 GB`
