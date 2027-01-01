# 追加教材: `Tensor.unfold` を使ったスライディングウィンドウ型データローダー

第2章の `GPTDatasetV1` の実装は、効率性、一般的なデータセット構成、コードの読みやすさのバランスを取ることを目指しています。

ただし、上級ユーザー向けにはさらに最適化できます。Dmitry Labazkin（@labdmitriy）さんが [GitHub discussion #745](https://github.com/rasbt/LLMs-from-scratch/discussions/745) で `GPTDatasetStrided` の実装を共有してくれました。



たとえば、元の `GPTDatasetV1` は、入力用とターゲット用にそれぞれテンソルを生成するループを使っています:

```python
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # テキスト全体をトークン化する
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # スライディングウィンドウを使い、テキストを max_length の長さを持つ重複した系列に分割する
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

```

提案された `GPTDatasetStrided` は、トークン ID を一度だけ保存し、`Tensor.unfold` でストレージを共有するウィンドウを作成します:

```python
class GPTDatasetStrided(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        token_ids = torch.tensor(
            tokenizer.encode(txt, allowed_special={"<|endoftext|>"}),
            dtype=torch.long,
        )
        assert len(token_ids) > max_length, "Number of tokenized inputs must at least be equal to max_length+1"

        windows = token_ids.unfold(0, max_length + 1, stride)
        self.input_view = windows[..., :-1]
        self.target_view = windows[..., 1:]

    def __len__(self):
        return self.input_view.size(0)

    def __getitem__(self, idx):
        return self.input_view[idx], self.target_view[idx]
```



下の比較を再現するには、[efficient-dataloader.ipynb](efficient-dataloader.ipynb) ノートブックのコードを実行してください。



下のベンチマークは、章で使用したサンプルテキスト（*The Verdict*、GPT-2 トークン 5,145 個）を対象に、ウィンドウ長 256、ストライド 128 で 39 個の例を生成したものです。値は Apple M4 Pro 上の PyTorch 2.10.0 で 30 回実行した中央値の CPU 時間です。ベンチマークにはトークン化の手順も含まれています。各パスではバッチサイズ 4 で全 10 バッチを読み込みます。

| データセット | データセット構築（ms） | 1 パスの読み込み（ms） | トークン保存量（KiB） |
| --- | ---: | ---: | ---: |
| `GPTDatasetV1` (Chapter 2) | 1.92 | 0.15 | 156.0 |
| `GPTDatasetStrided` | 1.06 | 0.17 | 40.2 |

上記から分かるように、ストライド 128 では、`GPTDatasetStrided` の代替となる `unfold` 方式により、セットアップ時間は 1 ミリ秒未満の短縮にとどまりますが、トークンの保存量は約 116 KiB（74%）削減されます。バッチの読み込み時間はほぼ同じです。ただし、データセットの読み込みと前処理はもともと非常に軽量であり、データセットローダーはモデルの学習中にバックグラウンドで動作するため、通常はボトルネックにはなりません。そのため、メイン章では、2 つのスライスによって 1 トークンのずれが分かりやすく、実験しやすいループを採用しています。

また、上記のとおり、ウィンドウの重なりが大きいほどメモリの節約量は大きくなります。ストライド 1 の場合、章のデータセットは 4,889 組の入力/ターゲットペアを保存し、19.1 MiB を使用します。ただし、実際にはストライド 1 は使用せず、`stride=max_length` と設定します。ビューは同じ 5,145 個のトークン ID に対して 40.2 KiB を使用します。これらの数値は、基盤となるテンソルの割り当てをそれぞれ 1 回だけ数えたものです。Python オブジェクト、トークナイザー、バッチも RAM を使用します。

総じて、これは興味深い追加実験ですが、実際に使うとやり過ぎであり、学習の高速化にはつながりません。学習速度のボトルネックは GPU 上の学習であり、CPU 上でのバックグラウンドのデータ読み込みと処理ではないからです。
