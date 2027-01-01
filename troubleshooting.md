# トラブルシューティングガイド

このページには、本書を進める中でよく直面する問題とセットアップのヒントをまとめています。

&nbsp;
## ノートブックで画像が読み込まれない問題

各章のノートブックは、`https://sebastianraschka.com/images/LLMs-from-scratch-images/...` でホストされている Markdown の画像リンクを使用しています。これによりリポジトリのダウンロードサイズを抑えられますが、画像は画像ホスティングサーバーとネットワーク接続に依存します。

`.ipynb` ノートブックの画像が表示されない場合は、次の点を確認してください:

- ブラウザーで画像 URL の 1 つを直接開いてみてください。例: [https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/02.webp](https://sebastianraschka.com/images/LLMs-from-scratch-images/ch02_compressed/02.webp)
- ブラウザーでも URL が読み込めない場合、ノートブックの問題ではなく、Web サイト、DNS、VPN、プロキシ、ファイアウォール、またはローカルネットワークの一時的な問題である可能性が高いです。
- 別のデバイスやネットワークで URL を確認することをおすすめします（例: スマートフォンで画像を開いてみる）。スマートフォンで問題なく読み込める場合は、パソコンの VPN やファイアウォールに原因がある可能性が高いです。
- スマートフォンでも画像が読み込めない場合は、[Issue](https://github.com/rasbt/LLMs-from-scratch/issues) を開いて報告していただければ、原因の調査に役立ちます。

&nbsp;
## リポジトリを更新しつつ個人のノートブック変更を保持する方法

ノートブックを変更しながらリポジトリの更新も受け取りたい場合は、まずリポジトリをフォークし、そのフォークをクローンしてください。本書のメインノートブックは印刷書籍と同期しており、重要な修正を除いて通常は変更されません。リポジトリの更新の多くは追加教材を加えるものです。

ノートブックファイルは JSON ファイルなので、Git の差分やマージ競合は読みにくいことがあります。不要な競合を避けるため、実験用のノートブックは追跡対象の書籍ノートブックと分けて管理することをおすすめします:

- 変更する前にノートブックをコピーしてください。例えば `ch02.ipynb` から `ch02_experiments.ipynb` にコピーします。
- 作業用ノートブックは別のフォルダーまたは自分専用のブランチに置いてください。
- `upstream` リモートから元のリポジトリの更新を取得し、必要なときだけマージまたはリベースしてください。

フォークを作成してクローンするには、次のようにします:

1. [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) を開きます。
2. GitHub の右上隅にある **Fork** ボタンをクリックします。
3. `YOUR-USERNAME` を自分の GitHub ユーザー名に置き換えて、フォークをクローンします:

```bash
git clone https://github.com/YOUR-USERNAME/LLMs-from-scratch.git
cd LLMs-from-scratch
```

次に、将来の更新を取得できるように、元のリポジトリを `upstream` として追加します:

```bash
git remote add upstream https://github.com/rasbt/LLMs-from-scratch.git
git fetch upstream
git merge upstream/main
```

編集したノートブックをマージする必要がある場合は、[`nbdime`](https://nbdime.readthedocs.io/) をインストールすると、ノートブック対応の差分表示とマージツールが使えるのでおすすめです:

```bash
pip install nbdime
nbdime config-git --enable
```

詳しい背景については、[#1015](https://github.com/rasbt/LLMs-from-scratch/issues/1015) を参照してください。

&nbsp;
## Apple Silicon と MPS のサポート

一部のノートブックとスクリプトは、利用可能な場合は `cuda` を使用し、そうでない場合は `cpu` にフォールバックしますが、Apple の `mps` バックエンド（backend）は選択しません。以前の PyTorch/MPS のバージョンでは、特に学習やファインチューニング（finetuning）中に、いくつかの例で不安定な結果や異なる結果が生じていたため、`mps` サポートをあえて含めていない箇所が多くあります。

Apple Silicon の Mac を使用していて、損失（loss）が乖離する、急激な損失のスパイクが発生する、生成テキストの品質が低い、または本書と結果が一致しない場合は、まず `cpu` で例を再実行してください。本書と一致する動作を保ちつつ学習を高速化するには、ローカルの NVIDIA GPU またはクラウド GPU で `cuda` を使用することをおすすめします。

新しい PyTorch のバージョンでは MPS の動作が改善している可能性があり、結果を慎重に検証すればローカルで `mps` を試すこともできます。ただし、スクリプトに `mps` サポートを自分で追加する場合は、`pin_memory=True`、`torch.compile`、DDP／マルチ GPU コードなど CUDA 固有のオプションに個別のガードが必要になる可能性があることに注意してください。

詳しい背景については、[#977](https://github.com/rasbt/LLMs-from-scratch/issues/977)、[#625](https://github.com/rasbt/LLMs-from-scratch/discussions/625)、[#644](https://github.com/rasbt/LLMs-from-scratch/discussions/644)、[#442](https://github.com/rasbt/LLMs-from-scratch/discussions/442)、[#846](https://github.com/rasbt/LLMs-from-scratch/issues/846) を参照してください。

&nbsp;
## その他の問題

その他の問題については、GitHub で新しい [Issue](https://github.com/rasbt/LLMs-from-scratch/issues) を開いてください。
