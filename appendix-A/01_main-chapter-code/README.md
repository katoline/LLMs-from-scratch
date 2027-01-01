# 付録 A: PyTorch 入門

### メイン章のコード

- [code-part1.ipynb](code-part1.ipynb) には、章に掲載されているセクション A.1 から A.8 までのすべてのコードが含まれています
- [code-part2.ipynb](code-part2.ipynb) には、章に掲載されているセクション A.9 の GPU コードがすべて含まれています
- [DDP-script.py](DDP-script.py) には、マルチ GPU の使用方法を示すスクリプトが含まれています（Jupyter Notebook は単一 GPU のみをサポートするため、ノートブックではなくスクリプトになっています）。`python DDP-script.py` で実行できます。マシンに 3 つ以上の GPU がある場合は、`CUDA_VISIBLE_DEVIVES=0,1 python DDP-script.py` として実行してください。
- [exercise-solutions.ipynb](exercise-solutions.ipynb) にはこの章の演習問題の解答が含まれています

### 任意のコード

- [DDP-script-torchrun.py](DDP-script-torchrun.py) は `DDP-script.py` の任意版で、`multiprocessing.spawn` を使って複数プロセスを自分で起動・管理する代わりに、PyTorch の `torchrun` コマンドで実行します。`torchrun` コマンドは、マルチノードの調整を含む分散初期化を自動的に処理する利点があり、セットアップの手順が少し簡単になります。このスクリプトは `torchrun --nproc_per_node=2 DDP-script-torchrun.py` で使用できます
