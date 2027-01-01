# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# 付録 A: PyTorch 入門（パート 3）

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 追加のインポート:
import os
import platform
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group


# 追加: 分散プロセスグループを初期化する関数（1 プロセス / 1 GPU）
# これによりプロセス間で通信できるようになる
def ddp_setup(rank, world_size):
    """
    引数:
        rank: プロセスごとに一意な ID
        world_size: グループ内のプロセス総数
    """
    # torchrun でまだ定義されていない場合のみ MASTER_ADDR と MASTER_PORT を設定する
    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = "localhost"
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = "12345"

    # プロセスグループを初期化する
    if platform.system() == "Windows":
        # Windows 版 PyTorch は libuv に対応してビルドされていないため無効にする
        os.environ["USE_LIBUV"] = "0"
        # Windows ユーザーはバックエンドとして "nccl" ではなく "gloo" を使う必要がある場合がある
        # gloo: Facebook の集合通信ライブラリ（Collective Communication Library）
        init_process_group(backend="gloo", rank=rank, world_size=world_size)
    else:
        # nccl: NVIDIA の集合通信ライブラリ（Collective Communication Library）
        init_process_group(backend="nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)


class ToyDataset(Dataset):
    def __init__(self, X, y):
        self.features = X
        self.labels = y

    def __getitem__(self, index):
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x, one_y

    def __len__(self):
        return self.labels.shape[0]


class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()

        self.layers = torch.nn.Sequential(
            # 第 1 隠れ層
            torch.nn.Linear(num_inputs, 30),
            torch.nn.ReLU(),

            # 第 2 隠れ層
            torch.nn.Linear(30, 20),
            torch.nn.ReLU(),

            # 出力層
            torch.nn.Linear(20, num_outputs),
        )

    def forward(self, x):
        logits = self.layers(x)
        return logits


def prepare_dataset():
    X_train = torch.tensor([
        [-1.2, 3.1],
        [-0.9, 2.9],
        [-0.5, 2.6],
        [2.3, -1.1],
        [2.7, -1.5]
    ])
    y_train = torch.tensor([0, 0, 0, 1, 1])

    X_test = torch.tensor([
        [-0.8, 2.8],
        [2.6, -1.6],
    ])
    y_test = torch.tensor([0, 1])

    # 最大 8 台の GPU でこのスクリプトを実行できるようにデータセットを増やすには、以下の行のコメントを外す:
    # factor = 4
    # X_train = torch.cat([X_train + torch.randn_like(X_train) * 0.1 for _ in range(factor)])
    # y_train = y_train.repeat(factor)
    # X_test = torch.cat([X_test + torch.randn_like(X_test) * 0.1 for _ in range(factor)])
    # y_test = y_test.repeat(factor)

    train_ds = ToyDataset(X_train, y_train)
    test_ds = ToyDataset(X_test, y_test)

    train_loader = DataLoader(
        dataset=train_ds,
        batch_size=2,
        shuffle=False,  # 追加: 後述の DistributedSampler を使うため False にする
        pin_memory=True,
        drop_last=True,
        # 追加: サンプルが重複しないようにバッチを GPU 間で分割する:
        sampler=DistributedSampler(train_ds)  # 追加
    )
    test_loader = DataLoader(
        dataset=test_ds,
        batch_size=2,
        shuffle=False,
    )
    return train_loader, test_loader


# 追加: ラッパー
def main(rank, world_size, num_epochs):

    ddp_setup(rank, world_size)  # 追加: プロセスグループを初期化する

    train_loader, test_loader = prepare_dataset()
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    model.to(rank)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    model = DDP(model, device_ids=[rank])  # 追加: モデルを DDP でラップする
    # 元のモデルは model.module としてアクセスできるようになる

    for epoch in range(num_epochs):
        # 追加: エポックごとに異なるシャッフル順になるようにサンプラーを設定する
        train_loader.sampler.set_epoch(epoch)

        model.train()
        for features, labels in train_loader:

            features, labels = features.to(rank), labels.to(rank)  # 追加: rank を使う
            logits = model(features)
            loss = F.cross_entropy(logits, labels)  # 損失関数

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # ログ出力
            print(f"[GPU{rank}] Epoch: {epoch+1:03d}/{num_epochs:03d}"
                  f" | Batchsize {labels.shape[0]:03d}"
                  f" | Train/Val Loss: {loss:.2f}")

    model.eval()

    try:
        train_acc = compute_accuracy(model, train_loader, device=rank)
        print(f"[GPU{rank}] Training accuracy", train_acc)
        test_acc = compute_accuracy(model, test_loader, device=rank)
        print(f"[GPU{rank}] Test accuracy", test_acc)

    ####################################################
    # 追加（書籍には掲載されていない）:
    except ZeroDivisionError as e:
        raise ZeroDivisionError(
            f"{e}\n\nThis script is designed for 2 GPUs. You can run it as:\n"
            "torchrun --nproc_per_node=2 DDP-script-torchrun.py\n"
            f"Or, to run it on {torch.cuda.device_count()} GPUs, uncomment the code on lines 103 to 107."
        )
    ####################################################

    destroy_process_group()  # 追加: 分散モードを終了して後片付けする


def compute_accuracy(model, dataloader, device):
    model = model.eval()
    correct = 0.0
    total_examples = 0

    for idx, (features, labels) in enumerate(dataloader):
        features, labels = features.to(device), labels.to(device)

        with torch.no_grad():
            logits = model(features)
        predictions = torch.argmax(logits, dim=1)
        compare = labels == predictions
        correct += torch.sum(compare)
        total_examples += len(compare)
    return (correct / total_examples).item()


if __name__ == "__main__":
    # 追加: torchrun が設定する環境変数があればそれを使い、なければ単一プロセスを既定とする。
    if "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        world_size = 1

    if "LOCAL_RANK" in os.environ:
        rank = int(os.environ["LOCAL_RANK"])
    elif "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    else:
        rank = 0

    # 各 GPU プロセスからの重複出力を避けるため、rank 0 でのみ表示する
    if rank == 0:
        print("PyTorch version:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        print("Number of GPUs available:", torch.cuda.device_count())

    torch.manual_seed(123)
    num_epochs = 3
    main(rank, world_size, num_epochs)
