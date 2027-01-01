# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch


import os
import time

import matplotlib.pyplot as plt
import requests
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tiktoken

# 新たなインポート（付録 A を参照）:
import platform
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group


# 新規: 分散プロセスグループを初期化する関数（1 プロセス / GPU）
# これによりプロセス間の通信が可能になる
# （付録 A を参照）:
def ddp_setup(rank, world_size):
    """
    引数:
        rank: 各プロセスに固有の ID
        world_size: グループ内のプロセスの総数
    """
    # MASTER_ADDR と MASTER_PORT は torchrun で未定義の場合のみ設定する
    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = "localhost"
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = "12345"

    # プロセスグループを初期化する
    if platform.system() == "Windows":
        # Windows 版 PyTorch は libuv 対応でビルドされていないため無効化する
        os.environ["USE_LIBUV"] = "0"
        # Windows ユーザーはバックエンドに "nccl" ではなく "gloo" を使う必要がある場合がある
        # gloo: Facebook の集合通信ライブラリ（Facebook Collective Communication Library）
        init_process_group(backend="gloo", rank=rank, world_size=world_size)
    else:
        # nccl: NVIDIA の集合通信ライブラリ（NVIDIA Collective Communication Library）
        init_process_group(backend="nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)


#####################################
# 第 2 章
#####################################


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # テキスト全体をトークン化する
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        # スライディングウィンドウを使い、テキストを長さ max_length の重複するシーケンスに分割する
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


# 新規: shuffle=False にしてサンプラーを使うように変更する
# （付録 A を参照）:
def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, drop_last=True, num_workers=0):
    # トークナイザーを初期化する
    tokenizer = tiktoken.get_encoding("gpt2")

    # データセットを作成する
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # データローダーを作成する
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,  # 新規: 下の DistributedSampler を使うため False にする
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
        # 新規: サンプルが重複しないようにバッチを GPU 間で分割する:
        sampler=DistributedSampler(dataset)  # 新規
    )
    return dataloader


#####################################
# 第 3 章
#####################################
class PyTorchMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()

        assert d_out % num_heads == 0, "d_out is indivisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out

        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.proj = nn.Linear(d_out, d_out)
        self.dropout = dropout

    def forward(self, x):
        batch_size, num_tokens, embed_dim = x.shape

        # (b, num_tokens, embed_dim) --> (b, num_tokens, 3 * embed_dim)
        qkv = self.qkv(x)

        # (b, num_tokens, 3 * embed_dim) --> (b, num_tokens, 3, num_heads, head_dim)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)

        # (b, num_tokens, 3, num_heads, head_dim) --> (3, b, num_heads, num_tokens, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        # (3, b, num_heads, num_tokens, head_dim) -> (b, num_heads, num_tokens, head_dim) が 3 つ
        queries, keys, values = qkv

        use_dropout = 0. if not self.training else self.dropout

        context_vec = nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=None, dropout_p=use_dropout, is_causal=True)

        # ヘッドを統合する（self.d_out = self.num_heads * self.head_dim）
        context_vec = context_vec.transpose(1, 2).contiguous().view(batch_size, num_tokens, self.d_out)

        context_vec = self.proj(context_vec)

        return context_vec


#####################################
# 第 4 章
#####################################


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = PyTorchMultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = nn.LayerNorm(cfg["emb_dim"])
        self.norm2 = nn.LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # アテンションブロックのショートカット接続
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # 形状 [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # 元の入力を加算して戻す

        # フィードフォワードブロックのショートカット接続
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # 元の入力を加算して戻す

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = nn.LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # 形状 [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx は現在のコンテキストの (B, T) 形状のインデックス配列
    for _ in range(max_new_tokens):

        # 現在のコンテキストがサポートされているコンテキストサイズを超える場合は切り詰める
        # 例: LLM が 5 トークンしかサポートせず、コンテキストサイズが 10 の場合
        # 最後の 5 トークンのみがコンテキストとして使われる
        idx_cond = idx[:, -context_size:]

        # 予測を取得する
        with torch.no_grad():
            logits = model(idx_cond)

        # 最後のタイムステップのみに注目する
        # (batch, n_token, vocab_size) が (batch, vocab_size) になる
        logits = logits[:, -1, :]

        # 最もロジット値が高い語彙エントリーのインデックスを取得する
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # サンプリングしたインデックスを進行中のシーケンスに追加する
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx

#####################################
# 第 5 章
#####################################


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # バッチ次元を追加する
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)  # バッチ次元を削除する
    return tokenizer.decode(flat.tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, device, start_context):
    model.eval()

    # 新規: DDP 向けに変更する
    context_size = model.module.pos_emb.weight.shape[0] if isinstance(model, DDP) else model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tiktoken.get_encoding("gpt2")).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tiktoken.get_encoding("gpt2"))
        print(decoded_text.replace("\n", " "))  # 印刷結果を 1 行にまとめる
    model.train()


def train_model_simple_with_timing(model, train_loader, val_loader, optimizer, device,
                                   num_epochs, eval_freq, eval_iter, start_context):
    train_losses, val_losses, track_tokens = [], [], []
    total_tokens, global_step, last_tokens = 0, -1, 0

    # 新規: 現在のランクを取得する（分散環境でなければ 0）
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    # world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    # 累積平均トークン/秒を計算するための変数
    cumulative_tokens, cumulative_time = 0.0, 0.0

    # CUDA 向けの計測セットアップ
    use_cuda = device.type == "cuda"
    if use_cuda:
        t_start = torch.cuda.Event(enable_timing=True)
        t_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()  # 事前の CUDA 操作がすべて完了するのを待つ
        t_start.record()          # 最初の区間のタイマーを開始する
    else:
        t0 = time.time()          # 最初の区間のタイマーを開始する

    # メインの学習ループ
    for epoch in range(num_epochs):
        # 新規: 各プロセスが固有のシャッフル順序を得られるよう DistributedSampler にエポックを設定する
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        model.train()
        for inp_batch, tgt_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1

            # 順伝播と逆伝播
            loss = calc_loss_batch(inp_batch, tgt_batch, model, device)
            loss.backward()
            optimizer.step()

            total_tokens += inp_batch.numel()

            # 評価のタイミングで経過時間と 1 秒あたりのトークン数を計測する
            if global_step % eval_freq == 0:
                # 現在の区間の計測を終了する
                if use_cuda:
                    t_end.record()
                    torch.cuda.synchronize()  # すべての CUDA 操作の完了を待つ
                    elapsed = t_start.elapsed_time(t_end) / 1000  # ミリ秒を秒に変換する
                    t_start.record()  # 次の区間に向けてタイマーをリセットする
                else:
                    elapsed = time.time() - t0
                    t0 = time.time()  # 次の区間に向けてタイマーをリセットする

                # この区間で処理した自身のトークン数を計算する
                local_interval = total_tokens - last_tokens
                last_tokens = total_tokens

                # すべてのデバイスで処理したトークン数を集約する
                local_tensor = torch.tensor([local_interval], device=device, dtype=torch.float)
                global_tensor = local_tensor.clone()
                torch.distributed.all_reduce(global_tensor, op=torch.distributed.ReduceOp.SUM)
                global_interval = global_tensor.item()

                # この区間の全体トークン/秒
                global_tps = global_interval / elapsed if elapsed > 0 else 0

                # 累積トークン数（自身の分）を更新し、全体で集約する
                cumulative_tokens += local_interval
                local_cum_tensor = torch.tensor([cumulative_tokens], device=device, dtype=torch.float)
                global_cum_tensor = local_cum_tensor.clone()
                torch.distributed.all_reduce(global_cum_tensor, op=torch.distributed.ReduceOp.SUM)
                global_cumulative_tokens = global_cum_tensor.item()
                cumulative_time += elapsed
                global_avg_tps = global_cumulative_tokens / cumulative_time if cumulative_time > 0 else 0

                # モデルの性能を評価する（オーバーヘッドが増える場合がある）
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens.append(total_tokens)

                # 新規: ログは GPU ごとに 1 回だけ出力する（ランク 0 の GPU を選ぶ）
                if rank == 0:
                    print(f"Ep {epoch+1}, Step {global_step:06d}, "
                          f"Train: {train_loss:.3f}, Val: {val_loss:.3f}, "
                          f"Step tok/sec: {round(global_tps)}, Global avg tok/sec: {round(global_avg_tps)}")

        # 新規: 生成サンプルとメモリ使用量の統計はランク 0 のみが出力する
        if rank == 0 and epoch % 5 == 0:
            generate_and_print_sample(model, device, start_context)

            # メモリの統計
            if torch.cuda.is_available():
                current_device = torch.cuda.current_device()
                allocated = torch.cuda.memory_allocated(current_device) / 1024**3  # GB に変換する
                reserved = torch.cuda.memory_reserved(current_device) / 1024**3    # GB に変換する

                print(f"\nAllocated memory: {allocated:.4f} GB")
                print(f"Reserved memory: {reserved:.4f} GB\n")

    return train_losses, val_losses, track_tokens


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots()

    # エポックに対する学習損失と検証損失をプロットする
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    # 処理済みトークン数用の第 2 の x 軸を作成する
    ax2 = ax1.twiny()  # 同じ y 軸を共有する第 2 の x 軸を作成する
    ax2.plot(tokens_seen, train_losses, alpha=0)  # 目盛りを揃えるための不可視のプロット
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()  # レイアウトを調整して余白を確保する
    # plt.show()


#####################################
# メイン関数の呼び出し
#####################################

# 新規: rank と world_size を引数に追加する
def main(gpt_config, settings, rank, world_size):

    ddp_setup(rank, world_size)  # 新規: プロセスグループを初期化する
    device = torch.device("cuda", rank)

    torch.manual_seed(123)

    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability[0] >= 8:  # Ampere（8.0 以降）およびそれ以降
            # float32 の実験用に残している設定。この設定は bfloat16 の行列積には影響しない。
            torch.set_float32_matmul_precision("high")

    # 新規: 情報の出力は 1 基の GPU のみで行う
    if rank == 0:
        print(f"PyTorch version: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")

            if capability[0] >= 8:
                print("TF32 enabled for float32 matmuls")
            else:
                print("TF32 is not supported on this GPU.")
        print()

    ##############################
    # 必要に応じてデータをダウンロードする
    ##############################

    file_path = "middlemarch.txt"
    url = "https://www.gutenberg.org/cache/epub/145/pg145.txt"

    # 新規: ダウンロードは 1 回だけ行う
    if rank == 0:
        if not os.path.exists(file_path):
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            text_data = response.text
            with open(file_path, "w", encoding="utf-8") as file:
                file.write(text_data)
    # 新規: 全プロセスがランク 0 の完了を待つ（GPU インデックスを指定）。
    torch.distributed.barrier(device_ids=[device.index])

    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()

    ##############################
    # モデルを初期化する
    ##############################

    model = GPTModel(gpt_config)
    model = torch.compile(model)
    model = model.to(device)
    model = model.to(torch.bfloat16)
    # 新規: モデルを DDP でラップする
    model = DDP(model, device_ids=[rank])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
        fused=True
    )

    ##############################
    # データローダーをセットアップする
    ##############################

    # 学習データと検証データの比率
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=True,
        num_workers=4
    )

    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=False,
        num_workers=4
    )

    ##############################
    # モデルを学習する
    ##############################

    train_losses, val_losses, tokens_seen = train_model_simple_with_timing(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=settings["num_epochs"],
        eval_freq=5,
        eval_iter=1,
        start_context="Every effort moves you",
    )

    # 新規: 分散プロセスの後片付けを行う
    destroy_process_group()

    return train_losses, val_losses, tokens_seen, model


if __name__ == "__main__":

    # 新規: 環境変数から rank と world_size を取得する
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

    GPT_CONFIG_124M = {
        "vocab_size": 50304,     # 語彙サイズ
        "context_length": 1024,  # 学習サンプルあたりの入力トークン数
        "emb_dim": 768,          # 埋め込み次元
        "n_heads": 12,           # アテンションヘッドの数
        "n_layers": 12,          # 層の数
        "drop_rate": 0.1,        # ドロップアウト率
        "qkv_bias": False        # クエリ・キー・バリューのバイアス
    }

    OTHER_SETTINGS = {
        "learning_rate": 5e-4,  # * world_size,  # 新規: 複数 GPU を考慮して学習率を上げる
        "num_epochs": 50,
        "batch_size": 32,
        "weight_decay": 0.1
    }

    ###########################
    # 学習を開始する
    ###########################

    train_losses, val_losses, tokens_seen, model = main(
        GPT_CONFIG_124M, OTHER_SETTINGS,
        rank, world_size  # 新規
    )

    ###########################
    # 学習後
    ###########################

    # 新規: プロットは 1 回だけ作成する
    if rank == 0:
        # 結果をプロットする
        epochs_tensor = torch.linspace(0, OTHER_SETTINGS["num_epochs"], len(train_losses))
        plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
        plt.savefig("loss.pdf")

    # モデルの保存と読み込み
    #
    # compiled = hasattr(model, "_orig_mod")
    # if compiled:
    #     torch.save(model._orig_mod.state_dict(), "model.pth")
    # else:
    #     torch.save(model.state_dict(), "model.pth")
    #
    # model = GPTModel(GPT_CONFIG_124M)
    # model.load_state_dict(torch.load("model.pth", weights_only=True))
