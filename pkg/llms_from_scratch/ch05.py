# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from .ch04 import generate_text_simple

import json
import os
from tempfile import TemporaryDirectory

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import requests
import torch
from tqdm import tqdm


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):

    # for ループは以前と同じ: ロジットを取得し、最後のタイムステップだけに着目する
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # 追加: top_k サンプリングでロジットを絞り込む
        if top_k is not None:
            # 上位 top_k 個の値だけを残す
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # 追加: 温度スケーリングを適用する
        if temperature > 0.0:
            logits = logits / temperature

            # 追加（書籍にはない）: mps デバイスで同等の結果を得るための数値安定化のコツ
            # softmax の前に各行の最大値を引く
            logits = logits - logits.max(dim=-1, keepdim=True).values

            # softmax を適用して確率を求める
            probs = torch.softmax(logits, dim=-1)  # (batch_size, vocab_size)

            # 確率分布からサンプリングする
            idx_next = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)

        # それ以外は以前と同じ: 最も高いロジット値を持つ語彙エントリーのインデックスを取得する
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch_size, 1)

        if idx_next == eos_id:  # 系列終了トークンに達し、eos_id が指定されている場合は生成を早めに終了する
            break

        # 以前と同じ: サンプリングしたインデックスを進行中の系列に追加する
        idx = torch.cat((idx, idx_next), dim=1)  # (batch_size, num_tokens+1)

    return idx


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    # 損失と処理済みトークン数を記録するリストを初期化する
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    # メインの学習ループ
    for epoch in range(num_epochs):
        model.train()  # モデルを学習モードに設定する

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # 前のバッチの反復で求めた損失勾配をリセットする
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()  # 損失の勾配を計算する
            optimizer.step()  # 損失の勾配を使ってモデルの重みを更新する
            tokens_seen += input_batch.numel()
            global_step += 1

            # 任意の評価ステップ
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # 各エポックの後にサンプルテキストを表示する
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
        print(decoded_text.replace("\n", " "))  # コンパクトな表示形式
    model.train()


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])

    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale,
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift,
            params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale,
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift,
            params["blocks"][b]["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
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
        # num_batches がデータローダーのバッチ数を超える場合は、
        # データローダーのバッチ総数に合わせてバッチ数を減らす
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # エポックに対する学習損失と検証損失をプロットする
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # x 軸のラベルを整数のみ表示する

    # 処理済みトークン数用の第 2 の x 軸を作成する
    ax2 = ax1.twiny()  # 同じ y 軸を共有する第 2 の x 軸を作成する
    ax2.plot(tokens_seen, train_losses, alpha=0)  # 目盛りを揃えるための不可視のプロット
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()  # 余白を取るためにレイアウトを調整する
    plt.savefig("loss-plot.pdf")
    plt.show()


def download_and_load_gpt2(model_size, models_dir, source=None):
    """OpenAI、Hugging Face、Backblaze の順に試すか、source を渡してそのホストだけを使う。"""
    import tensorflow as tf

    # モデルサイズを検証する
    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    # パスを定義する
    model_dir = os.path.join(models_dir, model_size)
    sources = {
        "openai": "https://openaipublic.blob.core.windows.net/gpt-2/models",
        "hf": "https://huggingface.co/rasbt/gpt2-tensorflow/resolve/main",
        "backblaze": "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2",
    }
    if source is not None and source not in sources:
        raise ValueError(f"Unknown source {source!r}. Choose from {tuple(sources)}.")
    base_urls = sources.values() if source is None else [sources[source]]
    filenames = [
        "checkpoint", "encoder.json", "hparams.json",
        "model.ckpt.data-00000-of-00001", "model.ckpt.index",
        "model.ckpt.meta", "vocab.bpe"
    ]

    # ファイルをダウンロードする
    os.makedirs(model_dir, exist_ok=True)
    for filename in filenames:
        urls = [f"{base_url}/{model_size}/{filename}" for base_url in base_urls]
        file_path = os.path.join(model_dir, filename)
        download_file(urls[0], file_path, *urls[1:])

    # 設定とパラメーターを読み込む
    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    settings = json.load(open(os.path.join(model_dir, "hparams.json"), "r", encoding="utf-8"))
    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params


def download_file(url, destination, backup_url=None, second_backup_url=None):
    urls = [u for u in (url, backup_url, second_backup_url) if u is not None]
    file_size = None
    for i, download_url in enumerate(urls):
        try:
            with requests.get(download_url, stream=True, timeout=60, headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                file_size = int(response.headers.get("Content-Length", 0))
                if file_size and os.path.isfile(destination) and os.path.getsize(destination) == file_size:
                    print(f"File already exists and is up-to-date: {destination}")
                    return

                # ダウンロードが完了してからチェックポイントファイルを置き換える。
                with TemporaryDirectory(dir=os.path.dirname(os.path.abspath(destination))) as tmp_dir:
                    tmp_path = os.path.join(tmp_dir, "download")
                    desc = os.path.basename(destination)
                    with open(tmp_path, "wb") as file, tqdm(total=file_size, unit="iB", unit_scale=True, desc=desc) as bar:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            file.write(chunk)
                            bar.update(len(chunk))
                        if file_size and file.tell() != file_size:
                            raise requests.exceptions.ChunkedEncodingError(f"Incomplete download from {download_url}")
                    os.replace(tmp_path, destination)
                return
        except requests.exceptions.RequestException:
            if i + 1 == len(urls):
                if file_size is None and os.path.isfile(destination):
                    print(f"Could not verify the download online. Using local file: {destination}")
                    return
                raise
            print(f"Download from {download_url} failed. Trying {urls[i + 1]}.")


def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):
    import tensorflow as tf

    # 各層の空のブロックを持つパラメーター辞書を初期化する
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    # チェックポイント内の各変数を順に処理する
    for name, _ in tf.train.list_variables(ckpt_path):
        # 変数を読み込み、サイズが 1 の次元を削除する
        variable_array = np.squeeze(tf.train.load_variable(ckpt_path, name))

        # 変数名を処理して必要な部分を取り出す
        variable_name_parts = name.split("/")[1:]  # 'model/' プレフィックスを除く

        # この変数の代入先となる辞書を特定する
        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]

        # ネストされた辞書に再帰的にアクセスするか、作成する
        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})

        # 最後のキーに変数の配列を代入する
        last_key = variable_name_parts[-1]
        target_dict[last_key] = variable_array

    return params
