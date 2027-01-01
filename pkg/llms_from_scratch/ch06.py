# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch


import zipfile
import os
from pathlib import Path

import requests
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
import torch
import pandas as pd


def download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return

    # ファイルをダウンロードする
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    with open(zip_path, "wb") as out_file:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                out_file.write(chunk)

    # ファイルを解凍する
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    # .tsv ファイル拡張子を付ける
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")


def create_balanced_dataset(df):

    # "spam" のインスタンス数を数える
    num_spam = df[df["Label"] == "spam"].shape[0]

    # "spam" のインスタンス数に合わせて "ham" のインスタンスを無作為にサンプリングする
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)

    # "ham" の "サブセット" と "spam" を結合する
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])

    return balanced_df


def random_split(df, train_frac, validation_frac):
    # DataFrame 全体をシャッフルする
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)

    # 分割位置のインデックスを計算する
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    # DataFrame を分割する
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df


class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)

        # テキストを事前にトークン化する
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            # 系列が max_length より長い場合は切り詰める
            self.encoded_texts = [
                encoded_text[:self.max_length]
                for encoded_text in self.encoded_texts
            ]

        # 最長の系列に合わせて系列をパディングする
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length
        # 注: このメソッドをより Python らしく実装したバージョンは次のとおりで、
        # 次の章でも使われています:
        # return max(len(encoded_text) for encoded_text in self.encoded_texts)


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]  # 最後の出力トークンのロジット
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # 最後の出力トークンのロジット
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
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


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                            eval_freq, eval_iter):
    # 損失と処理済み事例数を記録するリストを初期化する
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    # メインの学習ループ
    for epoch in range(num_epochs):
        model.train()  # モデルを学習モードに設定する

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # 前のバッチの反復で求めた損失勾配をリセットする
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()  # 損失の勾配を計算する
            optimizer.step()  # 損失の勾配を使ってモデルの重みを更新する
            examples_seen += input_batch.shape[0]  # 追加: トークンではなく事例数を追跡する
            global_step += 1

            # 任意の評価ステップ
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # 各エポックの後に精度を計算する
        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # エポックに対する学習損失と検証損失をプロットする
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    # 処理済み事例数用の第 2 の x 軸を作成する
    ax2 = ax1.twiny()  # 同じ y 軸を共有する第 2 の x 軸を作成する
    ax2.plot(examples_seen, train_values, alpha=0)  # 目盛りを揃えるための不可視のプロット
    ax2.set_xlabel("Examples seen")

    fig.tight_layout()  # 余白を取るためにレイアウトを調整する
    plt.savefig(f"{label}-plot.pdf")
    plt.show()


def classify_review(text, model, tokenizer, device, max_length, pad_token_id=50256):
    model.eval()

    # モデルへの入力を準備する
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    # 注: 書籍ではもともと誤って pos_emb.weight.shape[1] と書かれていた
    # コードは動作したものの、不要な切り詰め（1024 ではなく 768 への切り詰め）が起きるはずだった

    if max_length is None or not 1 <= max_length <= supported_context_length:
        raise ValueError(
            f"max_length must be between 1 and {supported_context_length}."
        )

    # 系列が長すぎる場合は切り詰める
    input_ids = input_ids[:max_length]

    # 最長の系列に合わせて系列をパディングする
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0) # バッチ次元を追加する

    # モデルによる推論
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]  # 最後の出力トークンのロジット
    predicted_label = torch.argmax(logits, dim=-1).item()

    # 分類結果を返す
    return "spam" if predicted_label == 1 else "not spam"
