# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import json
import os
import psutil
import requests

import torch
from tqdm import tqdm
from torch.utils.data import Dataset


def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        text_data = response.text
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


# 書籍ではもともと以下のコードを使用していました
# しかし urllib は古いプロトコル設定を使うため、
# VPN を利用している一部の読者で問題が起こる可能性があります。
# 上記の `requests` 版はその点でより堅牢です。


# import urllib

# def download_and_load_file(file_path, url):

#     if not os.path.exists(file_path):
#         with urllib.request.urlopen(url) as response:
#             text_data = response.read().decode("utf-8")
#         with open(file_path, "w", encoding="utf-8") as file:
#             file.write(text_data)

#     else:
#         with open(file_path, "r", encoding="utf-8") as file:
#             text_data = file.read()

#     with open(file_path, "r", encoding="utf-8") as file:
#         data = json.load(file)

#     return data


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # テキストを事前にトークン化する
        self.encoded_texts = []
        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_draft_1(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    # バッチ内で最長の系列を見つけ、最長長に +1 して
    # 下でパディングトークンを 1 つ余分に追加できるようにする
    batch_max_length = max(len(item)+1 for item in batch)

    # 入力をパディングして準備する
    inputs_lst = []

    for item in batch:
        new_item = item.copy()
        # <|endoftext|> トークンを追加する
        new_item += [pad_token_id]
        # 系列を batch_max_length までパディングする
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        # padded[:-1] により、batch_max_length の +1 の設定で追加された
        # 余分なパディングトークンを取り除く
        # （この余分なパディングトークンは後のコードで重要になる）
        inputs = torch.tensor(padded[:-1])
        inputs_lst.append(inputs)

    # 入力のリストをテンソルに変換し、対象のデバイスに転送する
    inputs_tensor = torch.stack(inputs_lst).to(device)
    return inputs_tensor


def custom_collate_draft_2(
    batch,
    pad_token_id=50256,
    device="cpu"
):
    # バッチ内で最長の系列を見つける
    batch_max_length = max(len(item)+1 for item in batch)

    # 入力をパディングして準備する
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # <|endoftext|> トークンを追加する
        new_item += [pad_token_id]
        # 系列を max_length までパディングする
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])  # 入力用に最後のトークンを切り捨てる
        targets = torch.tensor(padded[1:])  # ターゲット用に右へ 1 つずらす
        inputs_lst.append(inputs)
        targets_lst.append(targets)

    # 入力のリストをテンソルに変換し、対象のデバイスに転送する
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
):
    # バッチ内で最長の系列を見つける
    batch_max_length = max(len(item)+1 for item in batch)

    # 入力とターゲットをパディングして準備する
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        # <|endoftext|> トークンを追加する
        new_item += [pad_token_id]
        # 系列を max_length までパディングする
        padded = (
            new_item + [pad_token_id] *
            (batch_max_length - len(new_item))
        )
        inputs = torch.tensor(padded[:-1])  # 入力用に最後のトークンを切り捨てる
        targets = torch.tensor(padded[1:])  # ターゲット用に右へ 1 つずらす

        # 追加: ターゲット内の最初のパディングトークン以外を ignore_index に置き換える
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # 追加: 必要に応じて最大系列長に切り詰める
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    # 入力とターゲットのリストをテンソルに変換し、対象のデバイスに転送する
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)

    return inputs_tensor, targets_tensor


def check_if_running(process_name):
    running = False
    for proc in psutil.process_iter(["name"]):
        if process_name in proc.info["name"]:
            running = True
            break
    return running


def query_model(
    prompt,
    model="llama3",
    url="http://localhost:11434/api/chat"
):
    # データペイロードを辞書として作成する
    data = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "options": {     # 以下の設定は決定論的な応答を得るために必要
            "seed": 123,
            "temperature": 0,
            "num_ctx": 2048
        }
    }

    # POST リクエストを送信する
    with requests.post(url, json=data, stream=True, timeout=30) as r:
        r.raise_for_status()
        response_data = ""
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            response_json = json.loads(line)
            if "message" in response_json:
                response_data += response_json["message"]["content"]

    return response_data


def generate_model_scores(json_data, json_key, model="llama3"):
    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
            continue

    return scores
