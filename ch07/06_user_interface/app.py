# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from pathlib import Path
import sys

import tiktoken
import torch
import chainlit


# llms_from_scratch のインストール手順については次を参照:
# https://github.com/rasbt/LLMs-from-scratch/tree/main/pkg
from llms_from_scratch.ch04 import GPTModel
from llms_from_scratch.ch05 import (
    generate,
    text_to_token_ids,
    token_ids_to_text,
)
from llms_from_scratch.ch07 import format_input

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_and_tokenizer():
    """
    第 7 章で生成したファインチューニング済みの重みを持つ GPT-2 モデルを読み込むコード。
    先に第 7 章のコードを実行して、必要な gpt2-medium355M-sft.pth ファイルを生成しておく必要があります。
    """

    GPT_CONFIG_355M = {
        "vocab_size": 50257,     # 語彙サイズ
        "context_length": 1024,  # 短縮したコンテキスト長（元は 1024）
        "emb_dim": 1024,         # 埋め込みの次元
        "n_heads": 16,           # アテンションヘッドの数
        "n_layers": 24,          # 層の数
        "drop_rate": 0.0,        # ドロップアウト率
        "qkv_bias": True         # クエリ・キー・バリューのバイアス
    }

    tokenizer = tiktoken.get_encoding("gpt2")

    model_path = Path("..") / "01_main-chapter-code" / "gpt2-medium355M-sft.pth"
    if not model_path.exists():
        print(
            f"Could not find the {model_path} file. Please run the chapter 7 code "
            " (ch07.ipynb) to generate the gpt2-medium355M-sft.pt file."
        )
        sys.exit()

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = GPTModel(GPT_CONFIG_355M)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    return tokenizer, model, GPT_CONFIG_355M


def extract_response(response_text, input_text):
    return response_text[len(input_text):].replace("### Response:", "").strip()


# 以下の chainlit 関数で必要となるトークナイザーとモデルファイルを取得する
tokenizer, model, model_config = get_model_and_tokenizer()


@chainlit.on_message
async def main(message: chainlit.Message):
    """
    Chainlit のメイン関数。
    """

    torch.manual_seed(123)

    # 第 7 章の指示ファインチューニング時と同じプロンプト形式を使う
    prompt = format_input({"instruction": message.content, "input": ""})

    token_ids = generate(  # この関数は内部で既に `with torch.no_grad()` を使っている
        model=model,
        idx=text_to_token_ids(prompt, tokenizer).to(device),  # ユーザーのテキストは `message.content` として提供される
        max_new_tokens=35,
        context_size=model_config["context_length"],
        eos_id=50256
    )

    text = token_ids_to_text(token_ids, tokenizer)
    response = extract_response(text, prompt)

    await chainlit.Message(
        content=f"{response}",  # モデルの応答をインターフェースに返す
    ).send()
