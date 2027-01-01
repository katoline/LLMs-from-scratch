# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from pathlib import Path
import sys

import tiktoken
import torch
import chainlit

# llms_from_scratch のインストール手順は次を参照:
# https://github.com/rasbt/LLMs-from-scratch/tree/main/pkg
from llms_from_scratch.ch04 import GPTModel
from llms_from_scratch.ch05 import (
    generate,
    text_to_token_ids,
    token_ids_to_text,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_and_tokenizer():
    """
    第 5 章で生成した事前学習済みの重みを使って GPT-2 モデルを読み込むコード。
    必要な model.pth ファイルを生成するため、先に第 5 章のコードを実行しておく必要がある。
    """

    GPT_CONFIG_124M = {
        "vocab_size": 50257,    # 語彙サイズ
        "context_length": 256,  # 短縮したコンテキスト長（元は 1024）
        "emb_dim": 768,         # 埋め込みの次元
        "n_heads": 12,          # アテンションヘッドの数
        "n_layers": 12,         # 層の数
        "drop_rate": 0.1,       # ドロップアウト率
        "qkv_bias": False       # クエリ・キー・バリューのバイアス
    }

    tokenizer = tiktoken.get_encoding("gpt2")

    model_path = Path("..") / "01_main-chapter-code" / "model.pth"
    if not model_path.exists():
        print(f"Could not find the {model_path} file. Please run the chapter 5 code (ch05.ipynb) to generate the model.pth file.")
        sys.exit()

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = GPTModel(GPT_CONFIG_124M)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    return tokenizer, model, GPT_CONFIG_124M


# 下の chainlit 関数で必要なトークナイザーとモデルファイルを取得する
tokenizer, model, model_config = get_model_and_tokenizer()


@chainlit.on_message
async def main(message: chainlit.Message):
    """
    Chainlit のメイン関数。
    """
    token_ids = generate(  # この関数は内部で既に `with torch.no_grad()` を使っている
        model=model,
        idx=text_to_token_ids(message.content, tokenizer).to(device),  # ユーザーのテキストは `message.content` として渡される
        max_new_tokens=50,
        context_size=model_config["context_length"],
        top_k=1,
        temperature=0.0
    )

    text = token_ids_to_text(token_ids, tokenizer)

    await chainlit.Message(
        content=f"{text}",  # モデルの応答をインターフェースに返す
    ).send()
