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
from llms_from_scratch.ch06 import classify_review


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_and_tokenizer():
    """
    第 6 章で作成したファインチューニング済み GPT-2 モデルを読み込むコード。
    先に第 6 章のコードを実行して、必要な model.pth ファイルを生成しておく必要があります。
    """

    GPT_CONFIG_124M = {
        "vocab_size": 50257,     # 語彙サイズ
        "context_length": 1024,  # コンテキスト長
        "emb_dim": 768,          # 埋め込みの次元
        "n_heads": 12,           # アテンションヘッドの数
        "n_layers": 12,          # 層の数
        "drop_rate": 0.1,        # ドロップアウト率
        "qkv_bias": True         # クエリ・キー・バリューのバイアス
    }

    tokenizer = tiktoken.get_encoding("gpt2")

    model_path = Path("..") / "01_main-chapter-code" / "review_classifier.pth"
    if not model_path.exists():
        print(
            f"Could not find the {model_path} file. Please run the chapter 6 code"
            " (ch06.ipynb) to generate the review_classifier.pth file."
        )
        sys.exit()

    # モデルをインスタンス化する
    model = GPTModel(GPT_CONFIG_124M)

    # ch06.ipynb の 6.5 節と同じように、モデルを分類器に変換する
    num_classes = 2
    model.out_head = torch.nn.Linear(in_features=GPT_CONFIG_124M["emb_dim"], out_features=num_classes)

    # 次にモデルの重みを読み込む
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    return tokenizer, model


# 下の chainlit 関数に必要なトークナイザーとモデルファイルを取得する
tokenizer, model = get_model_and_tokenizer()


@chainlit.on_message
async def main(message: chainlit.Message):
    """
    Chainlit のメイン関数。
    """
    user_input = message.content

    label = classify_review(user_input, model, tokenizer, device, max_length=120)

    await chainlit.Message(
        content=f"{label}",  # モデルの応答をインターフェースに返す
    ).send()
