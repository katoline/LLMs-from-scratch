# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import tiktoken
import torch
import chainlit

# llms_from_scratch のインストール手順は次を参照:
# https://github.com/rasbt/LLMs-from-scratch/tree/main/pkg
from llms_from_scratch.ch04 import GPTModel
from llms_from_scratch.ch05 import (
    download_and_load_gpt2,
    generate,
    load_weights_into_gpt,
    text_to_token_ids,
    token_ids_to_text,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_and_tokenizer():
    """
    OpenAI が公開している事前学習済みの重みを使って GPT-2 モデルを読み込むコード。
    第 5 章のコードと同様の構成。
    現在のフォルダーにモデルがまだ存在しない場合は、自動的にダウンロードされる。
    """

    CHOOSE_MODEL = "gpt2-small (124M)"  # 必要に応じて、下の model_configs にある別のモデルに置き換える

    BASE_CONFIG = {
        "vocab_size": 50257,     # 語彙サイズ
        "context_length": 1024,  # コンテキスト長
        "drop_rate": 0.0,        # ドロップアウト率
        "qkv_bias": True         # クエリ・キー・バリューのバイアス
    }

    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }

    model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")

    BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

    settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

    gpt = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(gpt, params)
    gpt.to(device)
    gpt.eval()

    tokenizer = tiktoken.get_encoding("gpt2")

    return tokenizer, gpt, BASE_CONFIG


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
