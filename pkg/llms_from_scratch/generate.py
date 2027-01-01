# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# 本編では扱っていない、テキスト生成のための追加ユーティリティ関数と
# ヘルパー関数

def trim_input_tensor(input_ids_tensor, context_len, max_new_tokens):
    if max_new_tokens > context_len:
        raise ValueError("max_new_tokens must not exceed context_len.")
    # 最後に生成されたトークンは、もう一度フォワードパスを通す必要がない。
    keep_len = max(1, context_len - max(0, max_new_tokens - 1))

    # プロンプトが長すぎる場合は、左側を切り詰めて keep_len に収める
    if input_ids_tensor.shape[1] > keep_len:
        input_ids_tensor = input_ids_tensor[:, -keep_len:]

    return input_ids_tensor
