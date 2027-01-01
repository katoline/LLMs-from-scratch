# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# このファイルには、これまでに学んだ
# 第 2 章から第 4 章までの関連するコードをすべてまとめています。
# このファイルは単体のスクリプトとして実行できます。

import torch


#####################################
# 第 5 章
#####################################
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # バッチ次元を追加する
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)  # バッチ次元を取り除く
    return tokenizer.decode(flat.tolist())


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):

    # for ループはこれまでと同じ: ロジットを取得し、最後のタイムステップだけに注目する
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # 新規: top_k サンプリングでロジットを絞り込む
        if top_k is not None:
            # top_k 個の値だけを保持する
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # 新規: 温度スケーリングを適用する
        if temperature > 0.0:
            logits = logits / temperature

            # 新規（書籍にない項目）: mps デバイスでも同等の結果を得るための数値安定性の工夫
            # softmax の前に各行の最大値を引く
            logits = logits - logits.max(dim=-1, keepdim=True).values

            # softmax を適用して確率を得る
            probs = torch.softmax(logits, dim=-1)  # 形状: (batch_size, vocab_size)

            # 分布からサンプリングする
            idx_next = torch.multinomial(probs, num_samples=1)  # 形状: (batch_size, 1)

        # それ以外はこれまでと同じ: ロジット値が最も高い語彙エントリのインデックスを取得する
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # 形状: (batch_size, 1)

        if idx_next == eos_id:  # eos_id が指定されており、系列の終端トークンに到達した場合は生成を早期に停止する
            break

        # これまでと同じ: サンプリングしたインデックスを進行中の系列に追加する
        idx = torch.cat((idx, idx_next), dim=1)  # 形状: (batch_size, num_tokens+1)

    return idx
