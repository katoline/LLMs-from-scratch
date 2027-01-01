# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from .ch05 import calc_loss_batch, evaluate_model, generate_and_print_sample

import math
import torch


def find_highest_gradient(model):
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            grad_values = param.grad.data.flatten()
            max_grad_param = grad_values.max()
            if max_grad is None or max_grad_param > max_grad:
                max_grad = max_grad_param
    return max_grad


def train_model(model, train_loader, val_loader, optimizer, device,
                n_epochs, eval_freq, eval_iter, start_context, tokenizer,
                warmup_steps, initial_lr=3e-05, min_lr=1e-6, orig_book_version=False):

    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1

    # オプティマイザーから最大学習率を取得する
    peak_lr = optimizer.param_groups[0]["lr"]

    # 学習プロセス全体の総イテレーション数を計算する
    total_training_steps = len(train_loader) * n_epochs

    # ウォームアップ段階における学習率の増分を計算する
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for epoch in range(n_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            global_step += 1

            # 現在の段階（ウォームアップまたはコサインアニーリング）に応じて学習率を調整する
            if global_step < warmup_steps:
                # 線形ウォームアップ
                lr = initial_lr + global_step * lr_increment
            else:
                # ウォームアップ後のコサインアニーリング
                progress = ((global_step - warmup_steps) /
                            (total_training_steps - warmup_steps))
                lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

            # 計算した学習率をオプティマイザーに適用する
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)  # 現在の学習率を記録する

            # 損失を計算し、逆伝播する
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            # 勾配爆発を防ぐため、ウォームアップ段階の後に勾配クリッピングを適用する
            if orig_book_version:
                if global_step > warmup_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            else:
                if global_step >= warmup_steps:  # 書籍の元のコードでは global_step > warmup_steps を使用していたため、ウォームアップ直後にクリッピングのステップが 1 回飛ばされていた
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            tokens_seen += input_batch.numel()

            # 定期的に学習データと検証データでモデルを評価する
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader,
                    device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                # 現在の損失値を表示する
                print(f"Ep {epoch+1} (Iter {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}")

        # 学習の進捗を確認するため、モデルからサンプルを生成して表示する
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen, track_lrs
