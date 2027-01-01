# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# このファイルには第 3 章から第 4 章までの関連するコードをまとめており、
# 層間 KV 共有（cross-layer KV sharing）を使うように適応させています。
# このファイルは単体のスクリプトとして実行できます。

import argparse
import time
import tiktoken
import torch
import torch.nn as nn


#####################################
# 第 3 章
#####################################
class MultiHeadAttentionWithKVSharing(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # 射影の次元を目的の出力次元に合わせて縮小する

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # 各ヘッドの出力をまとめる線形層
        self.dropout = nn.Dropout(dropout)

        ####################################################
        # KV キャッシュ関連のコード
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        self.ptr_current_pos = 0
        ####################################################

    def forward(self, x, use_cache=False, shared_kv=None):
        b, num_tokens, d_in = x.shape

        queries = self.W_query(x)

        # `num_heads` 次元を追加することで、行列を暗黙的に分割する
        # 最後の次元を展開する: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        ####################################################
        # KV キャッシュ関連
        if shared_kv is None:
            keys_new = self.W_key(x)  # 形状: (b, num_tokens, d_out)
            values_new = self.W_value(x)

            keys_new = keys_new.view(b, num_tokens, self.num_heads, self.head_dim)
            values_new = values_new.view(b, num_tokens, self.num_heads, self.head_dim)

            if use_cache:
                if self.cache_k is None:
                    self.cache_k, self.cache_v = keys_new, values_new
                else:
                    self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)
                    self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
                keys, values = self.cache_k, self.cache_v
            else:
                keys, values = keys_new, values_new
                if self.cache_k is not None or self.cache_v is not None:
                    self.reset_cache()

            new_shared_kv = (keys, values)
        else:
            keys, values = shared_kv
            new_shared_kv = None
        ####################################################

        # 転置: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # 因果マスク付きでスケール付き内積アテンション（別名セルフアテンション）を計算する
        attn_scores = queries @ keys.transpose(2, 3)  # 各ヘッドの内積

        ####################################################
        # 因果マスク
        num_tokens_Q = queries.shape[-2]
        num_tokens_K = keys.shape[-2]
        device = queries.device
        if use_cache:
            q_positions = torch.arange(
                self.ptr_current_pos,
                self.ptr_current_pos + num_tokens_Q,
                device=device,
                dtype=torch.long,
            )
            self.ptr_current_pos += num_tokens_Q
        else:
            q_positions = torch.arange(num_tokens_Q, device=device, dtype=torch.long)
            self.ptr_current_pos = 0
        k_positions = torch.arange(num_tokens_K, device=device, dtype=torch.long)
        mask_bool = q_positions.unsqueeze(-1) < k_positions.unsqueeze(0)

        # マスクを使ってアテンションスコアを埋める
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 形状: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # ヘッドを統合する。ここで self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # オプションの射影

        return context_vec, new_shared_kv

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0


#####################################
# 第 4 章
#####################################
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttentionWithKVSharing(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False, shared_kv=None):
        # アテンションブロックのショートカット接続
        shortcut = x
        x = self.norm1(x)

        # x = self.att(x)   # 形状 [batch_size, num_tokens, emb_size]
        ####################################################
        #  KV キャッシュ関連
        x, new_shared_kv = self.att(x, use_cache=use_cache, shared_kv=shared_kv)
        ####################################################

        x = self.drop_shortcut(x)
        x = x + shortcut  # 元の入力を加え戻す

        # フィードフォワードブロックのショートカット接続
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # 元の入力を加え戻す

        return x, new_shared_kv


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if not 1 <= cfg["n_kv_producing_layers"] <= cfg["n_layers"]:
            raise ValueError("n_kv_producing_layers must be between 1 and n_layers.")

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # self.trf_blocks = nn.Sequential(
        #    *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        ####################################################
        #  KV キャッシュ関連
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.n_kv_producing_layers = cfg["n_kv_producing_layers"]
        self.current_pos = 0
        ####################################################

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        # pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        ####################################################
        #  KV キャッシュ関連
        if use_cache:
            pos_ids = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device, dtype=torch.long)
            self.current_pos += seq_len
        else:
            pos_ids = torch.arange(0, seq_len, device=in_idx.device, dtype=torch.long)
        pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
        ####################################################

        x = tok_embeds + pos_embeds  # 形状 [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)

        # x = self.trf_blocks(x)
        ####################################################
        # KV キャッシュ関連
        shared_kv = None
        for layer_idx, blk in enumerate(self.trf_blocks):
            if layer_idx < self.n_kv_producing_layers:
                x, shared_kv = blk(x, use_cache=use_cache, shared_kv=None)
            else:
                x, _ = blk(x, use_cache=use_cache, shared_kv=shared_kv)
        ####################################################

        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

    ####################################################
    # KV キャッシュ関連
    def reset_kv_cache(self):
        for blk in self.trf_blocks:
            blk.att.reset_cache()
        self.current_pos = 0
    ####################################################


def generate_text_simple_cached(model, idx, max_new_tokens,
                                context_size=None, use_cache=True):
    model.eval()
    model_limit = model.pos_emb.num_embeddings
    ctx_len = min(context_size or model_limit, model_limit)

    with torch.no_grad():
        if use_cache:
            # 生成した各トークンは次のトークンを予測するためにモデルへ戻されるが、
            # 生成が止まる最後のトークンだけは戻さない。そのため、KV キャッシュには
            # max_new_tokens - 1 個の生成トークン分のスペースだけが必要になる。
            prompt_len = min(idx.shape[1], ctx_len)
            assert prompt_len + max(0, max_new_tokens - 1) <= ctx_len, (
                "Prompt tokens plus cached generated tokens exceed context length; "
                "the KV cache path cannot slide the window."
            )
            # プロンプト全体でキャッシュを初期化する
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], use_cache=True)

            for step in range(max_new_tokens):
                # a) 対数確率が最も高いトークンを選ぶ（貪欲サンプリング）
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                # b) 生成中の系列に追加する
                idx = torch.cat([idx, next_idx], dim=1)
                # c) 新しいトークンだけをモデルに入力する
                if step + 1 < max_new_tokens:  # 最後のトークンを生成した後の順伝播は省略する
                    logits = model(next_idx, use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], use_cache=False)
                next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run GPT with cross-layer KV sharing.",
    )
    parser.add_argument("--emb_dim", type=int, default=768, help="Model embedding dimension.")
    parser.add_argument("--n_heads", type=int, default=12, help="Number of attention heads.")
    parser.add_argument("--n_layers", type=int, default=12, help="Number of transformer blocks.")
    parser.add_argument("--n_kv_producing_layers", type=int, default=6,
                        help="Number of early layers that compute and cache their own K/V tensors.")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Number of tokens to generate.")
    args = parser.parse_args()

    start_context = "Hello, I am"
    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = tokenizer.encode(start_context)

    GPT_CONFIG_124M = {
        "vocab_size": 50257,        # 語彙サイズ
        "context_length": args.max_new_tokens + len(encoded),
        "emb_dim": args.emb_dim,    # 埋め込み次元
        "n_heads": args.n_heads,    # アテンションヘッドの数
        "n_layers": args.n_layers,  # 層の数
        "drop_rate": 0.0,           # ドロップアウト率
        "qkv_bias": False,          # Query-Key-Value のバイアス
        "n_kv_producing_layers": args.n_kv_producing_layers,
    }
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device, dtype=torch.bfloat16)
    model.eval()  # ドロップアウトを無効にする

    encoded_tensor = torch.tensor(encoded, device=device).unsqueeze(0)
    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", start_context)
    print("Encoded input text:", encoded)
    print("encoded_tensor.shape:", encoded_tensor.shape)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()

    token_ids = generate_text_simple_cached(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=args.max_new_tokens,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start

    decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", token_ids)
    print("Output length:", len(token_ids[0]))
    print("Output text:", decoded_text)

    print(f"\nTime: {total_time:.2f} sec")
    new_tokens = token_ids.shape[1] - encoded_tensor.shape[1]
    print(f"{int(new_tokens/total_time)} tokens/sec")
    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
        print(f"Max memory allocated: {max_mem_gb:.2f} GB")


if __name__ == "__main__":
    main()
