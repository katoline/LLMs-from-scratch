# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# このファイルには第 3 章から第 4 章までの関連するコードをまとめており、
# DeepSeek スパースアテンション（DeepSeek Sparse Attention、DSA）を使うように適応させています。
# このファイルは単体のスクリプトとして実行できます。

# DSA は DeepSeek-V3.2 で導入された:
#   https://huggingface.co/deepseek-ai/DeepSeek-V3.2
# 技術レポート:
#   https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf

import argparse
import time
import tiktoken
import torch
import torch.nn as nn


#####################################
# DeepSeek スパースアテンション（DSA）
#####################################
# DSA は 2 つのコンポーネントを組み合わせる:
#   1. ライトニングインデクサー（Lightning Indexer）: 各クエリについて
#      ReLU(q · k) の内積を軽量なゲート付きの和でまとめ、すべての過去トークンにスコアを付ける。
#   2. トークンセレクター（Token Selector）: スコア上位 K 個の過去トークンを選び、
#      それ以外をマスクする。
#
# この教育用実装では、標準的なアテンションに密なマスクを適用する。
# DSA の選択ロジックを再現しているが、アテンションの計算量を O(L^2) から O(L*k) に
# 減らす融合スパースアテンションカーネルは含んでいない。
#
# 参照実装の着想元:
#   https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py


class LightningIndexer(nn.Module):
    """入力された各クエリについて、すべての過去トークンにスコアを付ける軽量なモジュール。

    各クエリトークン t と候補の過去トークン s について、スコアは
    ヘッドごとの内積のゲート付きの和になる:
        I_{t,s} = sum_j [ (w_{t,j} / sqrt(H_I)) * ReLU((q_{t,j} · k_s) / sqrt(d_I)) ]

    ここで w_{t,j} は入力から得られる学習可能なヘッドごとのスカラー重み、
    H_I はインデックスヘッドの数、d_I はインデックスヘッドの次元、
    j はインデックスヘッドの添字を表す。

    Args:
        d_model:       モデルの次元（emb_dim と同じ）。
        index_n_heads: 軽量なインデックスヘッドの数（論文の H_I）。
        index_head_dim: 各インデックスヘッドの次元。
    """

    def __init__(self, d_model: int, index_n_heads: int, index_head_dim: int):
        super().__init__()
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim

        # 入力をインデクサーのクエリベクトルに射影する: (d_model -> index_n_heads * index_head_dim)
        self.W_q_index = nn.Linear(d_model, index_n_heads * index_head_dim, bias=False)
        # 入力を共有キーベクトルに射影する: (d_model -> index_head_dim)
        self.W_k_index = nn.Linear(d_model, index_head_dim, bias=False)
        # ヘッドごとの重みスカラーを学習する: (d_model -> index_n_heads)、V3.2 論文と同様
        self.W_weights = nn.Linear(d_model, index_n_heads, bias=False)

        self.scale = index_head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,         # (b, T, d_model)  現在のトークン
        x_ctx: torch.Tensor,     # (b, S, d_model)  過去と現在のすべてのトークン
        topk: int,
        causal_mask: torch.Tensor | None = None,  # (T, S) の浮動小数点マスク
    ) -> torch.Tensor:
        """上位 K 個のトークンのインデックスを形状 (b, T, topk) で返す。"""
        b, T, _ = x.shape
        _, S, _ = x_ctx.shape

        # インデクサーのクエリ: (b, T, H_I, head_dim)
        q = self.W_q_index(x).view(b, T, self.index_n_heads, self.index_head_dim)
        # インデクサーのキー: (b, S, head_dim)
        k = self.W_k_index(x_ctx)  # (b, S, head_dim)

        # 各ヘッドについて ReLU(q · k^T) を計算する: (b, T, H_I, S)
        # ブロードキャストのため k: (b, S, head_dim) -> (b, 1, S, head_dim)
        raw = torch.einsum("bthd,bsd->bths", q, k) * self.scale  # (b, T, H_I, S)
        raw = torch.relu(raw)

        # ヘッドごとの学習されたゲート: (b, T, H_I)
        # 参照実装では、インデックスヘッド上の確率分布ではなく、
        # sqrt(H_I) でスケールした生の学習ゲートを使う。
        w = self.W_weights(x)  # (b, T, H_I)
        w = w * (self.index_n_heads ** -0.5)

        # ヘッドにわたる重み付きの和 -> インデックススコア (b, T, S)
        index_scores = torch.einsum("bth,bths->bts", w, raw)  # (b, T, S)

        if causal_mask is not None:
            index_scores = index_scores + causal_mask  # バッチ方向にブロードキャスト

        # 上位 K 個の位置を選ぶ。topk は利用可能なコンテキスト長 S で上限が設けられる。
        k_val = min(topk, S)
        topk_indices = index_scores.topk(k_val, dim=-1).indices  # (b, T, k)
        return topk_indices


class MultiHeadAttentionWithDSA(nn.Module):
    """DeepSeek スパースアテンション（DSA）を使ったマルチヘッド因果的自己アテンション。

    フルのアテンションスコアを計算した後、ライトニングインデクサーが
    各クエリについて最も関連性の高い上位 K 個の過去トークンを選び、
    それ以外の位置はソフトマックスの前に -inf にマスクされる。
    これにより、DSA の選択トークンの挙動を保ちながら、
    分かりやすさのために密なアテンション行列を使う。

    Args:
        d_in:           入力の次元。
        d_out:          出力の次元（num_heads で割り切れる必要がある）。
        dropout:        ドロップアウトの確率。
        num_heads:      標準的なアテンションヘッドの数。
        qkv_bias:       Q/K/V の射影でバイアスを使うかどうか。
        index_n_heads:  軽量なインデックスヘッドの数（H_I）。
        index_head_dim: インデックスヘッドあたりの次元。
        topk:           各クエリがアテンションするトークン数（k）。
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
        index_n_heads: int = 4,
        index_head_dim: int = 64,
        topk: int = 64,
    ):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.topk = topk

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        self.indexer = LightningIndexer(d_in, index_n_heads, index_head_dim)

        ####################################################
        # KV キャッシュ関連のコード
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        # インデクサーのキー射影のために元の入力トークンを保持する
        self.register_buffer("cache_x", None, persistent=False)
        self.ptr_current_pos = 0
        ####################################################

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None
        self.cache_x = None
        self.ptr_current_pos = 0

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        b, num_tokens, d_in = x.shape

        queries = self.W_query(x)
        keys_new = self.W_key(x)
        values_new = self.W_value(x)

        # (b, T, num_heads, head_dim) に形状を変える
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys_new = keys_new.view(b, num_tokens, self.num_heads, self.head_dim)
        values_new = values_new.view(b, num_tokens, self.num_heads, self.head_dim)

        ####################################################
        # KV キャッシュ関連
        if use_cache:
            if self.cache_k is None:
                keys = keys_new
                values = values_new
                x_ctx = x
            else:
                keys = torch.cat([self.cache_k, keys_new], dim=1)
                values = torch.cat([self.cache_v, values_new], dim=1)
                x_ctx = torch.cat([self.cache_x, x], dim=1)
            self.cache_k = keys
            self.cache_v = values
            self.cache_x = x_ctx
            q_start = self.ptr_current_pos
            k_start = 0
            self.ptr_current_pos += num_tokens
        else:
            keys = keys_new
            values = values_new
            x_ctx = x
            q_start = 0
            k_start = 0
        ####################################################

        # 転置: (b, T, num_heads, head_dim) -> (b, num_heads, T, head_dim)
        queries_t = queries.transpose(1, 2)
        keys_t = keys.transpose(1, 2)
        values_t = values.transpose(1, 2)

        # フルのスケール付き内積アテンションスコア: (b, num_heads, T_q, T_k)
        attn_scores = queries_t @ keys_t.transpose(2, 3)

        num_tokens_Q = queries_t.shape[-2]
        num_tokens_K = keys_t.shape[-2]
        device = x.device

        # ---- 因果マスクを作る（浮動小数点、マスクする位置は -inf） ----
        q_positions = torch.arange(q_start, q_start + num_tokens_Q, device=device, dtype=torch.long)
        k_positions = torch.arange(k_start, k_start + num_tokens_K, device=device, dtype=torch.long)
        causal_bool = q_positions.unsqueeze(-1) < k_positions.unsqueeze(0)  # (T_q, T_k)
        causal_float = torch.zeros(num_tokens_Q, num_tokens_K, device=device, dtype=attn_scores.dtype)
        causal_float.masked_fill_(causal_bool, float("-inf"))

        # ---- DSA: ライトニングインデクサー → スパースマスク ----
        # インデクサーは現在のクエリ（x）とすべてのコンテキストトークン（x_ctx）を受け取る。
        # 未来のトークンがインデックス選択から除外されるように causal_float を渡す。
        topk_indices = self.indexer(x, x_ctx, self.topk, causal_mask=causal_float)
        # topk_indices: (b, T_q, k)

        # スパースマスクを作る: 全体を -inf にし、選択した位置を 0 にする
        sparse_mask = torch.full(
            (b, num_tokens_Q, num_tokens_K), float("-inf"), device=device, dtype=attn_scores.dtype
        )
        sparse_mask.scatter_(-1, topk_indices, 0.0)  # (b, T_q, T_k)

        # 因果マスクとスパースマスクを組み合わせ、ヘッド方向にブロードキャストする
        combined_mask = causal_float.unsqueeze(0) + sparse_mask  # (b, T_q, T_k)
        attn_scores = attn_scores + combined_mask.unsqueeze(1)  # (b, num_heads, T_q, T_k)

        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 形状: (b, num_heads, T_q, head_dim)
        context_vec = attn_weights @ values_t
        # 転置して形状を変える: (b, T_q, d_out)
        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec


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
        self.att = MultiHeadAttentionWithDSA(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
            index_n_heads=cfg["index_n_heads"],
            index_head_dim=cfg["index_head_dim"],
            topk=cfg["topk"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        # アテンションブロックのショートカット接続
        shortcut = x
        x = self.norm1(x)

        ####################################################
        # KV キャッシュ関連
        x = self.att(x, use_cache=use_cache)
        ####################################################

        x = self.drop_shortcut(x)
        x = x + shortcut  # 元の入力を加え戻す

        # フィードフォワードブロックのショートカット接続
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # 元の入力を加え戻す

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        ####################################################
        # KV キャッシュ関連
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.current_pos = 0
        ####################################################

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        ####################################################
        # KV キャッシュ関連
        if use_cache:
            pos_ids = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device, dtype=torch.long)
            self.current_pos += seq_len
        else:
            pos_ids = torch.arange(0, seq_len, device=in_idx.device, dtype=torch.long)
        pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
        ####################################################

        x = tok_embeds + pos_embeds  # 形状 [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)

        ####################################################
        # KV キャッシュ関連
        for blk in self.trf_blocks:
            x = blk(x, use_cache=use_cache)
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
        description="Run GPT with DeepSeek Sparse Attention (DSA)."
    )
    parser.add_argument("--emb_dim", type=int, default=768, help="Model embedding dimension.")
    parser.add_argument("--n_heads", type=int, default=12, help="Number of attention heads.")
    parser.add_argument("--n_layers", type=int, default=12, help="Number of transformer blocks.")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Number of tokens to generate.")
    parser.add_argument("--index_n_heads", type=int, default=4,
                        help="Number of lightweight indexer heads (H_I in the DSA paper).")
    parser.add_argument("--index_head_dim", type=int, default=64,
                        help="Dimension of each indexer head.")
    parser.add_argument("--topk", type=int, default=64,
                        help="Number of tokens each query attends to (k). "
                             "For short sequences this is capped at sequence length.")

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
        "index_n_heads": args.index_n_heads,
        "index_head_dim": args.index_head_dim,
        "topk": args.topk,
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
