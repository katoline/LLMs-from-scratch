# GPT モデルの基本実装と KV キャッシュを使った各実装の結果を比較してテストするコード

import pytest
import torch
import tiktoken

from gpt_ch04 import GPTModel as GPTModelBase
from gpt_ch04 import generate_text_simple

from gpt_with_kv_cache import GPTModel as GPTModelKV1
from gpt_with_kv_cache_optimized import GPTModel as GPTModelKV2
from gpt_with_kv_cache import generate_text_simple_cached as generate_text_simple_cachedKV1
from gpt_with_kv_cache_optimized import generate_text_simple_cached as generate_text_simple_cachedKV2


GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "kv_window_size": 1024  # NEW: KV キャッシュのウィンドウサイズ
}


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("ModelClass", [GPTModelBase, GPTModelKV1, GPTModelKV2])
def test_gpt_model_equivalence_not_cached(ModelClass):
    torch.manual_seed(123)

    model = ModelClass(GPT_CONFIG_124M).to(device)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Hello, I am"
    encoded = tokenizer.encode(prompt)
    encoded_tensor = torch.tensor(encoded, device=device).unsqueeze(0)

    model_name = ModelClass.__module__ + "." + ModelClass.__name__

    token_ids = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=30,
        context_size=GPT_CONFIG_124M["context_length"]
    )

    if not hasattr(test_gpt_model_equivalence_not_cached, "results"):
        test_gpt_model_equivalence_not_cached.results = []

    test_gpt_model_equivalence_not_cached.results.append((model_name, token_ids))

    if len(test_gpt_model_equivalence_not_cached.results) == 3:
        base_name, base_output = test_gpt_model_equivalence_not_cached.results[0]
        for other_name, other_output in test_gpt_model_equivalence_not_cached.results[1:]:
            assert torch.equal(base_output, other_output), (
                f"Mismatch between {base_name} and {other_name}"
            )


@pytest.mark.parametrize("ModelClass", [GPTModelBase, GPTModelKV1, GPTModelKV2])
def test_gpt_model_equivalence_cached(ModelClass):
    torch.manual_seed(123)

    model = ModelClass(GPT_CONFIG_124M).to(device)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Hello, I am"
    encoded_tensor = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)

    model_name = ModelClass.__module__ + "." + ModelClass.__name__

    if ModelClass is GPTModelBase:
        token_ids = generate_text_simple(
            model=model,
            idx=encoded_tensor,
            max_new_tokens=30,
            context_size=GPT_CONFIG_124M["context_length"]
        )
    elif ModelClass is GPTModelKV1:
        token_ids = generate_text_simple_cachedKV1(
            model=model,
            idx=encoded_tensor,
            max_new_tokens=30,
            context_size=GPT_CONFIG_124M["context_length"]
        )
    else:
        token_ids = generate_text_simple_cachedKV2(
            model=model,
            idx=encoded_tensor,
            max_new_tokens=30,
            context_size=GPT_CONFIG_124M["context_length"]
        )

    if not hasattr(test_gpt_model_equivalence_cached, "results"):
        test_gpt_model_equivalence_cached.results = []

    test_gpt_model_equivalence_cached.results.append((model_name, token_ids))

    if len(test_gpt_model_equivalence_cached.results) == 3:
        base_name, base_output = test_gpt_model_equivalence_cached.results[0]
        for other_name, other_output in test_gpt_model_equivalence_cached.results[1:]:
            assert torch.equal(base_output, other_output), (
                f"Mismatch between {base_name} and {other_name}"
            )


def test_context_overflow_bug():
    """
    ptr_current_pos がオーバーフローするバグを示すテスト。

    旧実装では:
    - context_length = 10（位置 0〜9 が利用可能）
    - 合計 15 トークン（入力 5 + 生成 10）を生成しようとする
    - 11 個目のトークン（位置 10）で pos_emb[10] にアクセスしようとしてクラッシュする
    """
    GPT_CONFIG_SMALL = {
        "vocab_size": 50257,
        "context_length": 10,  # きわめて短いコンテキスト
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": False,
        "kv_window_size": 20  # context_length より大きい値
    }

    torch.manual_seed(123)

    model = GPTModelKV2(GPT_CONFIG_SMALL).to(device)
    model.eval()

    # 入力 5 トークン
    input_tokens = torch.randint(0, 50257, (1, 5), device=device)

    generate_text_simple_cachedKV2(
        model=model,
        idx=input_tokens,
        max_new_tokens=10,  # 5 + 10 = 15 > 10 context_length
        context_size=GPT_CONFIG_SMALL["context_length"],
        use_cache=True
    )


def test_prefill_chunking_basic():
    """
    input_length が kv_window_size を超えるとき、prefill が入力を正しく分割することを確認するテスト。

    設定:
    - kv_window_size = 4
    - input_length = 10
    - [0:4]、[4:8]、[8:10] の 3 つのチャンクに分けて処理されるはず
    """
    config = {
        "vocab_size": 50257,
        "context_length": 20,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": False,
        "kv_window_size": 4  # 分割を強制するための小さなウィンドウ
    }

    torch.manual_seed(123)
    model = GPTModelKV2(config).to(device)
    model.eval()

    # 入力 10 トークン（kv_window_size の 4 より大きい）
    input_tokens = torch.randint(0, 50257, (1, 10), device=device)

    # 入力全体をチャンクに分けて処理できるはず
    token_ids = generate_text_simple_cachedKV2(
        model=model,
        idx=input_tokens,
        max_new_tokens=2,
        use_cache=True
    )

    # 入力 10 + 生成 2 = 合計 12 になるはず
    assert token_ids.shape[1] == 12, f"Expected 12 tokens, got {token_ids.shape[1]}"

    # 先頭 10 トークンは入力と一致するはず
    assert torch.equal(token_ids[:, :10], input_tokens), "Input tokens should be preserved"

def test_full_context_prompt_generates_last_token():
    """
    コンテキストウィンドウの最後の位置も使われることを確認するテスト。

    最終位置から予測されたトークンはモデルに戻されないため、
    コンテキストを埋め尽くすプロンプトでも新しいトークンを 1 つ生成でき、
    1 トークン短いプロンプトなら 2 つ生成できる。
    """
    config = {
        "vocab_size": 50,
        "context_length": 8,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
        "kv_window_size": 8
    }

    torch.manual_seed(123)
    model = GPTModelKV2(config).to(device)
    model.eval()

    for input_length, expected_new_tokens in [(8, 1), (7, 2)]:
        input_tokens = torch.randint(0, 50, (1, input_length), device=device)

        token_ids = generate_text_simple_cachedKV2(
            model=model,
            idx=input_tokens,
            max_new_tokens=5,
            use_cache=True
        )
        expected = generate_text_simple_cachedKV2(
            model=model,
            idx=input_tokens,
            max_new_tokens=expected_new_tokens,
            use_cache=False
        )

        assert token_ids.shape[1] == input_length + expected_new_tokens
        assert torch.equal(token_ids, expected)


def test_cached_generation_bfloat16():
    """
    事前に確保する KV キャッシュがモデルの dtype に従うことを確認するテスト。

    以前はキャッシュが既定の float32 で作られていたため、
    bfloat16 のモデルで生成するとアテンションの行列積で失敗していた。
    """
    config = {
        "vocab_size": 50,
        "context_length": 8,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
        "kv_window_size": 8
    }

    torch.manual_seed(123)
    model = GPTModelKV2(config).to(torch.bfloat16)
    model.eval()

    input_tokens = torch.randint(0, 50, (1, 4))

    token_ids = generate_text_simple_cachedKV2(
        model=model,
        idx=input_tokens,
        max_new_tokens=3,
        use_cache=True
    )

    assert token_ids.shape[1] == 7, f"Expected 7 tokens, got {token_ids.shape[1]}"

    for block in model.trf_blocks:
        assert block.att.cache_k.dtype == torch.bfloat16
        assert block.att.cache_v.dtype == torch.bfloat16
