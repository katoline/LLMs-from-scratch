# Source: https://github.com/openai/gpt-2/blob/master/src/encoder.py
# License:
# Modified MIT License

# ソフトウェア著作権 (c) 2019 OpenAI

# 当社は、GPT-2 を使って作成されたコンテンツの所有権を主張しません。したがって、そのコンテンツはお客様の自由に扱っていただけます。
# 私たちがお願いしているのは、GPT-2 を責任を持って使用し、作成したコンテンツが GPT-2 によるものであることを明確に示すことだけです。

# 本ソフトウェアおよび関連するドキュメントファイル（「本ソフトウェア」）のコピーを入手するあらゆる人に対し、
# 無償で、本ソフトウェアを制限なく扱うことを許可します。これには、本ソフトウェアを使用、コピー、改変、統合、公開、
# 配布、サブライセンス、および/または販売する権利、ならびに本ソフトウェアを提供された人に同様の権利を付与する権利が含まれますが、
# 以下の条件を満たす場合に限ります:

# 上記の著作権表示および本許可表示は、
# 本ソフトウェアのすべてのコピーまたは実質的な部分に含めるものとします。
# ただし、本ソフトウェアを使用して作成されたコンテンツには、
# 上記の著作権表示および本許可表示を含める必要はありません。

# 本ソフトウェアは「現状のまま」提供され、明示または黙示を問わず、商品性、特定目的への適合性、および権利侵害がないことを含む
# いかなる種類の保証も行いません。いかなる場合も、著作者または著作権者は、
# 契約、不法行為、またはその他の行為を問わず、本ソフトウェアまたは本ソフトウェアの使用、
# あるいはその他の取引に起因または関連して生じるいかなる請求、損害、その他の責任についても、
# 責任を負いません。

import os
import json
import regex as re
import requests
from tqdm import tqdm
from functools import lru_cache


@lru_cache()
def bytes_to_unicode():
    """
    UTF-8 のバイト値と、それに対応する Unicode 文字列のリストを返します。
    可逆なバイトペアエンコーディング（BPE）の処理は Unicode 文字列上で動作します。
    そのため、未知トークン（UNK）を避けようとすると、語彙（vocab）に大量の Unicode 文字が必要になります。
    100 億トークン規模のデータセットでは、十分なカバー率を得るために約 5,000 文字が必要になります。
    これは、一般的な 32K 程度の BPE 語彙の中では大きな割合です。
    これを避けるため、UTF-8 のバイト値と Unicode 文字列の間の対応表を用意します。
    また、BPE の処理が失敗する空白文字や制御文字へのマッピングも避けられます。
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """
    単語内のシンボルペアの集合を返します。
    単語はシンボルのタプルとして表されます（各シンボルは可変長の文字列です）。
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


class Encoder:
    def __init__(self, encoder, bpe_merges, errors="replace"):
        self.encoder = encoder
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.errors = errors  # デコード時のエラー処理方法
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.cache = {}

        # 短縮形が大文字になっている場合でも BPE のマージが行われるよう、re.IGNORECASE を追加すべきだった
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        pairs = get_pairs(word)

        if not pairs:
            return token

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = " ".join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_tokens = []
        for token in re.findall(self.pat, text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def decode(self, tokens):
        text = "".join([self.decoder[token] for token in tokens])
        text = bytearray([self.byte_decoder[c] for c in text]).decode("utf-8", errors=self.errors)
        return text


def get_encoder(model_name, models_dir):
    with open(os.path.join(models_dir, model_name, "encoder.json"), "r") as f:
        encoder = json.load(f)
    with open(os.path.join(models_dir, model_name, "vocab.bpe"), "r", encoding="utf-8") as f:
        bpe_data = f.read()
    bpe_merges = [tuple(merge_str.split()) for merge_str in bpe_data.split("\n")[1:-1]]
    return Encoder(encoder=encoder, bpe_merges=bpe_merges)


def download_vocab():
    # 改変したコード:
    subdir = "gpt2_model"
    if not os.path.exists(subdir):
        os.makedirs(subdir)
    subdir = subdir.replace("\\", "/")  # Windows で必要

    for filename in ["encoder.json", "vocab.bpe"]:
        r = requests.get("https://openaipublic.blob.core.windows.net/gpt-2/models/117M/" + filename, stream=True)

        with open(os.path.join(subdir, filename), "wb") as f:
            file_size = int(r.headers["content-length"])
            chunk_size = 1000
            with tqdm(ncols=100, desc="Fetching " + filename, total=file_size, unit_scale=True) as pbar:
                # イーサネットのパケットサイズは約 1500 バイトなので、chunk_size は 1k にしている
                for chunk in r.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    pbar.update(chunk_size)
