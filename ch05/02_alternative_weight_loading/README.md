# 事前学習済みの重みを読み込む代替手法

このフォルダーには、OpenAI から重みを取得できなくなった場合のための代替の重み読み込み戦略が含まれています。

- [weight-loading-pytorch.ipynb](weight-loading-pytorch.ipynb): （推奨）元の TensorFlow の重みを変換して作成した PyTorch の state dict から重みを読み込むコードが含まれています

- [weight-loading-hf-transformers.ipynb](weight-loading-hf-transformers.ipynb): `transformers` ライブラリーを使って Hugging Face Model Hub から重みを読み込むコードが含まれています

- [weight-loading-hf-safetensors.ipynb](weight-loading-hf-safetensors.ipynb): `safetensors` ライブラリーを使って Hugging Face Model Hub から直接重みを読み込むコードが含まれています（Hugging Face の Transformer モデルのインスタンス化を省略します）
