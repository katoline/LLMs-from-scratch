# Gemma 4

このディレクトリには、Gemma 3 の参照ノートブックをもとに作成し、Dense な `google/gemma-4-E2B` および `google/gemma-4-E4B` のチェックポイントに合わせて調整した、テキスト専用のスタンドアロン Gemma 4 ノートブックが含まれています。

- [standalone-gemma4.ipynb](./standalone-gemma4.ipynb): Gemma 4 の Dense アーキテクチャー（architecture）を純粋な PyTorch で実装し、`CHOOSE_MODEL` で E2B と E4B の参照設定を切り替えます。
