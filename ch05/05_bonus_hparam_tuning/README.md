# 事前学習のためのハイパーパラメーターの最適化

[hparam_search.py](hparam_search.py) スクリプトは、[付録 D: 学習ループに役立つ機能を追加する](../../appendix-D/01_main-chapter-code/appendix-D.ipynb) の拡張された学習関数に基づいており、グリッドサーチ（grid search）によって最適なハイパーパラメーターを探索するように設計されています。

>[!NOTE]
このスクリプトは実行に長い時間がかかります。ファイル冒頭の `HPARAM_GRID` 辞書で試すハイパーパラメーター構成の数を減らすとよいでしょう。
