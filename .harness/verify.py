"""翻訳作業後の検証として、全 Python ファイルの構文と全ノートブックの JSON を確認する。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", ".ipynb_checkpoints"}


def iter_files(pattern: str):
    """リポジトリ内の対象ファイルを、除外ディレクトリを飛ばして返す。"""
    for path in sorted(ROOT.rglob(pattern)):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        yield path


def check_python_files() -> list[str]:
    """全 .py ファイルをコンパイルして構文エラーを集める。"""
    errors = []
    for path in iter_files("*.py"):
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"{path.relative_to(ROOT)}: {exc}")
    return errors


def check_notebooks() -> list[str]:
    """全 .ipynb ファイルを JSON として読み込み、破損を集める。"""
    errors = []
    for path in iter_files("*.ipynb"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            errors.append(f"{path.relative_to(ROOT)}: {exc}")
    return errors


def main() -> int:
    errors = check_python_files() + check_notebooks()
    if errors:
        print("\n".join(errors))
        return 1
    print("Python の構文チェックとノートブックの JSON チェックに成功しました")
    return 0


if __name__ == "__main__":
    sys.exit(main())
