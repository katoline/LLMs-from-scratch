#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "html5lib>=1.1",
#   "nbconvert>=7.16",
#   "nbformat>=5.10",
#   "pytest>=9.1.1,<10",
# ]
# ///
"""最新の pytest コレクション API を使って、ローカルの Markdown とノートブックのリンクをチェックする。"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import html5lib
import nbformat
import pytest
from nbconvert.filters import markdown2html


SUPPORTED_EXTENSIONS = {".ipynb", ".md"}


@dataclass(frozen=True)
class Link:
    """リンクと、pytest の出力で使うラベル。"""

    label: str
    target: str


class BrokenLinkError(Exception):
    """リンクチェックが失敗した理由を表す。"""

    def __init__(self, target: str, reason: str) -> None:
        super().__init__(reason)
        self.target = target
        self.reason = reason


def links_from_html(label: str, html: str) -> Iterator[Link]:
    """レンダリングされた HTML からローカルの相対リンクを抽出する。"""
    parsed = html5lib.parse(html, namespaceHTMLElements=False)
    attributes = {"a": "href", "iframe": "src", "img": "src"}

    for element in parsed.iter():
        attribute = attributes.get(element.tag)
        if attribute is None:
            continue

        target = element.get(attribute)
        if not target or target.startswith("#"):
            continue

        parsed_target = urlsplit(target)
        if parsed_target.scheme or parsed_target.netloc:
            continue

        yield Link(
            label=f"{label} <{element.tag} {attribute}={target}>",
            target=target,
        )


def links_from_file(path: Path) -> Iterator[Link]:
    """Markdown ファイルまたは Markdown のノートブックセルからローカルリンクを抽出する。"""
    if path.suffix.lower() == ".md":
        yield from links_from_html(str(path), markdown2html(path.read_text(encoding="utf-8")))
        return

    notebook = nbformat.read(path, as_version=4)
    for cell_number, cell in enumerate(notebook.cells):
        if cell.cell_type != "markdown":
            continue
        yield from links_from_html(f"Cell {cell_number}", markdown2html(cell.source))


def is_ignored(target: str, patterns: list[str]) -> bool:
    """設定されたいずれかの正規表現がターゲットにマッチするかを返す。"""
    return any(re.match(pattern, target) for pattern in patterns)


def local_link_error(source: Path, target: str) -> str | None:
    """相対ターゲットが見つからない場合はエラーを返し、それ以外は ``None`` を返す。"""
    parsed = urlsplit(target)
    target_path = unquote(parsed.path)

    if not target_path:
        return None
    if target_path.startswith("/"):
        return "absolute path link"

    candidate = source.parent / target_path
    if candidate.exists():
        return None

    if candidate.suffix == ".html":
        for extension in SUPPORTED_EXTENSIONS:
            if candidate.with_suffix(extension).exists():
                return None

    return f"No such file: {candidate}"


def pytest_addoption(parser: pytest.Parser) -> None:
    """リンクチェッカーのオプションを登録する。"""
    group = parser.getgroup("link checker")
    group.addoption("--check-links", action="store_true", help="Check local links for validity")
    group.addoption(
        "--check-links-ignore",
        action="append",
        default=[],
        metavar="REGEX",
        help="Ignore targets matching this regular expression; may be repeated",
    )


def pytest_collect_file(file_path: Path, parent: pytest.Collector) -> LinkFile | None:
    """リンクチェックが有効な場合に、サポートされるドキュメントファイルを収集する。"""
    if not parent.config.getoption("check_links"):
        return None
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None

    return LinkFile.from_parent(parent, path=file_path)


class LinkFile(pytest.File):
    """ドキュメントファイル内のローカルリンクごとに 1 つの pytest アイテムを収集する。"""

    def collect(self) -> Iterator[LinkItem]:
        patterns = self.config.getoption("check_links_ignore")
        for link in links_from_file(self.path):
            if is_ignored(link.target, patterns):
                continue
            yield LinkItem.from_parent(self, name=link.label, target=link.target)


class LinkItem(pytest.Item):
    """1 つのローカルリンクを検証する。"""

    def __init__(self, *, target: str, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.target = target

    def runtest(self) -> None:
        error = local_link_error(self.path, self.target)
        if error is not None:
            raise BrokenLinkError(self.target, error)

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException]) -> str:
        """リンクの失敗を簡潔に報告する。"""
        if isinstance(excinfo.value, BrokenLinkError):
            return f"{excinfo.value.target}: {excinfo.value.reason}"
        return super().repr_failure(excinfo)

    def reportinfo(self) -> tuple[Path, int | None, str]:
        """失敗を元のドキュメントファイルに関連付ける。"""
        return self.path, None, self.target


def main(arguments: list[str] | None = None) -> int:
    """このドキュメントコレクターだけを有効にして pytest を実行する。"""
    args = sys.argv[1:] if arguments is None else arguments
    return pytest.main(
        ["--check-links", "-p", "no:python", *args],
        plugins=[sys.modules[__name__]],
    )


if __name__ == "__main__":
    raise SystemExit(main())
