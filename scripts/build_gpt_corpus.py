"""Build the tiny-GPT training text from Atlas's published articles only.

Reads the public ``writing/manifest.json`` and each listed article's
``<article class="prose">`` body from a checkout of atlas-systems, strips
markup, and writes ``data/corpus.txt``. Nothing private is read: only files
that are already published on atlas-systems.uk.

Usage: python scripts/build_gpt_corpus.py PATH_TO_ATLAS_SYSTEMS_CHECKOUT
"""

from __future__ import annotations

import json
import re
import sys
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

SKIP_TAGS = {"script", "style", "svg", "pre", "code", "figure", "nav", "button"}
BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "li", "blockquote", "tr", "div", "section"}


class _ArticleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_article = False
        self.depth = 0
        self.skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "article" and ("class", "prose") in attrs:
            self.in_article = True
            return
        if not self.in_article:
            return
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "article" and self.in_article:
            self.in_article = False
        elif self.in_article and tag in SKIP_TAGS and self.skip:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if self.in_article and not self.skip:
            self.parts.append(data)


def article_text(html: str) -> str:
    parser = _ArticleText()
    parser.feed(html)
    text = unescape("".join(parser.parts))
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", " - ")
        .replace("\u00a0", " ")
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*", "\n\n", text)
    return text.strip()


def main() -> None:
    site = Path(sys.argv[1])
    manifest = json.loads((site / "writing" / "manifest.json").read_text(encoding="utf-8"))
    pieces = []
    for entry in sorted(manifest, key=lambda e: e["date"]):
        html = (site / "writing" / entry["slug"] / "index.html").read_text(encoding="utf-8")
        text = article_text(html)
        pieces.append(text)
        print(f"{entry['slug']}: {len(text)} chars")
    corpus = "\n\n\n".join(pieces) + "\n"
    corpus = "".join(ch for ch in corpus if ch == "\n" or 32 <= ord(ch) < 127)
    out = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    out.write_text(corpus, encoding="utf-8")
    print(f"wrote {out} ({len(corpus)} chars, {len(set(corpus))} distinct)")


if __name__ == "__main__":
    main()
