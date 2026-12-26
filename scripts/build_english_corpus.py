"""Fetch public-domain English prose for pretraining the tiny GPT.

Source: the Project Gutenberg selection in the NLTK data repository
(https://github.com/nltk/nltk_data, ``gutenberg.zip``). The books are old enough to be in the
public domain in the United States and the Gutenberg licence header was removed by NLTK.
The download is checksummed, cached under ``.cache/english`` and never committed.

Prose only: no verse, no Bible, no plays, so the model learns sentences rather than line breaks.
``carroll-alice`` is kept apart as the English validation text.

Usage: python scripts/build_english_corpus.py [--cache .cache/english]
"""

from __future__ import annotations

import argparse
import hashlib
import re
import urllib.request
import zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
SHA256 = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
TRAIN_BOOKS = (
    "austen-emma",
    "austen-persuasion",
    "austen-sense",
    "melville-moby_dick",
    "chesterton-ball",
    "chesterton-brown",
    "chesterton-thursday",
    "edgeworth-parents",
    "bryant-stories",
    "burgess-busterbrown",
)
VALIDATION_BOOK = "carroll-alice"


def clean(raw: str) -> str:
    """Join hard-wrapped lines into paragraphs and keep printable ASCII only."""

    text = raw.replace("\r", "")
    text = text.replace("_", "")
    for old, new in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(old, new)
    paragraphs = re.split(r"\n\s*\n", text)
    joined = [re.sub(r"\s+", " ", p).strip() for p in paragraphs]
    out = "\n\n".join(p for p in joined if p)
    return "".join(ch for ch in out if ch == "\n" or 32 <= ord(ch) < 127) + "\n"


def fetch(cache: Path) -> tuple[str, str, str]:
    """Return ``(train_text, validation_text, archive_sha256)``."""

    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "gutenberg.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:  # noqa: S310
            archive.write_bytes(response.read())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"unexpected checksum {digest}; delete {archive} and retry")

    def book(name: str) -> str:
        with zipfile.ZipFile(archive) as z:
            return clean(z.read(f"gutenberg/{name}.txt").decode("utf-8", errors="replace"))

    train = "\n\n".join(book(n) for n in TRAIN_BOOKS)
    return train, book(VALIDATION_BOOK), digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/english"))
    args = parser.parse_args()
    train, validation, digest = fetch(args.cache)
    print(f"archive sha256 {digest}")
    print(f"train {len(train):,} chars, validation {len(validation):,} chars")


if __name__ == "__main__":
    main()
