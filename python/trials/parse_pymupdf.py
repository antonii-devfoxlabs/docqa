# /// script
# requires-python = ">=3.14"
# dependencies = ["pymupdf4llm==2.3"]
# ///
"""Read files with PyMuPDF and save what it makes of them as Markdown, in
evals/parsers/pymupdf/. A small model on this computer looks at the page's
layout, and Tesseract reads scans.

PyMuPDF is under the AGPL or a paid licence: that is why it stays in a
script of its own and DocQA does not import it."""

import sys
from pathlib import Path

import pymupdf4llm

SAVED = Path(__file__).parents[2] / "evals" / "parsers" / "pymupdf"


def main() -> None:
    SAVED.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        text = pymupdf4llm.to_markdown(name)
        path = SAVED / (Path(name).name + ".md")
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"saved {path.name}: {len(text):,} characters", flush=True)


if __name__ == "__main__":
    main()
