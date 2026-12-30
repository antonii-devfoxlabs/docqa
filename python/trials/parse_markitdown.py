# /// script
# requires-python = ">=3.14"
# dependencies = ["markitdown[docx,pdf]==0.1.10"]
# ///
"""Read files with MarkItDown and save what it makes of them as Markdown,
in evals/parsers/markitdown/. It takes a PDF's text layer and runs no
model."""

import sys
from pathlib import Path

from markitdown import MarkItDown

SAVED = Path(__file__).parents[2] / "evals" / "parsers" / "markitdown"


def main() -> None:
    SAVED.mkdir(parents=True, exist_ok=True)
    reader = MarkItDown()
    for name in sys.argv[1:]:
        text = reader.convert_local(name).markdown
        path = SAVED / (Path(name).name + ".md")
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"saved {path.name}: {len(text):,} characters", flush=True)


if __name__ == "__main__":
    main()
