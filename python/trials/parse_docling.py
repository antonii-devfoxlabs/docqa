# /// script
# requires-python = ">=3.14"
# dependencies = ["docling==2.159.2", "onnxruntime==1.32.0"]
# ///
"""Read files with Docling and save what it makes of them as Markdown, in
evals/parsers/docling/. Models on this computer look at the page's layout,
its tables and its scans: the first run downloads about
0.5 GB of models.

--pictures also keeps the words inside pictures, in
evals/parsers/docling-pictures/. Without it, Docling leaves
<!-- image --> in their place."""

import sys
from pathlib import Path

from docling.document_converter import DocumentConverter

SAVED = Path(__file__).parents[2] / "evals" / "parsers"


def main() -> None:
    names = [name for name in sys.argv[1:] if name != "--pictures"]
    pictures = "--pictures" in sys.argv
    folder = SAVED / ("docling-pictures" if pictures else "docling")
    folder.mkdir(parents=True, exist_ok=True)
    reader = DocumentConverter()
    for name in names:
        document = reader.convert(name).document
        text = document.export_to_markdown(traverse_pictures=pictures)
        path = folder / (Path(name).name + ".md")
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"saved {path.name}: {len(text):,} characters", flush=True)


if __name__ == "__main__":
    main()
