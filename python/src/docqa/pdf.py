import io
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pdfplumber
from pdfplumber.page import Page

# A word as pdfplumber gives it: its text, its size, and where it stands
# (x0 and x1 for its left and right edges, top for its distance from the
# top of the page).
Word = dict[str, Any]
Line = list[Word]


def page_lines(page: Page) -> list[Line]:
    """The page's words in lines, top to bottom, each left to right."""
    rows: dict[int, Line] = {}
    for word in page.extract_words(extra_attrs=["size"]):
        rows.setdefault(round(word["top"]), []).append(word)
    lines = []
    for top in sorted(rows):
        lines.append(sorted(rows[top], key=lambda word: word["x0"]))
    return lines


def crosses(line: Line, middle: float) -> bool:
    """True when a word of the line stands over the middle of the page."""
    return any(word["x0"] < middle < word["x1"] for word in line)


def reading_order(lines: list[Line], middle: float) -> list[Line]:
    """The lines as a person reads them: in two columns, left one first."""
    crossing = 0  # lines with a word over the middle
    split = 0  # lines with words left and right of it, none over it
    for line in lines:
        if crosses(line, middle):
            crossing += 1
        elif line[0]["x0"] < middle < line[-1]["x1"]:
            split += 1
    if split <= crossing:
        return lines  # one column: top to bottom is reading order
    ordered: list[Line] = []
    left: list[Line] = []
    right: list[Line] = []
    for line in lines:
        if crosses(line, middle):
            # A line across both columns, such as a title, ends the
            # columns above it.
            ordered += left + right + [line]
            left, right = [], []
            continue
        left_words = [word for word in line if word["x1"] <= middle]
        right_words = [word for word in line if word["x0"] >= middle]
        if left_words:
            left.append(left_words)
        if right_words:
            right.append(right_words)
    return ordered + left + right


def ocr_lines(page: Page) -> list[Line]:
    """Read a scanned page with Tesseract, an OCR program, line by line."""
    image = page.to_image(resolution=300).original
    png = io.BytesIO()
    image.save(png, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout"],
        input=png.getvalue(),
        capture_output=True,
        check=True,
    )
    lines = []
    for text in result.stdout.decode("utf-8").splitlines():
        if text.strip():
            # OCR gives no font size: size 0 is never a heading.
            lines.append([{"text": text.strip(), "size": 0.0}])
    return lines


def line_size(line: Line) -> float:
    """The size of a line's biggest letters, in points."""
    size: float = max(word["size"] for word in line)
    return round(size, 1)


def mark_headings(lines: list[Line]) -> list[str]:
    """Each line as text; a line bigger than the body text gets #s."""
    if not lines:
        return []
    sizes = Counter(round(word["size"], 1) for line in lines for word in line)
    body = sizes.most_common(1)[0][0]  # the size most words have
    bigger = {line_size(line) for line in lines if line_size(line) > body}
    levels = sorted(bigger, reverse=True)  # the biggest is #, then ##
    marked = []
    for line in lines:
        text = " ".join(word["text"] for word in line)
        size = line_size(line)
        if size > body:
            hashes = "#" * min(levels.index(size) + 1, 6)
            marked.append(f"{hashes} {text}")
        else:
            marked.append(text)
    return marked


def is_scan(page: Page) -> bool:
    """True for a page with pictures and no text layer."""
    return not page.extract_words() and bool(page.images)


def needs_ocr(path: Path) -> bool:
    """True when any page of the PDF is a scan."""
    with pdfplumber.open(path) as pdf:
        return any(is_scan(page) for page in pdf.pages)


def pdf_to_markdown(path: Path) -> str:
    """A PDF's text as Markdown: reading order, headings found by size."""
    lines: list[Line] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            if is_scan(page):
                lines += ocr_lines(page)
            else:
                lines += reading_order(page_lines(page), page.width / 2)
    return "\n".join(mark_headings(lines)) + "\n"
