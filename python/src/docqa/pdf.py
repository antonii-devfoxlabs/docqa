import io
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.table import Table

# A word as pdfplumber gives it: its text, its size, and where it stands
# (x0 and x1 for its left and right edges, top for its distance from the
# top of the page).
Word = dict[str, Any]
Line = list[Word]

# How many lines at the top and at the bottom of a page can be a header
# or a footer.
EDGE = 2


def page_lines(page: Page) -> list[Line]:
    """The page's lines, top to bottom: its words, tables and pictures."""
    tables = page.find_tables()
    rest: Page = page
    for table in tables:
        rest = rest.outside_bbox(table.bbox)  # a table's words go in once
    rows: dict[int, Line] = {}
    for word in rest.extract_words(extra_attrs=["size"]):
        rows.setdefault(round(word["top"]), []).append(word)
    lines = []
    for top in rows:
        lines.append(sorted(rows[top], key=lambda word: word["x0"]))
    for table in tables:
        lines += table_lines(table)
    lines += picture_lines(page)
    return sorted(lines, key=lambda line: line[0]["top"])


def placed(text: str, box: tuple[float, float, float, float]) -> Line:
    """A line that stands for a table row or a picture, at the box's top."""
    x0, top, x1, _ = box
    # Size 0: such a line is never a heading.
    return [{"text": text, "size": 0.0, "x0": x0, "x1": x1, "top": top}]


def table_lines(table: Table) -> list[Line]:
    """A table as lines, one Markdown row each: | cell | cell |."""
    lines = []
    for cells in table.extract():
        texts = [" ".join((cell or "").split()) for cell in cells]
        lines.append(placed("| " + " | ".join(texts) + " |", table.bbox))
    return lines


def picture_lines(page: Page) -> list[Line]:
    """Each picture that holds words, as one line in its place."""
    lines = []
    for picture in page.images:
        box = (
            picture["x0"],
            picture["top"],
            picture["x1"],
            picture["bottom"],
        )
        if shutil.which("tesseract") is None:
            text = "[Picture: not read, Tesseract is not installed]"
        else:
            words = [line[0]["text"] for line in ocr_lines(page.crop(box))]
            if not words:
                continue  # a photo or a drawing, with no words in it
            text = "[Picture: " + " / ".join(words) + "]"
        lines.append(placed(text, box))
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
    # Table rows, pictures and OCR lines have size 0: they get no vote.
    sizes = Counter(
        round(word["size"], 1)
        for line in lines
        for word in line
        if word["size"]
    )
    body = 0.0  # only OCR lines: no line is bigger, none is a heading
    if sizes:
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


def text_of(line: Line) -> str:
    """The line's words, joined by spaces."""
    return " ".join(word["text"] for word in line)


def shape(text: str) -> str:
    """The text with every number as #: "Page 2 of 3" is "Page # of #"."""
    return re.sub(r"\d+", "#", text)


def repeated_edges(pages: list[list[Line]]) -> set[str]:
    """The shapes of lines at the edges of more than half of the pages."""
    counts: Counter[str] = Counter()
    for lines in pages:
        edges = lines[:EDGE] + lines[-EDGE:]
        # A set, so a shape counts once per page. Table rows are left
        # out: a long table repeats its header row on every page.
        counts.update(
            {
                shape(text_of(line))
                for line in edges
                if not text_of(line).startswith("|")
            }
        )
    repeated = set()
    for text, pages_with_it in counts.items():
        if pages_with_it > 1 and pages_with_it > len(pages) / 2:
            repeated.add(text)
    return repeated


def without_repeats(lines: list[Line], repeated: set[str]) -> list[Line]:
    """A page's lines without the header and footer lines at its edges."""
    kept = []
    for number, line in enumerate(lines):
        at_edge = number < EDGE or number >= len(lines) - EDGE
        if at_edge and shape(text_of(line)) in repeated:
            continue
        kept.append(line)
    return kept


def pdf_to_markdown(path: Path) -> str:
    """A PDF's text as Markdown: reading order, headings found by size."""
    pages: list[list[Line]] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            if is_scan(page):
                pages.append(ocr_lines(page))
            else:
                pages.append(reading_order(page_lines(page), page.width / 2))
    repeated = repeated_edges(pages)
    lines: list[Line] = []
    for lines_on_page in pages:
        lines += without_repeats(lines_on_page, repeated)
    return "\n".join(mark_headings(lines)) + "\n"


def pdf_fields(path: Path) -> dict[str, str]:
    """The PDF's author field, when it has one.

    Its CreationDate and ModDate say when the file was made or saved,
    which is not when its text last changed, so DocQA leaves them out.
    """
    with pdfplumber.open(path) as pdf:
        author = pdf.metadata.get("Author")
    if isinstance(author, str) and author.strip():
        return {"author": author.strip()}
    return {}
