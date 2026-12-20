import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from docqa import pdf
from docqa.ingest import split_passages
from docqa.pdf import Line, mark_headings, needs_ocr, pdf_to_markdown

SAMPLES = Path(__file__).parents[2] / "samples"


def word(text: str, x0: float, x1: float, size: float = 10.0) -> Any:
    return {"text": text, "x0": x0, "x1": x1, "size": size}


def texts(lines: list[Line]) -> list[str]:
    return [" ".join(item["text"] for item in line) for line in lines]


def test_a_bigger_line_becomes_a_heading() -> None:
    lines = [
        [word("Gift", 0, 20, 18), word("cards", 22, 50, 18)],
        [word("Three", 0, 30), word("years.", 32, 60)],
        [word("Lost", 0, 20, 13), word("codes", 22, 50, 13)],
        [word("Write", 0, 30), word("to", 32, 40), word("us.", 42, 60)],
    ]
    assert mark_headings(lines) == [
        "# Gift cards",
        "Three years.",
        "## Lost codes",
        "Write to us.",
    ]


def test_smaller_lines_stay_text() -> None:
    lines = [
        [word("Page", 0, 20, 9), word("1", 22, 26, 9)],
        [word("Three", 0, 30), word("years", 32, 60), word("long.", 62, 90)],
    ]
    assert mark_headings(lines) == ["Page 1", "Three years long."]


def test_no_lines_no_text() -> None:
    assert mark_headings([]) == []


def test_one_column_keeps_its_order() -> None:
    lines = [
        [word("Item", 10, 40), word("Return", 120, 160)],
        [word("A", 10, 20), word("long", 22, 120), word("line", 122, 150)],
        [word("Another", 10, 70), word("long", 90, 130)],
    ]
    assert pdf.reading_order(lines, 100) == lines


def test_two_columns_are_read_left_column_first() -> None:
    lines = [
        [word("Title", 10, 150, 18)],
        [word("Left", 10, 40), word("one", 42, 60), word("Right", 110, 150)],
        [word("Left", 10, 40), word("two", 42, 60), word("more", 110, 150)],
        [word("Left", 10, 40), word("three", 42, 70), word("end", 110, 130)],
        [word("Footer", 60, 140, 9)],
    ]
    assert texts(pdf.reading_order(lines, 100)) == [
        "Title",
        "Left one",
        "Left two",
        "Left three",
        "Right",
        "more",
        "end",
        "Footer",
    ]


def test_the_returns_policy_pdf_keeps_its_headings() -> None:
    text = pdf_to_markdown(SAMPLES / "returns-policy.pdf")
    headings = [p.heading for p in split_passages("policy.pdf", text)]
    assert headings[:5] == [
        "",
        "Returns policy",
        "At a glance",
        "Unused items",
        "Broken items",
    ]
    assert "## Questions about a return" in text.splitlines()


def test_the_leaflet_is_read_column_by_column() -> None:
    text = pdf_to_markdown(SAMPLES / "harbour-leaflet.pdf")
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings == [
        "# Harbour teapots: care and use",
        "## Before the first pot",
        "## Brewing",
        "## Cleaning",
        "## Never on the stove",
    ]
    assert "warm water" not in text
    assert "in warm\nwater." in text


def test_only_the_scan_needs_ocr() -> None:
    assert needs_ocr(SAMPLES / "kilnworth-letter.pdf")
    assert not needs_ocr(SAMPLES / "returns-policy.pdf")


def test_ocr_text_is_kept_as_lines_never_headings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_tesseract(*args: Any, **kwargs: Any) -> Any:
        assert args[0] == ["tesseract", "stdin", "stdout"]
        assert kwargs["input"].startswith(b"\x89PNG")
        output = b"Kilnworth Ceramics Ltd\n\nSmall orders\n"
        return subprocess.CompletedProcess(args[0], 0, output, b"")

    monkeypatch.setattr(subprocess, "run", fake_tesseract)
    text = pdf_to_markdown(SAMPLES / "kilnworth-letter.pdf")
    assert text == "Kilnworth Ceramics Ltd\nSmall orders\n"


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract is not installed"
)
def test_tesseract_reads_the_scanned_letter() -> None:
    text = pdf_to_markdown(SAMPLES / "kilnworth-letter.pdf")
    assert "Deliveries over the holidays" in text.splitlines()
    assert "9.50 euros" in text
