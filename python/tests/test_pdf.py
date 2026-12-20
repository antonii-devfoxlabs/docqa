import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from docqa import pdf
from docqa.ingest import Metadata, split_passages
from docqa.pdf import (
    Line,
    mark_headings,
    needs_ocr,
    pdf_to_markdown,
    repeated_edges,
    shape,
    without_repeats,
)

META = Metadata("A page", "", "", "public")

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
    headings = [p.heading for p in split_passages("policy.pdf", text, META)]
    assert headings[:3] == [
        "Returns policy",
        "At a glance",
        "Unused items",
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


def test_a_table_comes_out_as_rows_with_cells_apart() -> None:
    lines = pdf_to_markdown(SAMPLES / "returns-policy.pdf").splitlines()
    start = lines.index("## At a glance")
    assert lines[start + 1 : start + 6] == [
        "| Item | Return within | Postage paid by |",
        "| Unused item | 60 days | You |",
        "| Sale item | 30 days | You |",
        "| Broken item | Report in 14 days | The shop |",
        "## Unused items",
    ]


def test_a_tables_words_are_not_kept_twice() -> None:
    text = pdf_to_markdown(SAMPLES / "returns-policy.pdf")
    assert "Broken item Report in 14 days The shop" not in text
    assert text.count("Report in 14 days") == 1


def test_an_empty_or_merged_cell_is_an_empty_cell() -> None:
    class FakeTable:
        bbox = (10.0, 20.0, 200.0, 60.0)

        def extract(self) -> list[list[str | None]]:
            return [["Item", "Postage\npaid by"], ["Gift card", None]]

    lines = pdf.table_lines(FakeTable())  # type: ignore[arg-type]
    assert texts(lines) == [
        "| Item | Postage paid by |",
        "| Gift card |  |",
    ]
    assert all(line[0]["size"] == 0 for line in lines)


def test_rows_and_pictures_get_no_vote_on_the_body_size() -> None:
    title = [word("Prices", 0, 60, 18)]
    sentence = [word("Prices", 0, 30), word("before", 32, 60)]
    rows = [
        pdf.placed(f"| Mug {n} | 4.10 |", (0, n, 99, n)) for n in range(40)
    ]
    marked = mark_headings([title, sentence, *rows])
    assert [text for text in marked if text.startswith("#")] == ["# Prices"]


def test_a_picture_with_words_becomes_one_line_in_its_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_tesseract(*args: Any, **kwargs: Any) -> Any:
        crop = kwargs["input"]
        assert crop.startswith(b"\x89PNG")
        # The label is wider than it is tall; the drawing is not.
        width = int.from_bytes(crop[16:20], "big")
        height = int.from_bytes(crop[20:24], "big")
        output = (
            b"LED BULBS ONLY\nMAX 10 W\n" if width > height * 1.8 else b""
        )
        return subprocess.CompletedProcess(args[0], 0, output, b"")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(subprocess, "run", fake_tesseract)
    lines = pdf_to_markdown(SAMPLES / "lamp-shades-sheet.pdf").splitlines()
    picture = "[Picture: LED BULBS ONLY / MAX 10 W]"
    assert lines.index(picture) == lines.index("## Colours") - 1
    assert sum(line.startswith("[Picture") for line in lines) == 1


def test_a_picture_without_tesseract_is_named_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    text = pdf_to_markdown(SAMPLES / "lamp-shades-sheet.pdf")
    marker = "[Picture: not read, Tesseract is not installed]"
    assert text.splitlines().count(marker) == 2


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract is not installed"
)
def test_tesseract_reads_the_label_on_the_lamp_shades_sheet() -> None:
    lines = pdf_to_markdown(SAMPLES / "lamp-shades-sheet.pdf").splitlines()
    assert any(line.startswith("[Picture:") for line in lines)
    assert any("MAX 10 W" in line for line in lines)
    assert "A medium linen shade in sage green." in lines


def lines_of(*texts: str) -> list[Line]:
    return [[word(text, 0, 100)] for text in texts]


def test_a_number_becomes_a_hash() -> None:
    assert shape("Page 9 of 12") == "Page # of #"
    assert shape("Page 10 of 12") == "Page # of #"


def test_lines_at_the_edges_of_most_pages_repeat() -> None:
    pages = [
        lines_of("# Returns", "Intro.", "Text.", "Page 1 of 3"),
        lines_of("The shop", "## Sale items", "Text.", "Page 2 of 3"),
        lines_of("The shop", "## Refunds", "Text.", "Page 3 of 3"),
    ]
    assert repeated_edges(pages) == {"The shop", "Page # of #", "Text."}


def test_one_page_has_no_repeats() -> None:
    assert repeated_edges([lines_of("The shop", "Text.", "Page 1")]) == set()


def test_a_table_row_is_never_a_header() -> None:
    row = "| Item | Return within |"
    pages = [lines_of(row, "Text one."), lines_of(row, "Text two.")]
    assert repeated_edges(pages) == set()


def test_a_repeat_is_removed_only_at_the_edges() -> None:
    lines = lines_of("The shop", "Intro.", "The shop", "More.", "Page 1")
    kept = without_repeats(lines, {"The shop", "Page #"})
    assert texts(kept) == ["Intro.", "The shop", "More."]


def test_the_policy_pdf_has_no_page_headers_or_numbers() -> None:
    text = pdf_to_markdown(SAMPLES / "returns-policy.pdf")
    assert "The shop - Returns policy" not in text
    assert "Page 1 of 3" not in text
    # The sentence that ran over a page break is whole again.
    assert "because it was\nbadly packed" in text
