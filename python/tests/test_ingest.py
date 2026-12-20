import shutil
from pathlib import Path

import pytest

from docqa.ingest import (
    Metadata,
    Passage,
    load_passages,
    passage_key,
    skipped_files,
    split_passages,
    without_duplicates,
)

DOCUMENTS = Path(__file__).parents[2] / "documents"
SAMPLES = Path(__file__).parents[2] / "samples"

META = Metadata("Gift cards", "", "", "public")
# A page with no metadata, in a folder with no access.toml.
STAFF_HELP = Metadata("Help", "", "", "staff")

GIFT_CARDS = """# Gift cards

Sold online, from 10 to 200 euros.

## How long a gift card lasts

Three years from the day it was bought.

## Lost codes

Write to support.
"""


def test_one_passage_for_each_heading() -> None:
    passages = split_passages("gift-cards.md", GIFT_CARDS, META)
    assert [passage.heading for passage in passages] == [
        "Gift cards",
        "How long a gift card lasts",
        "Lost codes",
    ]


def test_every_passage_keeps_its_source() -> None:
    passages = split_passages("gift-cards.md", GIFT_CARDS, META)
    assert {passage.source for passage in passages} == {"gift-cards.md"}


def test_the_text_under_a_heading_without_blank_lines() -> None:
    passages = split_passages("gift-cards.md", GIFT_CARDS, META)
    assert passages[1] == Passage(
        "gift-cards.md",
        "How long a gift card lasts",
        "Three years from the day it was bought.",
        META,
    )


def test_the_last_section_is_kept() -> None:
    passages = split_passages("gift-cards.md", GIFT_CARDS, META)
    assert passages[-1].text == "Write to support."


def test_a_paragraph_break_inside_a_section_stays() -> None:
    text = "## Refunds\n\nFirst paragraph.\n\nSecond paragraph.\n"
    passages = split_passages("returns-policy.md", text, META)
    assert passages[0].text == "First paragraph.\n\nSecond paragraph."


def test_a_heading_with_nothing_under_it_makes_no_passage() -> None:
    text = "# Title\n\n## Empty\n\n## Full\n\nSome text.\n"
    passages = split_passages("page.md", text, META)
    assert [passage.heading for passage in passages] == ["Full"]


def test_an_empty_document_makes_no_passages() -> None:
    assert split_passages("empty.md", "", META) == []


def test_the_ten_shop_documents() -> None:
    passages = load_passages(DOCUMENTS)
    sources = {passage.source for passage in passages}
    assert len(sources) == 10
    assert "returns-policy.md" in sources
    assert all(passage.text for passage in passages)


def test_files_are_read_in_name_order() -> None:
    passages = load_passages(DOCUMENTS)
    assert passages[0].source == "contact-and-hours.md"
    assert passages[-1].source == "staff-handbook.md"


def test_only_markdown_html_and_pdf_files_are_read(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("# Not a document\n\nSkip me.\n")
    (tmp_path / "page.md").write_text("# Page\n\nRead me.\n")
    (tmp_path / "web.html").write_text("<h1>Web</h1><p>Read me too.</p>")
    passages = load_passages(tmp_path)
    assert [passage.source for passage in passages] == ["page.md", "web.html"]


def test_a_web_page_is_cut_at_its_headings(tmp_path: Path) -> None:
    (tmp_path / "help.html").write_text(
        "<nav>Shop</nav><h1>Help</h1><p>Intro.</p>"
        "<h2>Refunds</h2><p>14 days.</p>"
    )
    assert load_passages(tmp_path) == [
        Passage("help.html", "Help", "Intro.", STAFF_HELP),
        Passage("help.html", "Refunds", "14 days.", STAFF_HELP),
    ]


def test_skipped_files_names_what_ingest_skips(tmp_path: Path) -> None:
    for name in ["a.md", "b.html", "c.docx", "d.txt", ".DS_Store"]:
        (tmp_path / name).write_text("x")
    (tmp_path / "old").mkdir()
    assert skipped_files(tmp_path) == {
        "c.docx": "not Markdown, HTML or PDF",
        "d.txt": "not Markdown, HTML or PDF",
    }


def test_a_pdf_is_cut_at_its_headings(tmp_path: Path) -> None:
    shutil.copy(SAMPLES / "harbour-leaflet.pdf", tmp_path)
    headings = [passage.heading for passage in load_passages(tmp_path)]
    assert headings == [
        "Harbour teapots: care and use",
        "Before the first pot",
        "Brewing",
        "Cleaning",
        "Never on the stove",
    ]


def test_a_scan_is_skipped_without_tesseract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copy(SAMPLES / "kilnworth-letter.pdf", tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert load_passages(tmp_path) == []
    assert skipped_files(tmp_path) == {
        "kilnworth-letter.pdf": "a scan, and Tesseract is not installed"
    }


def test_a_passage_key_ignores_case_and_line_breaks() -> None:
    pdf = Passage("policy.pdf", "Refunds", "Within 14\ndays.", META)
    web = Passage("policy.html", "Refunds", "within 14  days.", META)
    assert passage_key(pdf) == passage_key(web) == "refunds within 14 days."


def test_a_repeated_passage_is_left_out_and_the_first_kept() -> None:
    first = Passage("a.html", "Refunds", "Within 14 days.", META)
    other = Passage("a.html", "Postage", "You pay it.", META)
    repeat = Passage("b.pdf", "Refunds", "Within 14\ndays.", META)
    kept, repeats = without_duplicates([first, other, repeat])
    assert kept == [first, other]
    assert repeats == [repeat]


def test_the_same_text_under_another_heading_is_kept() -> None:
    one = Passage("a.md", "Mugs", "Hand wash only.", META)
    two = Passage("a.md", "Teapots", "Hand wash only.", META)
    assert without_duplicates([one, two]) == ([one, two], [])


def test_the_policy_pdf_repeats_the_web_page_but_one_passage() -> None:
    passages = load_passages(SAMPLES)
    kept, repeats = without_duplicates(passages)
    pdf_kept = [p.heading for p in kept if p.source == "returns-policy.pdf"]
    assert pdf_kept == ["Packing a return"]  # the web page has a picture
    assert len(repeats) == 14
