import shutil
from pathlib import Path

import pytest
from helpers import read_all

from docqa.ingest import (
    CHUNK_WORDS,
    OVERLAP_WORDS,
    Metadata,
    Passage,
    fixed_chunks,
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


def test_the_eleven_shop_documents() -> None:
    passages = read_all(DOCUMENTS)
    sources = {passage.source for passage in passages}
    assert len(sources) == 11
    assert "returns-policy.md" in sources
    assert all(passage.text for passage in passages)


def test_files_are_read_in_name_order() -> None:
    passages = read_all(DOCUMENTS)
    assert passages[0].source == "contact-and-hours.md"
    assert passages[-1].source == "workshop-live-qa.md"


def test_only_markdown_html_and_pdf_files_are_read(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("# Not a document\n\nSkip me.\n")
    (tmp_path / "page.md").write_text("# Page\n\nRead me.\n")
    (tmp_path / "web.html").write_text("<h1>Web</h1><p>Read me too.</p>")
    passages = read_all(tmp_path)
    assert [passage.source for passage in passages] == ["page.md", "web.html"]


def test_a_web_page_is_cut_at_its_headings(tmp_path: Path) -> None:
    (tmp_path / "help.html").write_text(
        "<nav>Shop</nav><h1>Help</h1><p>Intro.</p>"
        "<h2>Refunds</h2><p>14 days.</p>"
    )
    assert read_all(tmp_path) == [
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
    headings = [passage.heading for passage in read_all(tmp_path)]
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
    assert read_all(tmp_path) == []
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
    passages = read_all(SAMPLES)
    kept, repeats = without_duplicates(passages)
    pdf_kept = [p.heading for p in kept if p.source == "returns-policy.pdf"]
    assert pdf_kept == ["Packing a return"]  # the web page has a picture
    assert len(repeats) == 14


# Ten words, numbered so a test can see where each chunk starts and ends.
TEN_WORDS = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"


def test_fixed_chunks_without_overlap_meet_end_to_end() -> None:
    assert fixed_chunks(TEN_WORDS, 4, 0) == [
        "w1 w2 w3 w4",
        "w5 w6 w7 w8",
        "w9 w10",
    ]


def test_each_chunk_starts_with_the_end_of_the_one_before() -> None:
    assert fixed_chunks(TEN_WORDS, 4, 1) == [
        "w1 w2 w3 w4",
        "w4 w5 w6 w7",
        "w7 w8 w9 w10",
    ]


def test_no_chunk_holds_only_repeated_words() -> None:
    # The second chunk reaches w7, so no third chunk repeats w7 alone.
    assert fixed_chunks("w1 w2 w3 w4 w5 w6 w7", 4, 1) == [
        "w1 w2 w3 w4",
        "w4 w5 w6 w7",
    ]


def test_a_text_no_longer_than_size_is_one_chunk() -> None:
    assert fixed_chunks("w1 w2 w3", 4, 1) == ["w1 w2 w3"]


@pytest.mark.parametrize("overlap", [-1, 4, 5])
def test_overlap_must_be_less_than_size(overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap must be from 0 to 3"):
        fixed_chunks(TEN_WORDS, 4, overlap)


def test_a_long_section_becomes_chunks_under_its_heading() -> None:
    words = " ".join(f"w{number}" for number in range(1, 251))
    passages = split_passages("talk.md", f"# A talk\n\n{words}\n", META)
    assert [len(passage.text.split()) for passage in passages] == [
        CHUNK_WORDS,
        CHUNK_WORDS,
        250 - 2 * (CHUNK_WORDS - OVERLAP_WORDS),
    ]
    assert {passage.heading for passage in passages} == {"A talk"}
    assert passages[1].text.startswith(f"w{CHUNK_WORDS - OVERLAP_WORDS + 1} ")


def test_a_short_section_keeps_its_lines() -> None:
    text = "# Lists\n\n- Mugs\n- Teapots\n"
    [passage] = split_passages("lists.md", text, META)
    assert passage.text == "- Mugs\n- Teapots"


def test_the_workshop_talk_is_cut_into_overlapping_chunks() -> None:
    passages = [
        passage
        for passage in read_all(DOCUMENTS)
        if passage.source == "workshop-live-qa.md"
    ]
    assert len(passages) == 14
    assert all(len(p.text.split()) <= CHUNK_WORDS for p in passages)
    for before, after in zip(passages, passages[1:], strict=False):
        repeated = before.text.split()[-OVERLAP_WORDS:]
        assert after.text.split()[:OVERLAP_WORDS] == repeated
