from pathlib import Path

from docqa.convert import html_fields
from docqa.ingest import (
    Metadata,
    day,
    first_heading,
    front_matter,
    load_passages,
    read_access,
    read_metadata,
    skipped_files,
    to_markdown,
)
from docqa.pdf import pdf_fields

DOCUMENTS = Path(__file__).parents[2] / "documents"
SAMPLES = Path(__file__).parents[2] / "samples"

POLICY = """---
date: 2026-12-01
author: Customer service team
---
# Returns policy

Sixty days.
"""


def test_front_matter_gives_the_fields_and_the_text_after() -> None:
    fields, text = front_matter(POLICY)
    assert fields == {"date": "2026-12-01", "author": "Customer service team"}
    assert text == "# Returns policy\n\nSixty days.\n"


def test_a_value_may_hold_a_colon() -> None:
    fields, _ = front_matter("---\ntitle: Returns: what to know\n---\nHi.\n")
    assert fields == {"title": "Returns: what to know"}


def test_text_without_front_matter_is_left_as_it_is() -> None:
    assert front_matter("# Gift cards\n") == ({}, "# Gift cards\n")


def test_an_unclosed_front_matter_is_not_front_matter() -> None:
    text = "---\ndate: 2026-12-01\n# Gift cards\n"
    assert front_matter(text) == ({}, text)


def test_a_markdown_file_is_read_without_its_front_matter(
    tmp_path: Path,
) -> None:
    (tmp_path / "policy.md").write_text(POLICY)
    assert to_markdown(tmp_path / "policy.md").startswith("# Returns policy")


def test_day_reads_a_date_a_time_and_a_pdf_date() -> None:
    assert day("2026-12-01") == "2026-12-01"
    assert day("2026-11-16T10:00:00+00:00") == "2026-11-16"
    assert day("D:20261201093000Z") == "2026-12-01"


def test_day_is_empty_when_there_is_no_date() -> None:
    assert day("") == ""
    assert day("last spring") == ""


def test_the_title_is_the_first_top_heading() -> None:
    assert first_heading("## Sizes\n# Lamp shades\n## Fitting\n") == (
        "Lamp shades"
    )
    assert first_heading("No heading here.\n") == ""


def test_read_access_lists_the_public_files(tmp_path: Path) -> None:
    (tmp_path / "access.toml").write_text('public = ["a.md", "b.html"]\n')
    assert read_access(tmp_path) == {"a.md", "b.html"}


def test_a_folder_without_access_toml_has_no_public_files(
    tmp_path: Path,
) -> None:
    assert read_access(tmp_path) == set()


def test_a_file_access_toml_does_not_name_is_for_staff(
    tmp_path: Path,
) -> None:
    (tmp_path / "access.toml").write_text('public = ["policy.md"]\n')
    (tmp_path / "policy.md").write_text(POLICY)
    (tmp_path / "new-page.md").write_text("# New page\n\nHello.\n")
    passages = load_passages(tmp_path)
    assert [p.meta.access for p in passages] == ["staff", "public"]


def test_a_document_cannot_make_itself_public(tmp_path: Path) -> None:
    (tmp_path / "secret.md").write_text("---\naccess: public\n---\n# S\n")
    meta = read_metadata(tmp_path / "secret.md", "# S\n", set())
    assert meta.access == "staff"


def test_metadata_of_a_markdown_file(tmp_path: Path) -> None:
    path = tmp_path / "returns-policy.md"
    path.write_text(POLICY)
    meta = read_metadata(path, to_markdown(path), {"returns-policy.md"})
    assert meta == Metadata(
        "Returns policy", "2026-12-01", "Customer service team", "public"
    )


def test_the_file_name_is_the_title_when_there_is_no_heading(
    tmp_path: Path,
) -> None:
    path = tmp_path / "notes.md"
    path.write_text("Just a line.\n")
    meta = read_metadata(path, to_markdown(path), set())
    assert meta.title == "notes"


def test_the_date_never_comes_from_the_file_itself(tmp_path: Path) -> None:
    # The file was written a moment ago, but its text says no date.
    path = tmp_path / "lamp-shades.md"
    path.write_text("# Lamp shades\n\nThree sizes.\n")
    assert read_metadata(path, to_markdown(path), set()).date == ""


def test_a_web_page_gives_its_meta_fields() -> None:
    page = (
        '<head><meta charset="utf-8"><meta name="author" content="Team">'
        '<meta property="article:modified_time"'
        ' content="2026-11-16T10:00:00+00:00"></head>'
    )
    assert html_fields(page) == {
        "author": "Team",
        "article:modified_time": "2026-11-16T10:00:00+00:00",
    }


def test_the_shipping_page_has_its_date_and_author() -> None:
    path = DOCUMENTS / "shipping.html"
    meta = read_metadata(path, to_markdown(path), {"shipping.html"})
    assert meta == Metadata(
        "Shipping and delivery",
        "2026-11-16",
        "Customer service team",
        "public",
    )


def test_a_pdf_gives_no_date_from_when_the_file_was_made() -> None:
    # The sample has a CreationDate, which says when it was generated.
    assert pdf_fields(SAMPLES / "returns-policy.pdf") == {}
    path = SAMPLES / "returns-policy.pdf"
    assert read_metadata(path, to_markdown(path), set()).date == ""


def test_access_toml_is_not_named_as_a_skipped_file() -> None:
    assert "access.toml" not in skipped_files(DOCUMENTS)


def test_the_private_documents_are_for_staff() -> None:
    staff = {
        p.source for p in load_passages(DOCUMENTS) if p.meta.access == "staff"
    }
    assert staff == {"kilnworth-price-list.md", "staff-handbook.md"}


def test_every_passage_of_a_document_carries_its_metadata() -> None:
    passages = load_passages(DOCUMENTS)
    teapots = [p for p in passages if p.heading == "Teapots"]
    assert teapots[0].meta == Metadata(
        "Kilnworth Ceramics price list",
        "2025-03-01",
        "Kilnworth Ceramics Ltd",
        "staff",
    )
