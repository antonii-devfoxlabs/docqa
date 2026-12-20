import sys
from pathlib import Path
from typing import Any

import pytest
from test_generate import fake_client

from docqa.cli import main

DOCUMENTS = Path(__file__).parents[2] / "documents"
SAMPLES = Path(__file__).parents[2] / "samples"


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_ingest_counts_passages_per_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## Two\n\nTwo.\n")
    (tmp_path / "b.md").write_text("# B\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    assert capsys.readouterr().out == (
        "a.md                        2 passages  no date     staff\n"
        "b.md                        1 passage   no date     staff\n"
        "2 files, 3 passages\n"
    )


def test_ingest_names_the_files_it_skips(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "policy.html").write_text("<h1>Policy</h1><p>60 days.</p>")
    (tmp_path / "policy.docx").write_bytes(b"PK")
    run(monkeypatch, "ingest", str(tmp_path))
    assert capsys.readouterr().out == (
        "policy.html                 1 passage   no date     staff\n"
        "1 file, 1 passage\n"
        "skipped policy.docx: not Markdown, HTML or PDF\n"
    )


def test_ingest_reads_the_ten_shop_documents(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "ingest", str(DOCUMENTS))
    assert capsys.readouterr().out.splitlines()[-1].startswith("10 files, ")


def test_ingest_refuses_a_missing_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "ingest", str(missing))
    assert stopped.value.code == f"docqa: {missing} is not a folder"


def test_search_prints_the_best_three_passages(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    question = "How many days do I have to return an unused mug?"
    run(monkeypatch, "search", question, "--documents", str(DOCUMENTS))
    assert capsys.readouterr().out == (
        " 74  3 words  public  2026-12-01  returns-policy.md, Unused items\n"
        " 53  2 words  public  2026-11-02  order-problems.md,"
        " Part of the order is missing\n"
        " 75  2 words  public  2026-12-01  returns-policy.md, Broken items\n"
    )


def test_search_refuses_a_missing_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "search", "mugs", "--documents", str(missing))
    assert stopped.value.code == f"docqa: {missing} is not a folder"


def test_ask_needs_an_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here or above it
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "ask", "mugs", "--documents", str(DOCUMENTS))
    assert stopped.value.code == (
        "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file"
    )


def test_ask_prints_the_answer_and_the_files_it_cites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sent: list[dict[str, Any]] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr("docqa.cli.Anthropic", lambda: fake_client(sent))
    question = "How many days do I have to return an unused mug?"
    run(monkeypatch, "ask", question, "--documents", str(DOCUMENTS))
    assert capsys.readouterr().out == (
        "You have 60 days [1].\n\nSources: returns-policy.md\n"
    )
    prompt = sent[0]["messages"][0]["content"]
    assert "[1] returns-policy.md, Returns policy, 2026-12-01" in prompt
    assert "Unused items\nYou can return an unused item" in prompt


def test_convert_prints_the_markdown_of_a_pdf(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "convert", str(SAMPLES / "harbour-leaflet.pdf"))
    lines = capsys.readouterr().out.splitlines()
    assert lines[6:10] == [
        "# Harbour teapots: care and use",
        "Harbour Small and Harbour Large, from 5 October 2026",
        "## Before the first pot",
        "Rinse the teapot and the strainer in warm",
    ]


def test_convert_refuses_a_file_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    document = tmp_path / "policy.docx"
    document.write_bytes(b"PK")
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "convert", str(document))
    assert stopped.value.code == (
        "docqa: cannot read policy.docx: not Markdown, HTML or PDF"
    )


def test_convert_refuses_a_missing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nothing.pdf"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "convert", str(missing))
    assert stopped.value.code == f"docqa: {missing} is not a file"


def test_ingest_names_the_repeats_it_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "policy.html").write_text("<h1>Policy</h1><p>60 days.</p>")
    (tmp_path / "policy.md").write_text("# Policy\n\n60 days.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    assert capsys.readouterr().out == (
        "policy.html                 1 passage   no date     staff\n"
        "1 file, 1 passage\n"
        "left out 1 repeated passage of policy.md\n"
    )


def test_convert_prints_the_metadata_as_front_matter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "convert", str(DOCUMENTS / "kilnworth-price-list.md"))
    lines = capsys.readouterr().out.splitlines()
    assert lines[:7] == [
        "---",
        "title: Kilnworth Ceramics price list",
        "date: 2025-03-01",
        "author: Kilnworth Ceramics Ltd",
        "access: staff",
        "---",
        "# Kilnworth Ceramics price list",
    ]


def test_convert_leaves_an_unknown_date_empty(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "convert", str(SAMPLES / "returns-policy.pdf"))
    lines = capsys.readouterr().out.splitlines()
    assert lines[2:5] == ["date:", "author:", "access: public"]


def test_ingest_prints_each_file_with_its_date_and_access(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "ingest", str(DOCUMENTS))
    lines = capsys.readouterr().out.splitlines()
    assert lines[3] == (
        "kilnworth-price-list.md     9 passages  2025-03-01  staff"
    )
    assert (
        lines[4]
        == "lamp-shades.md             12 passages  no date     public"
    )


def test_search_marks_a_staff_passage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    question = "What does a standard teapot cost?"
    run(monkeypatch, "search", question, "--documents", str(DOCUMENTS))
    first = capsys.readouterr().out.splitlines()[0]
    assert first == (
        " 30  2 words  staff   2025-03-01  kilnworth-price-list.md, Teapots"
    )
