import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
import torch
from anthropic import Anthropic
from helpers import FakeReranker
from sentence_transformers import SentenceTransformer
from test_database import FakeModel, fake_model, random_vector  # noqa: F401
from test_generate import fake_client
from test_providers import google_client, openai_client
from test_quantise import tiny_model
from test_teach import Letters
from test_teach import tiny_model as tiny_pupil

from docqa import cli as cli_module
from docqa import embed as embed_module
from docqa.cli import main
from docqa.compare import MeaningIndex
from docqa.evaluate import CaseResult, save_results
from docqa.fit import Context, Speed
from docqa.generate import QUOTED_INSTRUCTION
from docqa.load import Visit
from docqa.models import MODELS, OpenModel
from docqa.pairwise import PADDING_BEFORE
from docqa.quantise import GROUP, Shrunk
from docqa.runs import Graded, Run, save_run
from docqa.search import words
from docqa.server import ServedModel, ServerError
from docqa.versions import Part

DOCUMENTS = Path(__file__).parents[2] / "documents"
SAMPLES = Path(__file__).parents[2] / "samples"


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_ingest_keeps_its_columns_under_a_long_file_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ["a.md", "a-page-with-a-very-long-file-name.md"]:
        (tmp_path / name).write_text(f"# A\n\nFrom {name}.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    first, second, *_ = capsys.readouterr().out.splitlines()
    assert first.index("1 passage") == second.index("1 passage")


def test_ingest_counts_passages_per_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## Two\n\nTwo.\n")
    (tmp_path / "b.md").write_text("# B\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    assert capsys.readouterr().out == (
        "a.md                        2 passages  no date     staff   new\n"
        "b.md                        1 passage   no date     staff   new\n"
        "2 files, 3 passages\n"
        "2 read, 0 unchanged, 0 removed\n"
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
        "policy.html                 1 passage   no date     staff   new\n"
        "1 file, 1 passage\n"
        "1 read, 0 unchanged, 0 removed\n"
        "skipped policy.docx: not Markdown, HTML or PDF\n"
    )


def test_ingest_reads_the_thirteen_shop_documents(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "13 files, 134 passages",
        "13 read, 0 unchanged, 0 removed",
    ]


def test_ingest_refuses_a_missing_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "ingest", str(missing))
    assert stopped.value.code == f"docqa: {missing} is not a folder"


def test_search_prints_the_best_three_passages(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "How many days do I have to return an unused mug?"
    run(monkeypatch, "search", question, "--documents", str(documents))
    assert capsys.readouterr().out == (
        " 30  3 words  public  2025-06-02  help-faq.md,"
        " How long do I have to return an item?\n"
        " 83  3 words  public  2026-12-01  returns-policy.md, Unused items\n"
        " 34  2 words  public  2025-06-02  help-faq.md,"
        " Can you paint a name on a mug?\n"
    )


def test_search_by_bm25_prints_scores(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "Can I swap a mug for one in a different colour?"
    run(
        monkeypatch,
        "search",
        question,
        "--documents",
        str(documents),
        "--bm25",
    )
    assert capsys.readouterr().out == (
        " 93  6.84     public  2026-12-01  returns-policy.md, Exchanges\n"
        "129  6.49     public  2026-11-12  workshop-live-qa.md,"
        " Live from the workshop: your questions\n"
        " 53  4.43     public  no date     lamp-shades.md, Colours\n"
    )


@pytest.mark.usefixtures("fake_model")
def test_search_by_hybrid_prints_fused_scores(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "Can I swap a mug for one in a different colour?"
    run(
        monkeypatch,
        "search",
        question,
        "--documents",
        str(documents),
        "--hybrid",
        "--top",
        "4",
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    # A fused score is a sum of 1 / (60 + place): at most 2 / 61, 0.0328.
    scores = [float(line.split()[1]) for line in lines]
    assert all(0 < score <= 0.0328 for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert all(len(line.split()[1]) == 6 for line in lines)


@pytest.mark.usefixtures("fake_model")
def test_search_by_rerank_sorts_e5_first_thirty_again(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "Can I swap a mug for one in a different colour?"
    run(
        monkeypatch,
        "search",
        question,
        "--documents",
        str(documents),
        "--rerank",
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    # The reranker read the question with each of E5's first 30 passages.
    assert len(fake_reranker.read) == 30
    assert {asked for asked, _ in fake_reranker.read} == {question}
    # It prints the reranker's scores, best first, with three decimals.
    scores = [float(line.split()[1]) for line in lines]
    assert scores == sorted(scores, reverse=True)
    assert all(len(line.split()[1]) == 5 for line in lines)
    best = max(
        FakeReranker().predict([(question, text)])[0]
        for _, text in fake_reranker.read
    )
    assert scores[0] == round(best, 3)


@pytest.mark.usefixtures("fake_model")
def test_search_with_a_rewrite_prints_what_it_searched(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "Can it come on Saturday?"
    run(
        monkeypatch,
        "search",
        question,
        "--documents",
        str(documents),
        "--change",
        "rewrite",
    )
    printed = capsys.readouterr()
    # First what was searched; then what the first search by meaning
    # wrote and embedded.
    assert printed.err.splitlines()[0] == f"searched: {question} (rewritten)"
    lines = printed.out.splitlines()
    assert len(lines) == 3
    # The reranker read the customer's own words, not the rewrite.
    assert len(fake_reranker.read) == 30
    assert {asked for asked, _ in fake_reranker.read} == {question}
    scores = [float(line.split()[1]) for line in lines]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.usefixtures("fake_model")
def test_search_with_multi_query_searches_the_question_and_versions(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Q?",
        "--documents",
        str(documents),
        "--change",
        "multi-query",
    )
    assert capsys.readouterr().err.splitlines()[:3] == [
        "searched: Q?",
        "searched: Q? One?",
        "searched: Q? Two?",
    ]


@pytest.mark.usefixtures("fake_model")
def test_search_saves_what_the_model_wrote(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    writer_calls: list[tuple[str, str]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    for _ in range(2):
        run(
            monkeypatch,
            "search",
            "Q?",
            "--documents",
            str(documents),
            "--change",
            "hypothetical",
        )
    assert writer_calls == [("hypothetical", "Q?")]


def test_change_refuses_another_way_to_search(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "search",
            "mugs",
            "--documents",
            str(documents),
            "--change",
            "rewrite",
            "--bm25",
        )
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith(
        "docqa: error: --change searches as --rerank does; leave out the "
        "rest\n"
    )


def test_change_refuses_a_kind_it_does_not_know(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, "search", "mugs", "--change", "expand")
    assert "invalid choice: 'expand'" in capsys.readouterr().err


def test_search_refuses_two_ways_at_once(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "search",
            "mugs",
            "--documents",
            str(documents),
            "--bm25",
            "--meaning",
        )
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith(
        "docqa: error: choose one way to search: --meaning, --database, "
        "--bm25, --hybrid or --rerank\n"
    )


def test_search_refuses_a_missing_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "search", "mugs", "--documents", str(missing))
    assert stopped.value.code == f"docqa: {missing} is not a folder"


def test_ask_needs_an_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    monkeypatch.chdir(tmp_path)  # no .env here or above it
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "ask", "mugs", "--documents", str(documents))
    assert stopped.value.code == (
        "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file, "
        "or answer with --local"
    )


def test_ask_prints_the_answer_and_the_files_it_cites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    sent: list[dict[str, Any]] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: fake_client(sent)
    )
    # "for any reason" is in the returns policy alone, so it ranks first,
    # above the old help-faq.md.
    question = (
        "How many days do I have to return an unused mug for any reason?"
    )
    run(monkeypatch, "ask", question, "--documents", str(documents))
    assert capsys.readouterr().out == (
        "You have 60 days [1].\n\nSources: returns-policy.md\n"
    )
    prompt = sent[0]["messages"][0]["content"]
    assert "[1] returns-policy.md, Returns policy, 2026-12-01" in prompt
    assert "Unused items\nYou can return an unused item" in prompt


def test_ask_check_prints_each_claims_verdict_and_what_is_left(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent: list[str] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        sent.append(instruction)
        return (
            'You have 60 days. [1] "within 60 days of delivery" The shop'
            ' pays the postage. [1] "for any reason"'
        )

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    # "for any reason" is in the returns policy alone, so it ranks first,
    # above the old help-faq.md.
    question = (
        "How many days do I have to return an unused mug for any reason?"
    )
    arguments = ["ask", question, "--local", "--check"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    assert capsys.readouterr().out.splitlines() == [
        "quote supports: You have 60 days.",
        '  [1] returns-policy.md: "within 60 days of delivery"',
        "quote does not support: The shop pays the postage.",
        '  [1] returns-policy.md: "for any reason"',
        "",
        "You have 60 days. [1]",
        "",
        "Sources: returns-policy.md",
    ]
    assert sent == [QUOTED_INSTRUCTION]


def test_ask_check_refuses_the_tool_loop(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = ["ask", "mugs", "--check", "--tool", "first"]
    with pytest.raises(SystemExit):
        run(monkeypatch, *arguments, "--documents", str(documents))
    assert "--check checks the answer of ask" in capsys.readouterr().err


def test_ask_check_says_i_dont_know_when_no_claim_is_supported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        return 'Students get 10% off. [1] "a discount for students"'

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    arguments = ["ask", "Do students get a discount?", "--local", "--check"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "quote not in passage: Students get 10% off."
    assert lines[-3:] == ["I don't know.", "", "Sources: none"]


def test_convert_prints_the_markdown_of_a_pdf(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "convert", str(SAMPLES / "harbour-leaflet.pdf"))
    lines = capsys.readouterr().out.splitlines()
    assert lines[:4] == [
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
        "policy.html                 1 passage   no date     staff   new\n"
        "1 file, 1 passage\n"
        "2 read, 0 unchanged, 0 removed\n"
        "left out 1 repeated passage of policy.md\n"
    )


def test_convert_leaves_the_front_matter_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "convert", str(DOCUMENTS / "kilnworth-price-list.md"))
    first = capsys.readouterr().out.splitlines()[0]
    assert first == "# Kilnworth Ceramics price list"


def test_ingest_gives_a_pdf_no_date(
    monkeypatch: pytest.MonkeyPatch,
    samples: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(samples))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "harbour-leaflet.pdf         5 passages  no date     public  new"
    )


def test_ingest_prints_each_file_with_its_date_and_access(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[3] == (
        "help-faq.md                 9 passages  2025-06-02  public  new"
    )
    assert lines[4] == (
        "kilnworth-price-list.md     9 passages  2025-03-01  staff   new"
    )
    assert lines[5] == (
        "lamp-shades.md             12 passages  no date     public  new"
    )


def test_search_marks_a_staff_passage(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "What does a standard teapot cost?"
    folder = str(documents)
    run(
        monkeypatch,
        "search",
        question,
        "--reader",
        "staff",
        "--documents",
        folder,
    )
    first = capsys.readouterr().out.splitlines()[0]
    assert first == (
        " 39  2 words  staff   2025-03-01  kilnworth-price-list.md, Teapots"
    )


def test_keyword_search_shows_a_customer_no_staff_passage(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "What does a standard teapot cost?"
    run(monkeypatch, "search", question, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert all("  public  " in line for line in lines)


def test_search_before_any_ingest_says_what_to_run(
    monkeypatch: pytest.MonkeyPatch, documents: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "search", "mugs", "--documents", str(documents))
    assert stopped.value.code == (
        f"docqa: nothing ingested yet; run: docqa ingest {documents}"
    )


def test_a_second_ingest_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(monkeypatch, "ingest", str(documents))
    assert capsys.readouterr().out.splitlines() == [
        "13 files, 134 passages",
        "0 read, 13 unchanged, 0 removed",
    ]


def test_ingest_names_a_deleted_file(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    (documents / "lamp-shades.md").unlink()
    capsys.readouterr()
    run(monkeypatch, "ingest", str(documents))
    assert capsys.readouterr().out.splitlines() == [
        "12 files, 122 passages",
        "0 read, 12 unchanged, 1 removed",
        "removed lamp-shades.md: 12 passages",
    ]


def test_search_stops_finding_a_deleted_file_after_ingest(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    question = "Do you sell linen lamp shades?"
    run(monkeypatch, "ingest", str(documents))
    run(monkeypatch, "search", question, "--documents", str(documents))
    assert "lamp-shades.md" in capsys.readouterr().out
    (documents / "lamp-shades.md").unlink()
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(monkeypatch, "search", question, "--documents", str(documents))
    assert "lamp-shades.md" not in capsys.readouterr().out


def test_ask_local_answers_without_an_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sent: list[str] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        sent.append(passages[0].heading)
        return "You have 60 days [1]."

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    # "for any reason" is in the returns policy alone, so it ranks first,
    # above the old help-faq.md.
    question = (
        "How many days do I have to return an unused mug for any reason?"
    )
    run(
        monkeypatch, "ask", question, "--local", "--documents", str(documents)
    )
    assert capsys.readouterr().out == (
        "You have 60 days [1].\n\nSources: returns-policy.md\n"
    )
    assert sent == ["Unused items"]


def test_eval_refuses_a_case_whose_passage_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    item = {
        "question": "How long can I send a mug back?",
        "kind": "reworded",
        "passages": [{"source": "returns-policy.md", "heading": "Unused"}],
        "must": ["60 days"],
    }
    cases.write_text(json.dumps([item]), encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "eval", str(cases), "--documents", str(documents))
    assert stopped.value.code == (
        "docqa: no passage returns-policy.md, Unused for: "
        "How long can I send a mug back?"
    )


def test_eval_ranks_needs_search_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    cases = tmp_path / "cases.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "eval", str(cases), "--ranks")
    assert stopped.value.code == (
        "docqa: --ranks measures search alone; add --search-only"
    )


def write_set(path: Path, items: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def a_case(question: str, kind: str, heading: str) -> dict[str, Any]:
    return {
        "question": question,
        "kind": kind,
        "passages": [{"source": "returns-policy.md", "heading": heading}],
        "must": [],
    }


class ChosenVectors(FakeModel):
    """The fake embedding model, with the vectors of some questions chosen
    by the test."""

    def __init__(self, chosen: dict[str, list[float]]) -> None:
        self.chosen = chosen

    def encode_query(self, texts: list[str]) -> list[list[Any]]:
        return [
            self.chosen.get(text) or random_vector(text) for text in texts
        ]


@pytest.fixture
def vectors(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[float]]:
    """Questions' vectors a test may choose; every other question gets a
    random one, so no test downloads the embedding model."""
    chosen: dict[str, list[float]] = {}
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, ChosenVectors(chosen)),
    )
    return chosen


def test_cases_counts_each_file_by_kind_and_names_the_gaps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    main_set = write_set(
        tmp_path / "main.json",
        [
            a_case("How long for a sale item?", "plain", "Sale items"),
            a_case("Can I send a mug back?", "reworded", "Unused items"),
        ],
    )
    held_out = write_set(
        tmp_path / "held.json",
        [a_case("Who pays postage?", "plain", "Return postage")],
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "cases",
            str(main_set),
            str(held_out),
            "--documents",
            str(documents),
        )
    assert stopped.value.code == 1
    printed = capsys.readouterr()
    lines = printed.out.splitlines()
    assert lines[0] == "kind               main       held"
    assert lines[1] == "plain                 1          1"
    assert lines[2] == "reworded              1          0"
    assert lines[9] == "total                 2          1"
    assert lines[10] == "readers: customer 3"
    assert lines[11].startswith("documents no case asks about: contact-")
    assert "returns-policy.md" not in lines[11]
    assert "docqa: held: no case of the kind reworded" in printed.err


def test_cases_refuses_a_question_in_both_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    item = a_case("How long for a sale item?", "plain", "Sale items")
    main_set = write_set(tmp_path / "main.json", [item])
    held_out = write_set(tmp_path / "held.json", [item])
    with pytest.raises(SystemExit):
        run(
            monkeypatch,
            "cases",
            str(main_set),
            str(held_out),
            "--documents",
            str(documents),
        )
    assert (
        "docqa: in main and held: How long for a sale item?"
        in capsys.readouterr().err
    )


def test_cases_names_a_case_without_a_kind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    item = a_case("Q?", "plain", "Sale items")
    del item["kind"]
    cases = write_set(tmp_path / "main.json", [item])
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "cases", str(cases), "--documents", str(documents))
    assert stopped.value.code == f"docqa: a case in {cases} has no 'kind'"


def test_the_course_set_passes_cases(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    evals = Path(__file__).parents[2] / "evals"
    files = [str(evals / "questions.json"), str(evals / "held_out.json")]
    synthetic = ["--synthetic", str(evals / "synthetic.json")]
    run(
        monkeypatch,
        "cases",
        *files,
        *synthetic,
        "--documents",
        str(documents),
    )
    out = capsys.readouterr().out
    assert out.splitlines()[0] == (
        "kind          questions   held_out  synthetic"
    )
    # help-faq.md is the old page that conflicts.json tests: no right
    # answer comes from it, so no case names it.
    assert "documents no case asks about: help-faq.md" in out


def test_cases_names_a_near_copy_of_a_held_out_case_by_meaning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    copy = "Can I send back something I bought in a sale?"
    held_question = "Are sale items returnable?"
    vectors[copy] = [1.0] + [0.0] * 383
    vectors[held_question] = [0.96, 0.28] + [0.0] * 382
    main_set = write_set(
        tmp_path / "main.json",
        [a_case("How long can I send a mug back?", "plain", "Unused items")],
    )
    held_out = write_set(
        tmp_path / "held.json",
        [a_case(held_question, "plain", "Sale items")],
    )
    synthetic = write_set(
        tmp_path / "synthetic.json",
        [a_case(copy, "reworded", "Sale items")],
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "cases",
            str(main_set),
            str(held_out),
            "--synthetic",
            str(synthetic),
            "--documents",
            str(documents),
        )
    assert stopped.value.code == 1
    err = capsys.readouterr().err
    assert (
        "docqa: synthetic: near-copy of a held-out case (words 0.14, "
        f"meaning 0.96): {copy}"
    ) in err
    # The held-out question is never printed, and the synthetic file need
    # not hold every kind.
    assert held_question not in err
    assert "synthetic: no case of the kind" not in err


def test_cases_names_a_near_copy_in_the_main_set_by_words(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    main_set = write_set(
        tmp_path / "main.json",
        [a_case("Who pays the return postage?", "plain", "Return postage")],
    )
    held_out = write_set(
        tmp_path / "held.json",
        [a_case("Who pays return postage, please?", "plain", "Wrong items")],
    )
    with pytest.raises(SystemExit):
        run(
            monkeypatch,
            "cases",
            str(main_set),
            str(held_out),
            "--documents",
            str(documents),
        )
    assert "docqa: main: near-copy of a held-out case (words 0.75" in (
        capsys.readouterr().err
    )


def test_write_questions_saves_drafts_from_the_passages_named(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    prompts: list[str] = []

    def write(prompt: str) -> str:
        prompts.append(prompt)
        return "1. How long does a gift card last?\n2. When does it expire?"

    monkeypatch.setattr("docqa.cli.writer", lambda local: write)
    output = tmp_path / "draft.json"
    run(
        monkeypatch,
        "write-questions",
        "--source",
        "gift-cards.md",
        "--output",
        str(output),
        "--documents",
        str(documents),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "2  gift-cards.md, Gift cards"
    assert lines[-1] == f"wrote 12 questions from 6 passages to {output}"
    drafts = json.loads(output.read_text(encoding="utf-8"))
    assert len(prompts) == 6
    assert drafts[2] == {
        "question": "How long does a gift card last?",
        "kind": "plain",
        "passages": [
            {
                "source": "gift-cards.md",
                "heading": "How long a gift card lasts",
            }
        ],
        "must": [],
    }


def test_write_questions_never_overwrites_a_draft(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    output = tmp_path / "draft.json"
    output.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "write-questions",
            "--output",
            str(output),
            "--documents",
            str(documents),
        )
    assert stopped.value.code == (
        f"docqa: {output} exists; give another --output"
    )


def test_write_questions_needs_one_question_per_passage_or_more(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "write-questions",
            "--per-passage",
            "0",
            "--output",
            str(tmp_path / "draft.json"),
            "--documents",
            str(documents),
        )
    assert stopped.value.code == "docqa: --per-passage must be 1 or more"


def test_write_questions_with_claude_sends_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    sent: list[dict[str, Any]] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: fake_client(sent)
    )
    output = tmp_path / "draft.json"
    run(
        monkeypatch,
        "write-questions",
        "--source",
        "contact-and-hours.md",
        "--per-passage",
        "1",
        "--output",
        str(output),
        "--documents",
        str(documents),
    )
    assert len(sent) == 12
    assert sent[0]["max_tokens"] == 120
    prompt = sent[0]["messages"][0]["content"]
    assert prompt.startswith("Write 1 question that a customer")
    # The fake answers every prompt with the same text.
    drafts = json.loads(output.read_text(encoding="utf-8"))
    assert drafts[0]["question"] == "You have 60 days [1]."


def test_eval_with_answers_refuses_cases_without_patterns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = write_set(
        tmp_path / "synthetic.json",
        [a_case("How long for a sale item?", "plain", "Sale items")],
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "eval",
            str(cases),
            "--local",
            "--documents",
            str(documents),
        )
    assert stopped.value.code == (
        "docqa: 1 of 1 cases have no patterns for the answer; run them "
        "with --search-only"
    )


def test_search_top_shows_as_many_passages_as_asked(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "How much is delivery to Spain?"
    run(monkeypatch, "search", question, "--documents", str(documents))
    assert len(capsys.readouterr().out.splitlines()) == 3
    run(
        monkeypatch,
        "search",
        question,
        "--top",
        "8",
        "--documents",
        str(documents),
    )
    assert len(capsys.readouterr().out.splitlines()) == 8


def test_search_top_below_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "search",
            "mugs",
            "--top",
            "0",
            "--documents",
            str(documents),
        )
    assert stopped.value.code == "docqa: --top must be 1 or more"


def test_cases_keeps_a_long_file_name_apart_from_the_column_before(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    main_set = write_set(
        tmp_path / "main.json",
        [a_case("How long can I send a mug back?", "plain", "Unused items")],
    )
    drafts = write_set(
        tmp_path / "synthetic_reviewed.json",
        [a_case("Can I return a sale item?", "plain", "Sale items")],
    )
    with pytest.raises(SystemExit):
        run(
            monkeypatch,
            "cases",
            str(main_set),
            "--synthetic",
            str(drafts),
            "--documents",
            str(documents),
        )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "kind               main  synthetic_reviewed"
    assert lines[1] == "plain                 1                   1"


def test_compare_lists_the_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "compare", "--list")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "keywords     words shared with the question"
    assert any(line.startswith("context ") for line in lines)


def test_compare_refuses_a_setting_it_does_not_know(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = Path(__file__).parents[2] / "evals" / "questions.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "compare", str(cases), "--setting", "splade")
    assert str(stopped.value).startswith(
        "docqa: no setting splade; the settings are: keywords, bm25, passages"
    )


def test_compare_needs_a_cases_file(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "compare")
    assert stopped.value.code == 2


def write_two_cases(path: Path) -> None:
    unused = {"source": "returns-policy.md", "heading": "Unused items"}
    complaints = {"source": "contact-and-hours.md", "heading": "Complaints"}
    path.write_text(
        json.dumps(
            [
                {
                    "question": "How many days do I have to return an "
                    "unused mug?",
                    "kind": "plain",
                    "passages": [unused],
                    "must": [],
                },
                {
                    "question": "complaints email",
                    "kind": "short",
                    "passages": [complaints],
                    "must": [],
                },
            ]
        )
    )


def test_compare_prints_a_row_for_one_setting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "keywords",
    )
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "setting   vectors  found  recall@3  nDCG@3   MRR  recall@10",
        "keywords        -      1      0.50    0.32  0.38       1.00",
        "2 cases; found, recall@3 and nDCG@3 count the first 3 results, MRR "
        "and recall@10 the first 10",
    ]


def test_compare_keeps_the_columns_apart_for_short_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Names shorter than the "setting" heading once ran the heading into
    # "vectors": the column was as wide as the longest name only.
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "bm25",
    )
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (
        "setting  vectors  found  recall@3  nDCG@3   MRR  recall@10"
    )
    assert out[1].startswith("bm25           -  ")


@pytest.mark.usefixtures("fake_model")
def test_compare_sets_each_setting_against_the_first(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "keywords",
        "--setting",
        "children",
        "--changed",
    )
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("setting   ")
    assert out[2].startswith("children      184  ")
    assert out[4] == "case by case, against keywords:"
    assert out[5] == (
        "          recall@3 better  worse  chance   first place higher  lower"
    )
    # Keywords find the first case in the first three and the second only
    # at place 4; random vectors find neither, so one case drops at three
    # and both drop in place.
    assert out[6] == (
        "children                0      1   1.000                    0      2"
    )
    assert out[7:] == [
        "            - How many days do I have to return an unused mug?",
    ]


def test_misses_never_reads_the_held_out_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held_out = Path(__file__).parents[2] / "evals" / "held_out.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "misses", str(held_out))
    assert str(stopped.value) == (
        "docqa: held_out.json is the held-out part: read only its counts, "
        "with docqa compare; reading its misses makes it a set you tune on"
    )


def test_misses_needs_a_search_by_meaning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = Path(__file__).parents[2] / "evals" / "questions.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "misses", str(cases), "--setting", "keywords")
    assert str(stopped.value) == (
        "docqa: misses reads the cosines of a search by meaning; "
        "keywords has none"
    )


def test_misses_refuses_bm25_too(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = Path(__file__).parents[2] / "evals" / "questions.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "misses", str(cases), "--setting", "bm25")
    assert str(stopped.value) == (
        "docqa: misses reads the cosines of a search by meaning; "
        "bm25 has none"
    )


def test_misses_refuses_hybrid_too(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = Path(__file__).parents[2] / "evals" / "questions.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "misses", str(cases), "--setting", "hybrid")
    assert str(stopped.value) == (
        "docqa: misses reads the cosines of a search by meaning; "
        "hybrid has none"
    )


def test_misses_refuses_rerank_too(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = Path(__file__).parents[2] / "evals" / "questions.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "misses", str(cases), "--setting", "rerank")
    assert str(stopped.value) == (
        "docqa: misses reads the cosines of a search by meaning; "
        "rerank has none"
    )


def test_misses_refuses_a_cause_it_does_not_know(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    causes = tmp_path / "causes.json"
    causes.write_text(
        json.dumps(
            [{"question": "complaints email", "causes": ["luck"], "note": ""}]
        )
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "misses",
            str(cases),
            "--causes",
            str(causes),
            "--documents",
            str(documents),
        )
    assert str(stopped.value).startswith(f"docqa: {causes}: no cause luck")


@pytest.mark.usefixtures("fake_model")
def test_misses_prints_each_miss_with_its_causes_and_counts_them(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    causes = tmp_path / "causes.json"
    causes.write_text(
        json.dumps(
            [
                {
                    "question": "complaints email",
                    "causes": ["question", "model"],
                    "note": "Two words, and no verb.",
                }
            ]
        )
    )
    run(
        monkeypatch,
        "misses",
        str(cases),
        "--causes",
        str(causes),
        "--documents",
        str(documents),
    )
    out = capsys.readouterr().out.splitlines()
    # Random vectors find neither case in the first three.
    assert out[0] == (
        "place  chunk  cosine  first  causes             question"
    )
    assert out[1].endswith(
        "?                  How many days do I have to return an unused mug?"
    )
    assert out[2].endswith("question, model    complaints email")
    assert out[3:] == [
        "2 of 2 cases not found in the first 3 by e5",
        "causes: question 1, model 1; not read yet: 1",
    ]


@pytest.mark.usefixtures("fake_model")
def test_misses_names_a_case_found_since_its_cause_was_written(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    # Labelled with every public passage a heading names alone: whatever
    # comes first is a label.
    every = json.loads(cases.read_text())
    store = json.loads(
        (documents / ".docqa" / "store.json").read_text(encoding="utf-8")
    )
    named = [
        (source, passage["heading"])
        for source, entry in store["files"].items()
        if entry["access"] == "public"
        for passage in entry["passages"]
    ]
    every[1]["passages"] = [
        {"source": source, "heading": heading}
        for source, heading in named
        if named.count((source, heading)) == 1
    ]
    cases.write_text(json.dumps(every))
    causes = tmp_path / "causes.json"
    causes.write_text(
        json.dumps(
            [
                {
                    "question": "complaints email",
                    "causes": ["model"],
                    "note": "x",
                }
            ]
        )
    )
    run(
        monkeypatch,
        "misses",
        str(cases),
        "--causes",
        str(causes),
        "--documents",
        str(documents),
        "--detail",
    )
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == (
        "found now, though a cause is written down: complaints email"
    )
    assert "  (labelled)" in "\n".join(out)


def test_search_with_cut_keeps_passages_near_the_best_score(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "How long does a gift card last?",
        "--documents",
        str(documents),
        "--rerank",
        "--cut",
    )
    lines = capsys.readouterr().out.splitlines()
    scores = [float(line.split()[1]) for line in lines]
    # At most five; --top's three does not count. The fake reranker's
    # scores are shares of the question's words, so every kept score is
    # at least 0.05 of the best.
    assert 1 <= len(lines) <= 5
    assert all(score >= 0.05 * scores[0] for score in scores)
    assert scores == sorted(scores, reverse=True)
    # Four decimals, so a score just under the floor never prints as it.
    assert all(len(line.split()[1]) == 6 for line in lines)


def test_ask_with_cut_asks_no_model_when_nothing_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")

    def no_model() -> None:
        raise AssertionError("no model should be asked")

    monkeypatch.setattr("docqa.cli.anthropic_client", no_model)
    # No word of it is in any passage: the fake reranker scores every
    # passage 0, below the floor.
    run(
        monkeypatch,
        "ask",
        "Zebras quokkas?",
        "--documents",
        str(documents),
        "--rerank",
        "--cut",
    )
    assert capsys.readouterr().out == (
        "No passage scored 0.001 or more: nothing in the documents answers "
        "this question.\n"
    )
    assert len(fake_reranker.read) == 30


def test_cut_needs_the_reranker(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run(
            monkeypatch,
            "search",
            "Q?",
            "--documents",
            str(documents),
            "--cut",
        )
    assert "--cut reads the reranker's scores: add --rerank" in (
        capsys.readouterr().err
    )


def test_cutoffs_prints_each_floor_and_names_emptied_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "How long does a gift card last?",
                    "kind": "plain",
                    "passages": [
                        {
                            "source": "gift-cards.md",
                            "heading": "How long a gift card lasts",
                        }
                    ],
                    "must": [],
                },
                {
                    "question": "Lasts?",
                    "kind": "short",
                    "passages": [
                        {
                            "source": "gift-cards.md",
                            "heading": "How long a gift card lasts",
                        }
                    ],
                    "must": [],
                },
            ]
        )
    )
    no_answer = tmp_path / "no_answer.json"
    no_answer.write_text('[{"question": "Zebras quokkas?"}]')
    run(
        monkeypatch,
        "cutoffs",
        str(cases),
        "--no-answer",
        str(no_answer),
        "--documents",
        str(documents),
        "--floor",
        "0.1",
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "cut-off       found  passages  answered, none  no answer, none"
    )
    assert [line.split()[0:2] for line in lines[1:7]] == [
        ["first", "3"],
        ["floor", "0"],
        ["floor", "0.0001"],
        ["floor", "0.001"],
        ["floor", "0.01"],
        ["floor", "0.1"],
    ]
    # Before any cut-off, ask always reads three, and the question with
    # no answer gets three passages too.
    assert lines[1].split()[2:] == ["2", "3.00", "0", "0", "of", "1"]
    # The fake reranker scores the unknown words 0: every floor above 0
    # leaves that question with nothing.
    assert lines[3].endswith("1 of 1")
    assert lines[7] == (
        "2 cases, 1 question with no answer; floors keep at most 5 "
        "passages, each scoring at least 0.05 of the best"
    )


def test_cutoffs_refuses_a_share_above_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "cutoffs", str(tmp_path / "x.json"), "--share", "2")
    assert stopped.value.code == "docqa: --share must be from 0 to 1"


@pytest.mark.usefixtures("fake_model")
def test_search_with_route_looks_only_inside_the_part(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "What limits do stockists have?",
        "--documents",
        str(documents),
        "--rerank",
        "--route",
        "--top",
        "10",
    )
    printed = capsys.readouterr()
    assert printed.err.splitlines()[0] == (
        "routed: stockists 0.95, searching stockists only"
    )
    lines = printed.out.splitlines()
    # The stockist API has 8 passages: the reranker read only those.
    assert len(lines) == 8
    assert all("stockist-api.md" in line for line in lines)
    assert len(fake_reranker.read) == 8


@pytest.mark.usefixtures("fake_model")
def test_search_with_route_searches_every_part_for_none(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Do you sell coffee beans?",
        "--documents",
        str(documents),
        "--rerank",
        "--route",
    )
    assert capsys.readouterr().err.splitlines()[0] == (
        "routed: none 0.97, searching every part"
    )
    assert len(fake_reranker.read) == 30


@pytest.mark.usefixtures("fake_model")
def test_search_with_route_searches_every_part_when_not_sure(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Is it maybe about orders?",
        "--documents",
        str(documents),
        "--rerank",
        "--route",
    )
    assert capsys.readouterr().err.splitlines()[0] == (
        "routed: orders 0.60, below 0.9, searching every part"
    )
    assert len(fake_reranker.read) == 30


@pytest.mark.usefixtures("fake_model")
def test_route_offers_a_customer_no_staff_part(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    router_calls: list[tuple[str, list[str]]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    for reader in ("customer", "staff"):
        run(
            monkeypatch,
            "search",
            "Q?",
            "--documents",
            str(documents),
            "--rerank",
            "--route",
            "--reader",
            reader,
        )
    assert [labels for _, labels in router_calls] == [
        ["orders", "products", "stockists", "none"],
        ["orders", "products", "stockists", "staff", "none"],
    ]


def test_route_refuses_source(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run(
            monkeypatch,
            "search",
            "Q?",
            "--documents",
            str(documents),
            "--route",
            "--source",
            "gift-cards.md",
        )
    assert "--route chooses the files itself" in capsys.readouterr().err


def test_routes_counts_right_every_and_wrong_parts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    gift = {
        "source": "gift-cards.md",
        "heading": "How long a gift card lasts",
    }
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                # Named: routed to orders, the right part.
                {
                    "question": "orders: gift card?",
                    "kind": "plain",
                    "passages": [gift],
                    "must": [],
                },
                # Named, but the wrong part.
                {
                    "question": "products: gift card?",
                    "kind": "plain",
                    "passages": [gift],
                    "must": [],
                },
                # Not sure: every part.
                {
                    "question": "maybe orders?",
                    "kind": "plain",
                    "passages": [gift],
                    "must": [],
                },
                # Names nothing: none, every part.
                {
                    "question": "Lasts?",
                    "kind": "short",
                    "passages": [gift],
                    "must": [],
                },
            ]
        )
    )
    no_answer = tmp_path / "no_answer.json"
    no_answer.write_text('[{"question": "Zebras?"}]')
    run(
        monkeypatch,
        "routes",
        str(cases),
        "--no-answer",
        str(no_answer),
        "--documents",
        str(documents),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        "part       cases  right part  every part  wrong part",
        "orders         4           1           2           1",
        "all            4           1           2           1",
    ]
    assert lines[5:9] == [
        "sure  right part  every part  wrong part",
        "0.5            2           1           1",
        "0.9            1           2           1",
        "0.99           0           4           0",
    ]
    assert (
        lines[9] == "questions with no answer the router calls none: 1 of 1"
    )
    assert lines[10:] == [
        "sent to a wrong part at sure 0.9:",
        "  orders -> products 0.95  products: gift card?",
    ]


@pytest.mark.usefixtures("fake_model")
def test_compare_route_searches_inside_each_cases_part(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    gift = {
        "source": "gift-cards.md",
        "heading": "How long a gift card lasts",
    }
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "How long does a gift card last? products",
                    "kind": "plain",
                    "passages": [gift],
                    "must": [],
                },
            ]
        )
    )
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "rerank",
        "--setting",
        "route",
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[2].split()[0] == "route"
    # Sent to products, the gift card passage is never searched, so the
    # case is not found, and the reranker read the products part only.
    assert lines[2].split()[2] == "0"
    routed = fake_reranker.read[30:]
    assert routed
    assert not any("gift card" in text.lower() for _, text in routed)


@pytest.mark.usefixtures("fake_model")
def test_search_with_decompose_searches_each_smaller_question(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Is the chat open on Saturdays, and when can I visit the showroom?",
        "--documents",
        str(documents),
        "--decompose",
    )
    printed = capsys.readouterr()
    searched = [
        line for line in printed.err.splitlines() if "searched:" in line
    ]
    assert searched == [
        "searched: Is the chat open on Saturdays?",
        "searched: When can I visit the showroom?",
    ]
    assert len(printed.out.splitlines()) == 3
    # The reranker read each smaller question with its own 30 passages,
    # never the customer's whole question.
    assert {asked for asked, _ in fake_reranker.read} == {
        "Is the chat open on Saturdays?",
        "When can I visit the showroom?",
    }


@pytest.mark.usefixtures("fake_model")
def test_search_with_steps_reads_then_searches_again(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    splitter_calls: list[tuple[str, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Gift card teapot?",
        "--documents",
        str(documents),
        "--steps",
    )
    printed = capsys.readouterr().err.splitlines()
    assert [line for line in printed if "searched:" in line] == [
        "searched: Gift card teapot?",
        "searched: Gift card teapot? (the rest)",
    ]
    assert splitter_calls == [("next", "Gift card teapot?")]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ["--decompose", "--bm25"],
            "--decompose and --steps search as --rerank does; leave out "
            "the rest",
        ),
        (["--decompose", "--steps"], "choose one: --decompose or --steps"),
        (
            ["--steps", "--rerank", "--cut"],
            "--cut compares scores of one search; --decompose and --steps "
            "make several",
        ),
    ],
)
def test_decompose_and_steps_refuse_what_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "search",
            "mugs",
            "--documents",
            str(documents),
            *extra,
        )
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith(f"docqa: error: {message}\n")


@pytest.mark.usefixtures("fake_model")
def test_compare_counts_cases_with_every_needed_passage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "several.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "When is the chat open and what is the "
                    "phone number?",
                    "kind": "several documents",
                    "passages": [
                        {"source": "contact-and-hours.md", "heading": "Chat"},
                        {
                            "source": "contact-and-hours.md",
                            "heading": "Phone",
                        },
                    ],
                    "must": [],
                },
            ]
        )
    )
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "rerank",
        "--setting",
        "decompose",
        "--setting",
        "multi-step",
    )
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:4]] == [
        "rerank",
        "decompose",
        "multi-step",
    ]
    assert lines[5].startswith("every needed passage in the first 3: rerank ")
    assert ", decompose " in lines[5]
    assert ", multi-step " in lines[5]


@pytest.mark.usefixtures("fake_model")
def test_search_with_tool_runs_the_searches_the_model_asks_for(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    chooser_calls: list[tuple[str, int, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Is the chat open on Saturdays and when can I visit the showroom?",
        "--documents",
        str(documents),
        "--tool",
        "auto",
    )
    printed = capsys.readouterr()
    assert [
        line for line in printed.err.splitlines() if "searched:" in line
    ] == [
        "searched: Is the chat open on Saturdays and when can I visit the "
        "showroom?",
        "searched: when can I visit the showroom?",
    ]
    assert len(printed.out.splitlines()) == 3
    # Search, search again, then answer.
    assert [searches for _, searches, _ in chooser_calls] == [0, 1, 2]


@pytest.mark.usefixtures("fake_model")
def test_search_with_tool_says_when_the_model_searched_nothing(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Thanks, that answers my question.",
        "--documents",
        str(documents),
        "--tool",
        "auto",
    )
    printed = capsys.readouterr()
    assert printed.err.splitlines()[-1] == (
        "searched: nothing; the model answered at once"
    )
    assert printed.out == ""
    assert fake_reranker.read == []


@pytest.mark.usefixtures("fake_model")
def test_search_with_tool_first_searches_the_words_before_the_model(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    chooser_calls: list[tuple[str, int, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Thanks, that answers my question.",
        "--documents",
        str(documents),
        "--tool",
        "first",
    )
    printed = capsys.readouterr()
    assert [
        line for line in printed.err.splitlines() if "searched:" in line
    ] == ["searched: Thanks, that answers my question."]
    assert len(printed.out.splitlines()) == 3
    assert chooser_calls == [("Thanks, that answers my question.", 1, "auto")]


@pytest.mark.usefixtures("fake_model")
def test_search_with_tool_forced_makes_the_first_call_search(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    chooser_calls: list[tuple[str, int, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "Thanks!",
        "--documents",
        str(documents),
        "--tool",
        "forced",
    )
    printed = capsys.readouterr()
    assert "searched: forced: Thanks!" in printed.err
    assert chooser_calls == [("Thanks!", 0, "tool"), ("Thanks!", 1, "auto")]


@pytest.mark.parametrize(
    "extra",
    [
        ["--tool", "auto", "--bm25"],
        ["--tool", "auto", "--decompose"],
        ["--tool", "first", "--rerank", "--cut"],
        ["--tool", "auto", "--change", "rewrite"],
    ],
)
def test_tool_refuses_other_search_options(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "search",
            "mugs",
            "--documents",
            str(documents),
            *extra,
        )
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith(
        "docqa: error: --tool searches as --rerank does, as often as the "
        "model asks; leave out the other search options and --cut\n"
    )


@pytest.mark.usefixtures("fake_model")
def test_ask_with_tool_asks_claude_and_needs_a_key(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    tmp_path: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "ask",
            "Can I return a mug?",
            "--documents",
            str(documents),
            "--tool",
            "auto",
        )
    assert str(stopped.value.code).startswith(
        "docqa: ANTHROPIC_API_KEY is not set"
    )


@pytest.mark.usefixtures("fake_model")
def test_ask_local_with_tool_prints_the_answer_and_the_files_read(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    run(
        monkeypatch,
        "ask",
        "How do I swap a mug?",
        "--documents",
        str(documents),
        "--tool",
        "auto",
        "--local",
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Answered after 1 searches."
    assert lines[1] == ""
    assert lines[2].startswith("Read: ")
    # One search sends the model three passages: at most three files,
    # not every file the reranker sorted.
    assert 1 <= len(lines[2].removeprefix("Read: ").split(", ")) <= 3


@pytest.mark.usefixtures("fake_model")
def test_searches_counts_how_often_the_model_searched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    chat = tmp_path / "no_search.json"
    chat.write_text(
        json.dumps([{"question": "Hello!"}, {"question": "Bye!"}])
    )
    asked = tmp_path / "asked.json"
    asked.write_text(
        json.dumps(
            [
                {"question": "How long do I have?"},
                {"question": "Is it open and where is it?"},
                {
                    "question": "What is the staff discount?",
                    "reader": "staff",
                },
            ]
        )
    )
    run(
        monkeypatch,
        "searches",
        str(chat),
        str(asked),
        "--documents",
        str(documents),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "file",
        "questions",
        "searches:",
        "none",
        "1",
        "2",
        "3",
    ]
    assert lines[1].split() == ["no_search.json", "2", "2", "0", "0", "0"]
    assert lines[2].split() == ["asked.json", "3", "0", "2", "1", "0"]
    assert lines[3] == "start auto; at most 3 searches a question"


def test_searches_refuses_a_file_that_is_not_questions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
) -> None:
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"question": "Hello!"}))
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch, "searches", str(wrong), "--documents", str(documents)
        )
    assert stopped.value.code == f"docqa: {wrong} is not a list of questions"


@pytest.mark.usefixtures("fake_model")
def test_compare_scores_the_tool_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    # No "?": the fake model answers without a search.
                    "question": "Tell me the phone number",
                    "kind": "plain",
                    "passages": [
                        {"source": "contact-and-hours.md", "heading": "Phone"}
                    ],
                    "must": [],
                },
            ]
        )
    )
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "tool",
        "--setting",
        "tool-first",
    )
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:3]] == ["tool", "tool-first"]
    # The tool setting searched nothing, so it found nothing and the
    # reranker read nothing for it; tool-first searched the words itself.
    assert lines[1].split()[2:] == ["0", "0.00", "0.00", "0.00", "0.00"]
    assert {asked for asked, _ in fake_reranker.read} == {
        "Tell me the phone number"
    }


@pytest.fixture
def answered(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """docqa answers asks Qwen3. In the tests, no model is loaded: a
    message whose rules give a way out gets "I don't know.", any other
    gets an answer with "60 days". Every (system, message) is kept."""
    calls: list[tuple[str, str]] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        calls.append((system, prompt))
        if "I don't know" in f"{system}{prompt}":
            return "I don't know."
        return "You have 60 days\n[1]."

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    return calls


@pytest.mark.usefixtures("fake_model")
def test_answers_counts_right_answers_and_refusals_per_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    answered: list[tuple[str, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    items = json.loads(cases.read_text())
    for item in items:
        item["must"] = ["60 days"]
    cases.write_text(json.dumps(items))
    arguments = [
        "answers",
        str(cases),
        "--prompt",
        "docqa",
        "--prompt",
        "no-way-out",
        "--local",
        "--answers",
        "--documents",
        str(documents),
    ]
    run(monkeypatch, *arguments)
    assert capsys.readouterr().out.splitlines() == [
        "cases.json, docqa:",
        "  How many days do I have to return an unused mug?",
        "    I don't know.",
        "  complaints email",
        "    I don't know.",
        "cases.json, no-way-out:",
        "  How many days do I have to return an unused mug?",
        "    You have 60 days [1].",
        "  complaints email",
        "    You have 60 days [1].",
        "file        prompt      questions  right  I don't know",
        "cases.json  docqa               2      0             2",
        "cases.json  no-way-out          2      2             0",
        "answered by Qwen/Qwen3-1.7B from the first 3 passages --rerank "
        "finds",
    ]
    # Each message holds the three passages the reranker put first.
    assert all("[3] " in message for _, message in answered)
    assert "[4] " not in answered[0][1]
    # A second run reads the saved answers and asks the model nothing.
    run(monkeypatch, *arguments)
    assert len(answered) == 4


@pytest.mark.usefixtures("fake_model")
def test_answers_shows_a_dash_for_a_file_without_patterns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    answered: list[tuple[str, str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    run(
        monkeypatch,
        "answers",
        str(questions),
        "--prompt",
        "system",
        "--local",
        "--documents",
        str(documents),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["no_answer.json", "system", "1", "-", "1"]
    assert answered[0][0].startswith("Answer the question from the passages")


@pytest.mark.usefixtures("fake_model")
def test_citations_counts_each_verdict_and_both_sides_after_the_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        if "Do you make candles?" in prompt:
            return 'Yes, we make candles. [1] "We make candles"'
        return 'You have 60 days. [1] "within 60 days of delivery"'

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    items = json.loads(cases.read_text())
    for item in items:
        item["must"] = ["60 days"]
    cases.write_text(json.dumps(items))
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    arguments = ["citations", str(cases), str(questions), "--local"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    # One table per file, a column per prompt: each row a label, a count.
    rows = [line.rsplit(maxsplit=1) for line in lines]
    assert lines[0].split() == ["cases.json", "quotes"]
    assert rows[1:14] == [
        ["claims", "2"],
        ["  no source", "0"],
        ["  no such passage", "0"],
        ["  no words found", "0"],
        # The complaints question's first passage does not hold the quote.
        ["  quote not in passage", "1"],
        ["  quote does not support", "0"],
        ["  words found by DocQA", "0"],
        ["  quote supports", "1"],
        ["questions", "2"],
        ["right", "2"],
        ["right after the check", "1"],
        ["I don't know", "0"],
        ["I don't know after the check", "1"],
    ]
    assert lines[15].split() == ["no_answer.json", "quotes"]
    assert [row[1] for row in rows[16:29]] == [*"10001000", *"1--01"]


@pytest.mark.usefixtures("fake_model")
def test_answers_with_claude_sends_the_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: fake_client(sent)
    )
    run(
        monkeypatch,
        "answers",
        str(questions),
        "--prompt",
        "system",
        "--documents",
        str(documents),
    )
    assert sent[0]["system"].startswith("Answer the question from the")
    assert capsys.readouterr().out.splitlines()[-1] == (
        "answered by Claude from the first 3 passages --rerank finds"
    )


def test_answers_needs_a_key_or_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "answers",
            str(questions),
            "--documents",
            str(documents),
        )
    assert str(stopped.value) == (
        "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file, or "
        "answer with --local"
    )


def test_answers_refuses_a_file_that_is_not_a_list_of_questions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text('{"question": "Candles?"}')
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "answers", str(broken), "--local")
    assert str(stopped.value) == f"docqa: {broken} is not a list of questions"


@pytest.mark.usefixtures("fake_model")
def test_answers_loads_qwen_once_for_every_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Two copies of Qwen3 beside E5 and the reranker made a 16 GB Mac
    # swap: one docqa answers run took over two hours.
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    loaded: list[str] = []

    def load(name: str = "") -> object:
        loaded.append(name)
        return object()

    monkeypatch.setattr("docqa.answers.load_splitter", load)
    monkeypatch.setattr("docqa.tool.load_splitter", load)
    monkeypatch.setattr(
        "docqa.answers.reply", lambda *arguments: "I don't know."
    )
    for first, second in (("docqa", "tool"), ("tool", "system")):
        loaded.clear()
        run(
            monkeypatch,
            "answers",
            str(questions),
            "--prompt",
            first,
            "--prompt",
            second,
            "--local",
            "--documents",
            str(documents),
        )
        assert len(loaded) == 1
        for saved in (documents / ".docqa").glob("*/Qwen--*.json"):
            saved.unlink()


def test_ask_decline_asks_no_model_when_nothing_scores_the_floor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)

    def no_model(*arguments: object, **options: object) -> str:
        raise AssertionError("no model should be asked")

    monkeypatch.setattr("docqa.cli.generate_local", no_model)
    arguments = ["ask", "Zebras quokkas?", "--local", "--rerank", "--decline"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    assert capsys.readouterr().out.splitlines() == [
        "nothing found: the best passage scores 0.0000, under 0.001; no "
        "model was asked",
        "I don't know: nothing in the documents is about this question.",
    ]


def test_ask_decline_names_the_files_read_when_the_passages_lack_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        return "I don't know."

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    # One word of three is in the best passages: the fake reranker scores
    # them 0.3333, over the floor and under 0.5.
    arguments = ["ask", "Zebras quokkas teapot?", "--local", "--rerank"]
    run(monkeypatch, *arguments, "--decline", "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        "no answer in the passages: the model declined, and the best "
        "passage scores 0.3333, under 0.5",
        "I don't know: the passages I found do not answer this question.",
        "",
    ]
    assert lines[3].startswith("Read: ")
    assert len(lines) == 4


def test_ask_decline_shows_the_passages_words_when_the_check_drops_all(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        return 'Gift cards last forever. [1] "never expire"'

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    question = "How long does a gift card last?"
    arguments = ["ask", question, "--local", "--rerank", "--check"]
    run(monkeypatch, *arguments, "--decline", "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [
        "quote not in passage: Gift cards last forever.",
        "",
    ]
    assert lines[2] == (
        "answer not used: the check declined, but the best passage scores "
        "1.0000"
    )
    assert lines[3] == "Passage 1 seems to answer this, in its own words:"
    assert lines[4].startswith("[1] gift-cards.md, ")
    assert lines[-2:] == ["", "Sources: gift-cards.md"]


def test_decline_needs_the_reranker(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, "ask", "mugs", "--decline", "--documents", "x")
    assert "--decline reads the reranker's scores" in capsys.readouterr().err


@pytest.mark.usefixtures("fake_model")
def test_declines_counts_each_kind_of_reply_on_both_sides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        return "I don't know."

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    items = json.loads(cases.read_text())
    items[0]["must"] = ["60 days"]
    items[1]["must"] = ["complaints@"]
    cases.write_text(json.dumps(items))
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Zebras quokkas?"}]))
    arguments = ["declines", str(cases), str(questions), "--local"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    rows = [line.rsplit(maxsplit=2) for line in lines]
    assert lines[0].split() == ["cases.json", "ask", "ask", "--check"]
    assert rows[1:10] == [
        ["questions", "2", "2"],
        ["  answered", "0", "0"],
        ["  nothing found", "0", "0"],
        ["  no answer in the passages", "0", "0"],
        # Both questions have a passage holding every word of them: the
        # fake reranker scores it 1, so an extract is shown.
        ["  answer not used", "2", "2"],
        ["right before", "0", "0"],
        # The fake reranker counts words: for "complaints email" it picks
        # a sentence about gift cards sent by email.
        ["right with --decline", "1", "1"],
        ["I don't know before", "2", "2"],
        ["I don't know with --decline", "0", "0"],
    ]
    assert lines[11].split() == ["no_answer.json", "ask", "ask", "--check"]
    assert [row[1:] for row in rows[12:21]] == [
        ["1", "1"],
        ["0", "0"],
        ["1", "1"],
        ["0", "0"],
        ["0", "0"],
        ["-", "-"],
        ["-", "-"],
        ["1", "1"],
        ["1", "1"],
    ]


def count_words(name: str = "") -> Any:
    """A stand-in for Qwen3's tokenizer: one token a word."""
    return lambda text: len(text.split())


@pytest.mark.usefixtures("fake_model")
def test_layouts_answers_under_every_layout_and_compares_with_docqas(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    given: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        given.append(prompt)
        # Right only when the passage that holds 60 days comes first.
        first = prompt.split("[2] ", 1)[0]
        if "60 days" in first:
            return "Within 60 days. [1]"
        return "I don't know."

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    monkeypatch.setattr("docqa.arrange.token_counter", count_words)
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    items = json.loads(cases.read_text())
    items[0]["must"] = ["60 days"]
    items[1]["must"] = ["complaints@"]
    cases.write_text(json.dumps(items))
    arguments = ["layouts", str(cases), "--local"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "cases.json",
        "tokens",
        "right",
        "better",
        "worse",
        "chance",
        "I",
        "don't",
        "know",
    ]
    names = [line.rsplit(maxsplit=6)[0] for line in lines[1:12]]
    assert names == [
        "3, best first",
        "3, best last",
        "10, best first",
        "10, best in the middle",
        "10, best last",
        "30, best first",
        "30, best in the middle",
        "30, best last",
        "3, compressed",
        "10, compressed",
        "30, compressed",
    ]
    first = lines[1].rsplit(maxsplit=6)[1:]
    last = lines[2].rsplit(maxsplit=6)[1:]
    # DocQA's own row compares with nothing; turned round, the 60 days
    # passage is no longer first, so the one right answer is lost.
    assert first[1:] == ["1", "-", "-", "-", "1"]
    assert last[1:] == ["0", "0", "1", "1.00", "2"]
    assert int(lines[3].split()[3]) > int(first[0])
    assert lines[-2:] == [
        "answered by Qwen/Qwen3-1.7B from the passages --rerank finds",
        "better and worse than 3, best first; tokens by Qwen/Qwen3-1.7B's "
        "tokenizer",
    ]


@pytest.mark.usefixtures("fake_model")
def test_layouts_with_claude_sends_every_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: fake_client(sent)
    )
    monkeypatch.setattr("docqa.arrange.token_counter", count_words)
    run(monkeypatch, "layouts", str(questions), "--documents", str(documents))
    assert len(sent) == 11
    assert sent[0]["messages"][0]["content"].startswith(
        "Answer the question from the passages below."
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[-5:] == ["-", "-", "-", "-", "0"]
    assert lines[-2] == "answered by Claude from the passages --rerank finds"


@pytest.mark.usefixtures("fake_model")
def test_ask_order_last_gives_the_model_the_best_passage_last(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    monkeypatch.chdir(tmp_path)
    given: list[list[Any]] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        given.append(passages)
        return "Three years. [3]"

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    monkeypatch.setattr(
        "docqa.context.load_generator", lambda name="", dtype="": None
    )
    question = "How long does a gift card last?"
    for order in ("first", "last"):
        arguments = ["ask", question, "--local", "--rerank", "--order", order]
        run(monkeypatch, *arguments, "--documents", str(documents))
    assert len(given[0]) == 3
    assert given[1] == given[0][::-1]


@pytest.mark.usefixtures("fake_model")
def test_ask_compress_gives_the_model_only_the_sentences_kept(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
) -> None:
    run(monkeypatch, "ingest", str(documents))
    monkeypatch.chdir(tmp_path)
    given: list[list[Any]] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        given.append(passages)
        return "Three years. [1]"

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    monkeypatch.setattr(
        "docqa.context.load_generator", lambda name="", dtype="": None
    )
    question = "How long does a gift card last?"
    arguments = ["ask", question, "--local", "--rerank"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    run(monkeypatch, *arguments, "--compress", "--documents", str(documents))
    whole, cut = given
    assert [p.source for p in cut] == [p.source for p in whole]
    assert sum(len(p.text) for p in cut) < sum(len(p.text) for p in whole)
    # Kept sentences come one to a line; the file wraps them anywhere.
    flat = " ".join(whole[0].text.split())
    assert all(line in flat for line in cut[0].text.splitlines())


def test_compress_needs_the_reranker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, "ask", "mugs", "--compress", "--documents", "x")
    assert "--compress reads the reranker's scores" in capsys.readouterr().err


class FakeNli:
    """Stands in for the NLI model: two sentences, one with 17:00 and one
    with 18:00, contradict each other; anything else does not."""

    def predict(
        self, pairs: list[tuple[str, str]], apply_softmax: bool
    ) -> list[list[float]]:
        rows = []
        for first, second in pairs:
            times = {"17:00" in first, "17:00" in second}
            later = "18:00" in first or "18:00" in second
            clash = times == {True, False} and later
            rows.append([0.98, 0.01, 0.01] if clash else [0.01, 0.01, 0.98])
        return rows


@pytest.fixture
def fake_nli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("docqa.conflicts.load_nli", lambda name="": FakeNli())


def test_newest_needs_the_reranker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, "ask", "chat", "--newest", "--documents", "x")
    assert "--newest reads the reranker's scores" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        arguments = ["ask", "chat", "--newest", "--rerank", "--cut"]
        run(monkeypatch, *arguments, "--documents", "x")
    assert "leave out --cut" in capsys.readouterr().err


@pytest.mark.usefixtures("fake_model", "fake_nli")
def test_ask_newest_prints_the_clash_and_drops_the_older_passage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    monkeypatch.chdir(tmp_path)
    given: list[list[Any]] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        given.append(passages)
        return "Until 18:00. [1]"

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    monkeypatch.setattr(
        "docqa.context.load_generator", lambda name="", dtype="": None
    )
    question = "Until what time is the chat open?"
    arguments = ["ask", question, "--local", "--rerank"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    capsys.readouterr()
    run(monkeypatch, *arguments, "--newest", "--documents", str(documents))
    whole, newer = given
    assert "help-faq.md" in [passage.source for passage in whole]
    assert "help-faq.md" not in [passage.source for passage in newer]
    assert len(newer) == 3
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Clash 0.980, the older passage dropped:"
    assert lines[1].startswith("  older  help-faq.md, 2025-06-02: ")
    assert "17:00" in lines[1]
    assert lines[2].startswith("  newer  contact-and-hours.md, 2026-09-14: ")
    assert lines[3:5] == ["", "Until 18:00. [1]"]


@pytest.mark.usefixtures("fake_model", "fake_nli")
def test_conflicts_counts_the_answers_an_old_page_gave(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    given: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        given.append(prompt)
        # The old time wins whenever the old page is there to read.
        if "17:00" in prompt:
            return "Until 17:00. [1]"
        return "Until 18:00. [1]"

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "conflicts.json"
    hours = {"source": "contact-and-hours.md", "heading": "Chat"}
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "Until what time is the chat open?",
                    "kind": "conflict",
                    "passages": [hours],
                    "must": ["18:00"],
                    "old": ["17:00"],
                }
            ]
        )
    )
    arguments = ["conflicts", str(cases), "--local", "--clashes"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "conflicts.json: Until what time is the chat open?"
    assert lines[1] == "Clash 0.980, the older passage dropped:"
    table = lines[lines.index("") + 1 :]
    assert table[0].split() == [
        "conflicts.json",
        "right",
        "old",
        "better",
        "worse",
        "chance",
        "I",
        "don't",
        "know",
    ]
    rows = [line.rsplit(maxsplit=6) for line in table[1:4]]
    assert rows == [
        ["ask", "0", "1", "-", "-", "-", "0"],
        ["no dates", "0", "1", "0", "0", "1.00", "0"],
        ["ask --newest", "1", "0", "1", "0", "1.00", "0"],
    ]
    assert table[4] == (
        "1 of 1 questions: passages that disagree in the first 10"
    )
    # Without dates, the passages and the instruction name none.
    undated = given[1]
    assert "2025-06-02" not in undated
    assert "later date" not in undated
    assert table[-2:] == [
        "answered by Qwen/Qwen3-1.7B from the passages --rerank finds",
        "better and worse than ask; clashes by "
        "cross-encoder/nli-deberta-v3-small at 0.9 or more",
    ]


@pytest.mark.usefixtures("fake_model", "fake_nli")
def test_conflicts_with_claude_sends_every_row(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: fake_client(sent)
    )
    run(
        monkeypatch,
        "conflicts",
        str(questions),
        "--documents",
        str(documents),
    )
    assert len(sent) == 3
    first = sent[0]["messages"][0]["content"]
    undated = sent[1]["messages"][0]["content"]
    assert "later date" in first
    assert "later date" not in undated
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[-6:] == ["-", "-", "-", "-", "-", "0"]
    assert lines[4] == (
        "0 of 1 questions: passages that disagree in the first 10"
    )
    assert lines[-2] == "answered by Claude from the passages --rerank finds"


def test_conflicts_needs_a_key_or_local(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    questions = tmp_path / "no_answer.json"
    questions.write_text(json.dumps([{"question": "Do you make candles?"}]))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "conflicts",
            str(questions),
            "--documents",
            str(documents),
        )
    assert str(stopped.value).startswith(
        "docqa: ANTHROPIC_API_KEY is not set"
    )


def test_ask_with_history_searches_the_standalone_question(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
    followup_calls: list[list[dict[str, str]]],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    asked: list[str] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        asked.append(question)
        return f"Answer {len(asked)}. [1]"

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    chat = tmp_path / "chat.json"
    first = "How long do I have to return a mug?"
    arguments = ["--local", "--history", str(chat)]
    run(monkeypatch, "ask", first, *arguments, "--documents", str(documents))
    output = capsys.readouterr()
    # The first question has no conversation before it: nothing to rewrite.
    assert output.err == ""
    assert followup_calls == []
    run(
        monkeypatch,
        "ask",
        "And a teapot?",
        *arguments,
        "--documents",
        str(documents),
    )
    output = capsys.readouterr()
    standalone = f"And a teapot? (about: {first})"
    assert output.err == f"searched: {standalone}\n"
    assert output.out.startswith("Answer 2. [1]\n")
    assert asked == [first, standalone]
    # The file keeps the customer's own words, not the rewritten question.
    assert json.loads(chat.read_text()) == [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "Answer 1. [1]"},
        {"role": "user", "content": "And a teapot?"},
        {"role": "assistant", "content": "Answer 2. [1]"},
    ]


def test_search_with_history_adds_nothing_to_the_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    chat = tmp_path / "chat.json"
    history = [
        {"role": "user", "content": "How long do I have to return a mug?"},
        {"role": "assistant", "content": "Within 60 days. [1]"},
    ]
    chat.write_text(json.dumps(history))
    capsys.readouterr()
    run(
        monkeypatch,
        "search",
        "And a teapot?",
        "--history",
        str(chat),
        "--documents",
        str(documents),
    )
    output = capsys.readouterr()
    standalone = output.err.removeprefix("searched: ").removesuffix("\n")
    assert standalone.startswith("And a teapot? (about: ")
    assert json.loads(chat.read_text()) == history
    # It found what the standalone question finds on its own.
    run(monkeypatch, "search", standalone, "--documents", str(documents))
    assert capsys.readouterr().out == output.out


def test_ask_with_history_and_check_saves_the_checked_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.setattr(
        "docqa.cli.generate_local",
        lambda generator, question, passages, instruction="": (
            "Mugs are made of gold. [1]"
        ),
    )
    chat = tmp_path / "chat.json"
    run(
        monkeypatch,
        "ask",
        "How long do I have to return a mug?",
        "--local",
        "--check",
        "--history",
        str(chat),
        "--documents",
        str(documents),
    )
    saved = json.loads(chat.read_text())
    # The claim has no words in its passage, so the check drops it, and
    # the customer saw the way out: that is what the file keeps.
    assert saved[1] == {"role": "assistant", "content": "I don't know."}


def test_history_refuses_the_tool_and_change(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for option in (["--tool", "first"], ["--change", "rewrite"]):
        with pytest.raises(SystemExit):
            run(
                monkeypatch,
                "ask",
                "And a teapot?",
                "--history",
                "c.json",
                *option,
                "--documents",
                "x",
            )
        assert "--history rewrites the question before the search" in (
            capsys.readouterr().err
        )


def test_history_that_is_not_a_chat_file_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    chat = tmp_path / "chat.json"
    chat.write_text('{"question": "And a teapot?"}')
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "search",
            "And a teapot?",
            "--history",
            str(chat),
            "--documents",
            str(documents),
        )
    assert stopped.value.code == (
        f"docqa: cannot read {chat}: {chat} is not a list of messages"
    )


@pytest.mark.usefixtures("fake_model")
def test_followups_counts_each_way_for_each_kind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    given: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        given.append(prompt.rsplit("Question: ", 1)[1])
        if "within 60 days of delivery" in prompt:
            return "Within 60 days. [1]"
        return "I don't know."

    def rewrite(
        generator: object, messages: list[dict[str, str]], max_tokens: int
    ) -> str:
        question = messages[-2]["content"]
        if question == "And a teapot?":
            return "How long do I have to return unused items, a teapot too?"
        return question

    def search_for(
        meaning: object,
        reranker: FakeReranker,
        passages: list[Any],
        allowed: set[int],
    ) -> Callable[[str], list[tuple[int, float]]]:
        # Every allowed passage, sorted by the share of its heading's words
        # that the text holds: the fake model's random vectors would pick
        # E5's 30 by chance.
        def search(text: str) -> list[tuple[int, float]]:
            asked = words(text)
            ranked = [
                (number, len(asked & words(heading)) / len(words(heading)))
                for number in sorted(allowed)
                if (heading := passages[number - 1].heading)
            ]
            return sorted(ranked, key=lambda pair: -pair[1])

        return search

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    monkeypatch.setattr("docqa.followup.reply_to", rewrite)
    monkeypatch.setattr("docqa.compare.reranked_search", search_for)
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    unused = {"source": "returns-policy.md", "heading": "Unused items"}
    mug = [
        {"role": "user", "content": "How long do I have to return a mug?"},
        {"role": "assistant", "content": "Within 60 days. [1]"},
    ]
    cases = tmp_path / "followups.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "history": mug,
                    "question": "And a teapot?",
                    "kind": "follow-up",
                    "passages": [unused],
                    "must": ["60 days"],
                },
                {
                    "history": mug,
                    "question": "How long can I return unused items?",
                    "kind": "new topic",
                    "passages": [unused],
                    "must": ["60 days"],
                },
            ]
        )
    )
    arguments = ["followups", str(cases), "--local", "--questions"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[:7] == [
        "followups.json:",
        "  And a teapot?",
        "    joined: How long do I have to return a mug? / And a teapot?",
        "    standalone: How long do I have to return unused items, a"
        " teapot too?",
        "  How long can I return unused items?",
        "    joined: How long do I have to return a mug? / How long can I"
        " return unused items?",
        "    standalone: How long can I return unused items?",
    ]
    tables = "\n".join(lines[8:]).split("\n\n")
    assert tables[0].startswith("followups.json, follow-up (1)  found")
    follow_up = [line.rsplit(maxsplit=6) for line in tables[0].splitlines()]
    assert follow_up[1:] == [
        ["alone", "0", "0", "-", "-", "-", "1"],
        ["joined", "0", "0", "0", "0", "1.00", "1"],
        ["standalone", "1", "1", "1", "0", "1.00", "0"],
    ]
    assert tables[1].startswith("followups.json, new topic (1)  found")
    new_topic = [line.rsplit(maxsplit=6) for line in tables[1].splitlines()]
    assert [row[1:3] for row in new_topic[1:]] == [["1", "1"]] * 3
    # Each row's model reads the text that row searched for.
    assert given[0] == "And a teapot?"
    assert given[2] == "How long do I have to return a mug?\nAnd a teapot?"
    assert tables[-1].splitlines() == [
        "standalone questions by Qwen/Qwen3-1.7B, from the last 3 turns",
        "wrote 2 standalone questions",
        "answered by Qwen/Qwen3-1.7B from the first 3 passages",
        "found: a labelled passage in the first 3; better and worse than",
        "the question alone",
    ]


def test_followups_needs_patterns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "followups.json"
    item = {
        "question": "And a teapot?",
        "kind": "follow-up",
        "passages": [
            {"source": "returns-policy.md", "heading": "Unused items"}
        ],
        "must": [],
    }
    cases.write_text(json.dumps([item]))
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "followups",
            str(cases),
            "--local",
            "--documents",
            str(documents),
        )
    assert stopped.value.code == f"docqa: a case in {cases} has no patterns"


def write_cases_with_points(path: Path) -> None:
    """The two cases of write_two_cases, each with patterns and points."""
    write_two_cases(path)
    items = json.loads(path.read_text())
    items[0]["must"] = ["60 days"]
    items[0]["points"] = ["60 days from delivery"]
    items[1]["must"] = ["complaints@"]
    items[1]["points"] = ["complaints@shop.example"]
    path.write_text(json.dumps(items))


@pytest.mark.usefixtures("fake_model", "answered")
def test_grade_asks_about_each_new_answer_and_keeps_the_grades(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_cases_with_points(cases)
    grades = tmp_path / "grades.json"
    typed = ["y", "y", "n", "Says I don't know.", "y", *"yyyy"]
    asked: list[str] = []

    def read(prompt: str) -> str:
        asked.append(prompt)
        return typed.pop(0)

    monkeypatch.setattr("builtins.input", read)
    arguments = ["grade", str(cases), "--grades", str(grades), "--local"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    out = capsys.readouterr().out
    assert out.startswith("2 of 2 answers to grade, 0 out-of-date")
    assert "points:\n  - 60 days from delivery\n" in out
    assert "  [3] " in out and "answer:\n  I don't know.\n" in out
    # The replies came from no keyboard, so each is printed (input
    # prints the prompts themselves, which the fake input here does not).
    assert "  I don't know.\ny\ny\nn\nSays I don't know.\ny\n" in out
    assert [prompt.split(":")[0] for prompt in asked[:3]] == [
        "correct",
        "faithful",
        "complete",
    ]
    saved = json.loads(grades.read_text())
    assert saved[0]["grades"] == {
        "correct": True,
        "faithful": True,
        "complete": False,
        "relevant": True,
    }
    assert saved[0]["notes"] == {"complete": "Says I don't know."}
    assert saved[1]["grades"]["complete"]
    # A second run finds every answer graded and asks nothing.
    run(monkeypatch, *arguments, "--documents", str(documents))
    assert capsys.readouterr().out.startswith("0 of 2 answers to grade")
    assert typed == []


@pytest.mark.usefixtures("fake_model", "answered")
def test_grade_drops_the_grading_of_an_answer_that_changed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_cases_with_points(cases)
    grades = tmp_path / "grades.json"
    old = {
        "question": "complaints email",
        "answer": "An answer the model no longer gives.",
        "grades": dict.fromkeys(["correct", "faithful", "complete"], True)
        | {"relevant": True},
    }
    grades.write_text(json.dumps([old]))
    typed = [*"yyyy", *"yyyy"]
    monkeypatch.setattr("builtins.input", lambda prompt: typed.pop(0))
    run(
        monkeypatch,
        "grade",
        str(cases),
        "--grades",
        str(grades),
        "--local",
        "--documents",
        str(documents),
    )
    out = capsys.readouterr().out
    assert out.startswith("2 of 2 answers to grade, 1 out-of-date")
    saved = json.loads(grades.read_text())
    assert [item["answer"] for item in saved] == ["I don't know."] * 2


@pytest.mark.usefixtures("fake_model", "answered")
def test_grade_refuses_a_case_without_points(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "grade",
            str(cases),
            "--grades",
            str(tmp_path / "grades.json"),
            "--local",
            "--documents",
            str(documents),
        )
    assert str(stopped.value).startswith("docqa: no points for: How many")


@pytest.mark.usefixtures("fake_model", "answered")
def test_grade_sample_asks_only_about_the_answers_the_seed_picks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from docqa.review import sample

    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_cases_with_points(cases)
    grades = tmp_path / "grades.json"
    typed = [*"yyyy"]
    monkeypatch.setattr("builtins.input", lambda prompt: typed.pop(0))
    arguments = ["grade", str(cases), "--grades", str(grades), "--local"]
    arguments += ["--sample", "1", "--seed", "3"]
    run(monkeypatch, *arguments, "--documents", str(documents))
    out = capsys.readouterr().out
    assert out.startswith(
        "a sample of 1 of 2 answers, seed 3\n1 of 1 answers to grade"
    )
    saved = json.loads(grades.read_text())
    questions = [case["question"] for case in json.loads(cases.read_text())]
    assert [item["question"] for item in saved] == [
        questions[number] for number in sample(2, 1, seed=3)
    ]


def write_gradings(path: Path, rows: list[tuple[str, str, str]]) -> None:
    """A file of gradings: a question, one letter per criterion and a note
    for the first no, if any."""
    names = ("correct", "faithful", "complete", "relevant")
    items = []
    for question, letters, note in rows:
        grades = {
            name: letter == "y"
            for name, letter in zip(names, letters, strict=True)
        }
        notes = {names[letters.index("n")]: note} if note else {}
        items.append(
            {
                "question": question,
                "answer": f"The answer to {question}",
                "grades": grades,
                "notes": notes,
            }
        )
    path.write_text(json.dumps(items))


def test_agree_counts_each_criterion_with_chance_and_kappa(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    write_gradings(
        first,
        [
            ("one", "yyyy", ""),
            ("two", "yyyy", ""),
            ("three", "ynyy", "Not in the passages."),
            ("four", "yyyy", ""),
        ],
    )
    write_gradings(
        second,
        [
            ("two", "ynyy", "Adds a detail."),
            ("one", "yyyy", ""),
            ("three", "ynyy", "Says unique."),
            ("five", "yyyy", ""),
        ],
    )
    run(monkeypatch, "agree", str(first), str(second))
    out = capsys.readouterr().out
    assert out.startswith(
        "answers both graded: 3 (only in the first file: 1, only in the "
        "second: 1)\n"
    )
    lines = out.splitlines()
    # Everyone said yes on correct: chance agrees on everything, no kappa.
    assert lines[3].split() == ["correct", "3", "0", "0", "0", "100%"] + [
        "100%",
        "-",
    ]
    # faithful: both yes 1, both no 1, the first alone yes 1.
    assert lines[4].split() == ["faithful", "1", "1", "1", "0", "67%"] + [
        "44%",
        "0.40",
    ]
    assert "graded differently" not in out


def test_agree_differ_shows_both_grades_and_notes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    write_gradings(first, [("one", "yyyy", ""), ("two", "yyyy", "")])
    write_gradings(
        second, [("one", "yyyy", ""), ("two", "ynyy", "Adds a detail.")]
    )
    run(monkeypatch, "agree", str(first), str(second), "--differ")
    out = capsys.readouterr().out
    assert out.endswith(
        "faithful: graded differently on 1 of 2\n"
        "  two\n"
        "    answer: The answer to two\n"
        "    first: yes\n"
        "    second: no, Adds a detail.\n"
    )


def test_agree_refuses_files_with_no_answer_in_common(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    write_gradings(first, [("one", "yyyy", "")])
    write_gradings(second, [("two", "yyyy", "")])
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "agree", str(first), str(second))
    assert (
        str(stopped.value) == "docqa: the two files grade no answer in common"
    )


@pytest.mark.usefixtures("fake_model", "answered")
def test_quality_counts_each_criterion_and_compares_the_checks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    fake_reranker: FakeReranker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    cases = tmp_path / "cases.json"
    write_cases_with_points(cases)
    grades = tmp_path / "grades.json"
    arguments = [str(cases), "--grades", str(grades), "--local"]
    arguments += ["--documents", str(documents)]
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "quality", *arguments)
    assert str(stopped.value) == (
        "docqa: 2 answers have no grading; run docqa grade first"
    )
    # Both answers say "I don't know.": correct, faithful and relevant,
    # and not complete.
    typed = ["y", "y", "n", "Declines.", "y"] * 2
    monkeypatch.setattr("builtins.input", lambda prompt: typed.pop(0))
    run(monkeypatch, "grade", *arguments)
    capsys.readouterr()
    run(monkeypatch, "quality", *arguments, "--differ")
    assert capsys.readouterr().out.splitlines() == [
        "criterion   passes",
        "correct      2 of 2",
        "faithful     2 of 2",
        "complete     0 of 2",
        "relevant     2 of 2",
        "all four     0 of 2",
        "",
        "check      against    same  differ",
        "patterns   correct       0       2",
        "patterns   complete      2       0",
        "patterns   all four      2       0",
        "",
        "patterns against correct:",
        "  patterns say fails: How many days do I have to return an unused "
        "mug?",
        "  patterns say fails: complaints email",
        "",
        "patterns against complete:",
        "",
        "patterns against all four:",
        "answered by Qwen/Qwen3-1.7B; nothing in code checks faithful or "
        "relevant",
    ]


def judge_reply(
    generator: object,
    prompt: str,
    max_tokens: int,
    system: str = "",
    seed: int | None = None,
) -> str:
    """A stand-in judge: it fails complete, gives every scale score a 2,
    passes the rest, and answers DocQA's own prompts as answered does."""
    if not prompt.startswith(("Grade one criterion", "Is this a good")):
        return "I don't know."
    if "Score: a number from 1 to 5" in prompt:
        return "Reason: it says little.\nScore: 2"
    if prompt.startswith("Grade one criterion only: complete."):
        return "Reason: it names none of the points.\nGrade: no"
    return "Reason: nothing in it is wrong.\nGrade: yes"


def graded_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> list[str]:
    """Ingest, write the two cases with points, and grade both answers
    ("I don't know.") as a person would: complete no, the rest yes.
    Returns the arguments that name the cases, grades and documents."""
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_cases_with_points(cases)
    grades = tmp_path / "grades.json"
    arguments = [str(cases), "--grades", str(grades), "--local"]
    arguments += ["--documents", str(documents)]
    typed = ["y", "y", "n", "Declines.", "y"] * 2
    monkeypatch.setattr("builtins.input", lambda prompt: typed.pop(0))
    run(monkeypatch, "grade", *arguments)
    return arguments


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_judge_counts_its_grades_against_the_persons(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    asked: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        asked.append(prompt)
        return judge_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.reply", reply)
    capsys.readouterr()
    run(monkeypatch, "judge", *arguments, "--style", "examples")
    assert capsys.readouterr().out.splitlines() == [
        "style: examples",
        "criterion  person  judge  same  only judge yes  only judge no"
        "  no grade",
        "correct         2      2     2               0              0"
        "         0",
        "faithful        2      2     2               0              0"
        "         0",
        "complete        0      0     2               0              0"
        "         0",
        "relevant        2      2     2               0              0"
        "         0",
        "all four        0      0     2               0              0"
        "         0",
        "",
        "judged by Qwen/Qwen3-4B-Instruct-2507 on the answers of "
        "Qwen/Qwen3-1.7B; 8 judgements, 8 new",
    ]
    assert len(asked) == 8
    # A second run reads the saved replies and asks the judge nothing.
    run(monkeypatch, "judge", *arguments)
    assert capsys.readouterr().out.endswith("8 judgements, 0 new\n")
    assert len(asked) == 8


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_judge_saves_its_grades_as_a_file_docqa_agree_reads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    saved = tmp_path / "judge.json"
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "judge",
            *arguments,
            "--style",
            "whole",
            "--save",
            str(saved),
        )
    assert str(stopped.value) == (
        "docqa: --save needs one style that grades the four criteria: "
        "examples, bare or scale"
    )
    capsys.readouterr()
    run(monkeypatch, "judge", *arguments, "--save", str(saved))
    out = capsys.readouterr().out
    assert (
        f"the judge's grades: {saved} (2 answers, 0 left out: a reply "
        "had no grade)" in out
    )
    judged = json.loads(saved.read_text(encoding="utf-8"))
    assert judged[0]["grades"] == {
        "correct": True,
        "faithful": True,
        "complete": False,
        "relevant": True,
    }
    # A no carries the judge's reason as its note, as a person's does.
    assert judged[0]["notes"] == {"complete": "it names none of the points."}
    run(monkeypatch, "agree", arguments[2], str(saved))
    rows = capsys.readouterr().out.splitlines()
    assert rows[5].split() == ["complete", "0", "2", "0", "0", "100%"] + [
        "100%",
        "-",
    ]


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_puts_the_judge_beside_the_labels_and_the_graders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    grades = Path(arguments[2])
    labels = json.loads(grades.read_text(encoding="utf-8"))
    # The labels fail the second answer on relevant too; the judge passes
    # it. A second grader agrees with the labels everywhere.
    labels[1]["grades"]["relevant"] = False
    labels[1]["notes"]["relevant"] = "Talks about the passages."
    grades.write_text(json.dumps(labels), encoding="utf-8")
    other = tmp_path / "other.json"
    other.write_text(json.dumps(labels), encoding="utf-8")

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        if "only: relevant" in prompt and "complaints email" in prompt:
            return "Reason: nothing.\nGrade: maybe"
        return judge_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    capsys.readouterr()
    command = [*arguments, "--graders", str(grades), str(other)]
    run(monkeypatch, "calibrate", *command, "--differ")
    *lines, version = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"version: [0-9a-f]{12}", version)
    assert lines == [
        "style: calibrated",
        "part all: 2 of 2 answers, 0 with no label, 0 with no judge grade",
        "",
        "criterion  kappa  graders  caught    kept  verdict",
        "correct        -        -  0 of 0  2 of 2  by hand",
        "faithful       -        -  0 of 0  2 of 2  by hand",
        "complete       -        -  2 of 2  0 of 0  by hand",
        "relevant    0.00     1.00  0 of 1  1 of 1  by hand",
        "all four       -        -  2 of 2  0 of 0",
        "caught: of the answers the labels fail, the judge failed too; "
        "kept: of those they pass, it passed too",
        "graders: kappa between the two graders, on the same answers",
        "verdict: the judge grades it from a kappa of 0.61",
        "",
        "relevant: graded differently on 1 of 2",
        "  complaints email",
        "    answer: I don't know.",
        "    labels: no, Talks about the passages.",
        "    judge: yes",
        "",
        "judged by Qwen/Qwen3-4B-Instruct-2507 on the answers of "
        "Qwen/Qwen3-1.7B; 8 judgements, 8 new",
    ]
    # One half each: the same seed always splits the answers the same way.
    run(monkeypatch, "calibrate", *arguments, "--part", "check")
    out = capsys.readouterr().out
    assert out.startswith(
        "style: calibrated\npart check, seed 1: 1 of 2 answers, 0 with no "
        "label, 0 with no judge grade\n"
    )
    assert "graders" not in out
    assert "4 judgements, 0 new\nversion: " in out
    # A reply with no grade leaves its answer out, counted. The examples
    # style asks other prompts, so the judge is asked again.
    monkeypatch.setattr("docqa.answers.reply", reply)
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--style",
        "examples",
        "--min-kappa",
        "0",
    )
    out = capsys.readouterr().out
    assert out.startswith(
        "style: examples\npart all: 2 of 2 answers, 0 with no label, 1 with "
        "no judge grade\n"
    )
    assert "relevant       -  0 of 0  1 of 1  by hand" in out
    assert "verdict: the judge grades it from a kappa of 0.0" in out


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_tokens_counts_what_the_judge_is_sent_and_gives_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    # Words stand in for tokens, so no tokenizer is downloaded.
    monkeypatch.setattr(
        "docqa.cost.tokenizer_count",
        lambda name: lambda text: len(text.split()),
    )
    capsys.readouterr()
    run(monkeypatch, "calibrate", *arguments, "--tokens")
    first = capsys.readouterr().out
    [line] = [row for row in first.splitlines() if row.startswith("tokens")]
    assert re.fullmatch(
        r"tokens: 8 calls, [\d,]+ sent, [\d,]+ got back, counted with "
        r"Qwen/Qwen3-4B-Instruct-2507's tokenizer",
        line,
    )
    # From the saved replies the run is free here, but a hosted judge saves
    # nothing: the count is the same, as its bill would be.
    run(monkeypatch, "calibrate", *arguments, "--tokens")
    second = capsys.readouterr().out
    assert "8 judgements, 0 new" in second
    assert line in second.splitlines()
    run(monkeypatch, "calibrate", *arguments)
    assert "tokens:" not in capsys.readouterr().out


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_tokens_counts_with_the_tokenizer_of_the_judge_named(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    loaded: list[str] = []

    def tokenizer_count(name: str) -> Callable[[str], int]:
        loaded.append(name)
        return lambda text: len(text.split())

    monkeypatch.setattr("docqa.cost.tokenizer_count", tokenizer_count)
    capsys.readouterr()
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--judge",
        "ibm-granite/small",
        "--tokens",
    )
    out = capsys.readouterr().out
    # Another judge cuts the same text into other tokens: counting its run
    # with DocQA's judge's tokenizer would price the wrong model.
    assert loaded == ["ibm-granite/small"]
    assert "counted with ibm-granite/small's tokenizer" in out


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_saves_its_versions_and_versions_says_what_changed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    # The tests download no model: every model gets the same revision.
    monkeypatch.setattr(
        "docqa.versions.model_revision", lambda name: "a1b2c3d4e5f6" * 4
    )
    first, second, third = (tmp_path / f"v{n}.json" for n in (1, 2, 3))
    run(monkeypatch, "calibrate", *arguments, "--versions", str(first))
    out = capsys.readouterr().out
    saved = json.loads(first.read_text(encoding="utf-8"))
    assert out.endswith(
        f"version: {saved['version'][:12]}\nversions: {first} (11 parts)\n"
    )
    run(monkeypatch, "versions", str(first))
    shown = capsys.readouterr().out.splitlines()
    assert shown[0] == f"version: {saved['version'][:12]}"
    assert shown[2].split() == ["part", "kind", "fingerprint", "what"]
    assert [line.split()[0] for line in shown[3:6]] == [
        "questions",
        "labels",
        "documents",
    ]
    assert "Qwen/Qwen3-4B-Instruct-2507 at a1b2c3d4e5f6" in shown[9]
    assert shown[-1] == (
        "settings: answer_tokens 150, judge_tokens 120, min_kappa 0.61, "
        "part all, passages 3, search rerank, seed 1"
    )
    # Another style changes only the judge's prompt: the style is no
    # setting of its own.
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--style",
        "examples",
        "--versions",
        str(second),
    )
    capsys.readouterr()
    run(monkeypatch, "versions", str(first), str(second))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("first: ") and lines[0].endswith(str(first))
    assert lines[3:] == [
        "part          kind    first         second",
        "judge prompt  prompt  "
        + f"{saved['parts'][4]['fingerprint'][:12]}  "
        + json.loads(second.read_text(encoding="utf-8"))["parts"][4][
            "fingerprint"
        ][:12],
        "1 of 11 parts differ",
    ]
    # A regraded label and a new seed: the labels and the settings.
    grades = Path(arguments[2])
    labels = json.loads(grades.read_text(encoding="utf-8"))
    labels[1]["grades"]["relevant"] = False
    grades.write_text(json.dumps(labels), encoding="utf-8")
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--seed",
        "2",
        "--versions",
        str(third),
    )
    capsys.readouterr()
    run(monkeypatch, "versions", str(first), str(third))
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[4:6]] == ["labels", "settings"]
    assert lines[6:] == ["2 of 11 parts differ", "setting seed: 1 -> 2"]
    # access.toml is part of the documents: it decides who reads what.
    access = documents / "access.toml"
    before = access.read_text(encoding="utf-8") if access.is_file() else ""
    access.write_text(before + "# reviewed\n", encoding="utf-8")
    fourth = tmp_path / "v4.json"
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--seed",
        "2",
        "--versions",
        str(fourth),
    )
    capsys.readouterr()
    run(monkeypatch, "versions", str(third), str(fourth))
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[4:5]] == ["documents"]
    assert lines[5:] == ["1 of 11 parts differ"]
    # The same run twice is the same version.
    run(monkeypatch, "versions", str(first), str(first))
    assert capsys.readouterr().out.endswith("same version: no part differs\n")


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_another_judge_changes_only_the_judge_model_part(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    monkeypatch.setattr(
        "docqa.versions.model_revision", lambda name: "a1b2c3d4e5f6" * 4
    )
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    monkeypatch.setattr("docqa.cli.google_client", lambda: google_client([]))
    qwen, granite, google = (
        tmp_path / f"{name}.json" for name in ("qwen", "granite", "google")
    )
    run(monkeypatch, "calibrate", *arguments, "--versions", str(qwen))
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--judge",
        "ibm-granite/granite-4.2-3b",
        "--versions",
        str(granite),
    )
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--hosted",
        "--provider",
        "google",
        "--versions",
        str(google),
    )
    capsys.readouterr()
    # A local judge is named with its revision, a hosted one by its ID
    # alone; either way the judge model is the one part that differs.
    for other, what in (
        (granite, "ibm-granite/granite-4.2-3b at a1b2c3d4e5f6"),
        (google, "gemini-3.5-flash-lite"),
    ):
        parts = json.loads(other.read_text(encoding="utf-8"))["parts"]
        assert parts[6]["name"] == "judge model"
        assert parts[6]["what"] == what
        run(monkeypatch, "versions", str(qwen), str(other))
        lines = capsys.readouterr().out.splitlines()
        assert lines[4].split()[:3] == ["judge", "model", "model"]
        assert lines[5:] == ["1 of 11 parts differ"]


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_keeps_runs_and_runs_lists_and_compares_them(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    monkeypatch.setattr(
        "docqa.versions.model_revision", lambda name: "a1b2c3d4e5f6" * 4
    )
    folder = tmp_path / "runs"
    capsys.readouterr()
    run(monkeypatch, "runs", str(folder))
    assert capsys.readouterr().out == f"no runs in {folder}\n"
    run(
        monkeypatch,
        "calibrate",
        *arguments,
        "--runs",
        str(folder),
        "--note",
        "first labels",
    )
    out = capsys.readouterr().out
    assert out.endswith(f"run 1: {folder / '001.json'}\n")
    saved = json.loads((folder / "001.json").read_text(encoding="utf-8"))
    assert saved["note"] == "first labels"
    assert saved["command"] == "calibrate"
    assert saved["scores"]["complete"] == {
        "kappa": None,
        "caught": 2,
        "failures": 2,
        "kept": 0,
        "passes": 0,
        "verdict": "by hand",
    }
    assert [answer["question"] for answer in saved["answers"]] == [
        "How many days do I have to return an unused mug?",
        "complaints email",
    ]
    assert saved["answers"][1]["judge"]["relevant"] is True
    # The labels fail the second answer on relevant now: the judge, which
    # passes it, no longer agrees there. Only the labels part differs.
    grades = Path(arguments[2])
    labels = json.loads(grades.read_text(encoding="utf-8"))
    labels[1]["grades"]["relevant"] = False
    grades.write_text(json.dumps(labels), encoding="utf-8")
    run(monkeypatch, "calibrate", *arguments, "--runs", str(folder))
    assert capsys.readouterr().out.endswith(f"run 2: {folder / '002.json'}\n")
    run(monkeypatch, "runs", str(folder))
    listed = capsys.readouterr().out.splitlines()
    assert listed[0].split() == [
        "run",
        "when",
        "version",
        "note",
        "correct",
        "faithful",
        "complete",
        "relevant",
    ]
    assert listed[1].split()[4:] == ["first", "labels", "-", "-", "-", "-"]
    assert listed[2].split()[4:] == ["-", "-", "-", "-", "0.00"]
    assert listed[3] == "kappa of the judge against the labels, per criterion"
    run(monkeypatch, "runs", str(folder), "1", "2")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("first:  run 1  ")
    assert lines[0].endswith("  first labels")
    assert lines[1].startswith("second: run 2  ")
    assert lines[3].split() == ["part", "kind", "first", "second"]
    assert lines[4].split()[:2] == ["labels", "data"]
    assert lines[5:] == [
        "1 of 11 parts differ",
        "",
        "2 answers in both runs, 0 only in the first, 0 only in the second",
        "",
        "criterion  first  second  change  fixed  broken "
        " chance  95% interval",
        "correct        -       -       -      0       0 "
        "  1.000             -",
        "faithful       -       -       -      0       0 "
        "  1.000             -",
        "complete       -       -       -      0       0 "
        "  1.000             -",
        "relevant       -    0.00       -      0       1 "
        "  1.000             -",
        "all four       -       -       -      0       0 "
        "  1.000             -",
        "fixed: the judge and the labels disagreed in the first run and "
        "agree in the second; broken: the other way round",
        "chance: how often a fair coin, one flip per moved answer, splits "
        "them at least this unevenly",
        "95% interval: the middle 95% of the change over 1000 draws of the "
        "shared answers, with replacement",
        "",
        "relevant, broken: 1",
        "  complaints email",
        "    labels yes -> no, judge yes",
    ]
    # The same run twice: nothing differs and nothing moved.
    run(monkeypatch, "runs", str(folder), "2", "2", "--criterion", "faithful")
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == "same version: no part differs"
    assert lines[-3].startswith("fixed: the judge and the labels")
    # docqa versions reads a run, as it reads a file of versions.
    run(monkeypatch, "versions", str(folder / "001.json"))
    assert capsys.readouterr().out.startswith(
        f"version: {saved['version'][:12]}\n"
    )


def test_runs_says_answer_when_the_two_runs_share_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A judge that grades few answers leaves two runs with one answer in
    # common; the line that says so must still read right.
    yes = {
        "correct": True,
        "faithful": True,
        "complete": True,
        "relevant": True,
    }
    for number, questions in ((1, ["Q1?", "Q2?"]), (2, ["Q2?", "Q3?"])):
        save_run(
            tmp_path,
            Run(
                number=number,
                when="2026-12-26T09:00:00+02:00",
                note="",
                command="calibrate",
                parts=[Part("labels", "data", "0" * 64, "grades.json")],
                settings={},
                scores={name: {"kappa": None} for name in (*yes, "all four")},
                answers=[
                    Graded(question, "An answer.", yes, yes)
                    for question in questions
                ],
            ),
        )
    run(monkeypatch, "runs", str(tmp_path), "1", "2")
    lines = capsys.readouterr().out.splitlines()
    assert lines[4] == (
        "1 answer in both runs, 1 only in the first, 1 only in the second"
    )


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_again_asks_the_judge_again_and_keeps_its_replies_apart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    seeds: list[int | None] = []

    def sampled(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        if prompt.startswith("Grade one criterion"):
            seeds.append(seed)
        # On its second try, the judge fails relevant.
        if seed == 2 and prompt.startswith("Grade one criterion only: rel"):
            return "Reason: it does not say.\nGrade: no"
        return judge_reply(generator, prompt, max_tokens, system, seed)

    monkeypatch.setattr("docqa.answers.reply", sampled)
    monkeypatch.setattr(
        "docqa.versions.model_revision", lambda name: "a1b2c3d4e5f6" * 4
    )
    folder = tmp_path / "runs"
    for again in ("1", "2"):
        run(
            monkeypatch,
            "calibrate",
            *arguments,
            "--runs",
            str(folder),
            "--again",
            again,
        )
    # Eight judgements per run, each sent with its try's seed.
    assert seeds == [1] * 8 + [2] * 8
    replies = documents / ".docqa" / "answers"
    assert {path.name for path in replies.glob("*again*")} == {
        "Qwen--Qwen3-4B-Instruct-2507.again-1.json",
        "Qwen--Qwen3-4B-Instruct-2507.again-2.json",
    }
    saved = json.loads((folder / "002.json").read_text(encoding="utf-8"))
    assert saved["settings"]["again"] == 2
    # The first try again: every reply is saved, so nothing is asked.
    run(monkeypatch, "calibrate", *arguments, "--again", "1")
    assert seeds == [1] * 8 + [2] * 8
    assert "8 judgements, 0 new" in capsys.readouterr().out
    run(monkeypatch, "runs", str(folder), "1", "2", "--criterion", "relevant")
    lines = capsys.readouterr().out.splitlines()
    assert "setting again: 1 -> 2" in lines
    assert "relevant, broken: 2" in lines
    row = next(line for line in lines if line.startswith("relevant "))
    # Two answers broken, none fixed: a coin splits two flips that
    # unevenly half the time.
    assert row.split()[4:7] == ["0", "2", "0.500"]


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_calibrate_again_refuses_the_hosted_judge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "calibrate", *arguments, "--hosted", "--again", "1")
    assert str(stopped.value) == (
        "docqa: --again is for the local judge; a hosted judge's replies "
        "are not saved, so every run asks it again"
    )


def test_calibrate_refuses_the_hosted_judge_before_it_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, documents: Path
) -> None:
    # Answering every question takes minutes; a refusal that only needs
    # the options comes first.
    arguments = graded_cases(monkeypatch, tmp_path, documents)

    def answered_first(*args: object, **kwargs: object) -> None:
        raise AssertionError("the questions were answered first")

    monkeypatch.setattr(cli_module, "answer_files", answered_first)
    with pytest.raises(SystemExit, match="--again is for the local judge"):
        run(monkeypatch, "calibrate", *arguments, "--hosted", "--again", "1")


def test_runs_refuses_one_number_a_missing_run_and_another_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="no run number to list, or two"):
        run(monkeypatch, "runs", str(tmp_path), "1")
    with pytest.raises(SystemExit, match="cannot read a run"):
        run(monkeypatch, "runs", str(tmp_path), "1", "2")
    (tmp_path / "001.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="holds a file that is not a run"):
        run(monkeypatch, "runs", str(tmp_path))


def test_versions_refuses_three_files_and_a_file_of_something_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "grades.json"
    other.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="one file or two"):
        run(monkeypatch, "versions", str(other), str(other), str(other))
    with pytest.raises(SystemExit, match="is not a file of versions"):
        run(monkeypatch, "versions", str(other))
    with pytest.raises(SystemExit, match="cannot read"):
        run(monkeypatch, "versions", str(tmp_path / "missing.json"))


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_judge_compares_styles_and_shows_the_scale(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    capsys.readouterr()
    run(
        monkeypatch,
        "judge",
        *arguments,
        "--style",
        "whole",
        "--style",
        "scale",
        "--differ",
    )
    out = capsys.readouterr().out
    whole, scale, *_ = out.split("\n\n")
    # One question, no rubric: it calls both declines good.
    assert whole.splitlines()[1:] == [
        "criterion  person  judge  same  only judge yes  only judge no"
        "  no grade",
        "all four        0      2     0               2              0"
        "         0",
        "  all four, only the judge says yes:",
        "    How many days do I have to return an unused mug?",
        "      judge: nothing in it is wrong.",
        "    complaints email",
        "      judge: nothing in it is wrong.",
    ]
    # Each criterion's disagreement comes with the judge's reason.
    assert "    complaints email\n      judge: it says little.\n" in out
    # Every score is 2, below the pass score: the judge fails all four
    # criteria, and agrees with the person on complete only.
    assert scale.splitlines()[2] == (
        "correct         2      0     0               0              2"
        "         0"
    )
    assert "complete, person no   0  2  0  0  0" in out
    assert "same, passing from  2  3  4  5" in out
    assert "correct             2  0  0  0" in out
    assert "complete            0  2  2  2" in out
    assert out.endswith("10 judgements, 10 new\n")


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_judge_hosted_asks_claude_and_needs_a_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "judge", *arguments, "--hosted")
    assert str(stopped.value).startswith(
        "docqa: ANTHROPIC_API_KEY is not set"
    )
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        prompt = body["messages"][0]["content"]
        grade = "no" if "only: complete." in prompt else "yes"
        return httpx2.Response(
            200,
            json={
                "id": "msg_judge",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [
                    {"type": "text", "text": f"Reason: x\nGrade: {grade}"}
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 300, "output_tokens": 12},
            },
        )

    client = Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr("docqa.cli.anthropic_client", lambda: client)
    capsys.readouterr()
    run(monkeypatch, "judge", *arguments, "--hosted")
    out = capsys.readouterr().out
    assert len(sent) == 8
    assert sent[0]["model"] == "claude-haiku-5-5"
    assert sent[0]["system"].startswith("You grade answers that DocQA")
    assert "complete        0      0     2" in out
    assert out.endswith(
        "judged by claude-haiku-5-5 on the answers of Qwen/Qwen3-1.7B; "
        "8 judgements, 0 new\n"
    )


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_judge_hosted_asks_the_provider_named(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for provider, key in (
        ("google", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ):
        with pytest.raises(SystemExit) as stopped:
            run(
                monkeypatch,
                "judge",
                *arguments,
                "--hosted",
                "--provider",
                provider,
            )
        assert str(stopped.value).startswith(f"docqa: {key} is not set")
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    monkeypatch.setattr(
        "docqa.cli.google_client", lambda: google_client(sent)
    )
    capsys.readouterr()
    run(monkeypatch, "judge", *arguments, "--hosted", "--provider", "google")
    out = capsys.readouterr().out
    # The fake Gemini fails every criterion: 4 calls for each answer.
    assert len(sent) == 8
    assert sent[0]["model"] == "gemini-3.5-flash-lite"
    assert sent[0]["system_instruction"].startswith("You grade answers")
    assert "all four        0      0     2" in out
    assert out.endswith(
        "judged by gemini-3.5-flash-lite on the answers of "
        "Qwen/Qwen3-1.7B; 8 judgements, 0 new\n"
    )
    sent.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-a-test-key")
    monkeypatch.setattr(
        "docqa.cli.openai_client", lambda: openai_client(sent)
    )
    run(monkeypatch, "judge", *arguments, "--hosted", "--provider", "openai")
    out = capsys.readouterr().out
    assert len(sent) == 8
    assert sent[0]["model"] == "gpt-6-luna"
    assert sent[0]["instructions"].startswith("You grade answers")
    assert out.endswith(
        "judged by gpt-6-luna on the answers of Qwen/Qwen3-1.7B; "
        "8 judgements, 0 new\n"
    )


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_judge_names_another_local_judge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    loaded: list[str] = []

    def load(name: str) -> str:
        loaded.append(name)
        return name

    monkeypatch.setattr("docqa.answers.load_splitter", load)
    monkeypatch.setattr("docqa.answers.reply", judge_reply)
    capsys.readouterr()
    run(monkeypatch, "judge", *arguments, "--judge", "ibm-granite/small")
    out = capsys.readouterr().out
    assert loaded == ["ibm-granite/small"]
    assert out.endswith(
        "judged by ibm-granite/small on the answers of Qwen/Qwen3-1.7B; "
        "8 judgements, 8 new\n"
    )
    # Each judge keeps its own replies: the default judge asks anew.
    run(monkeypatch, "judge", *arguments)
    assert capsys.readouterr().out.endswith("8 judgements, 8 new\n")
    saved = documents / ".docqa" / "answers"
    assert (saved / "ibm-granite--small.json").is_file()
    # --judge is for the local judge, --provider for a hosted one.
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "judge", *arguments, "--judge", "x", "--hosted")
    assert "--judge names a local judge" in str(stopped.value)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "judge", *arguments, "--provider", "openai")
    assert "--provider picks a hosted judge" in str(stopped.value)


def faithful_reply(
    generator: object,
    prompt: str,
    max_tokens: int,
    system: str = "",
    seed: int | None = None,
) -> str:
    """A stand-in checker: one claim for the mug question, none for the
    other, and every claim not stated; the judge's faithful grade is
    yes, and DocQA's own prompts are answered as answered does."""
    if prompt.startswith("List the claims"):
        if "unused mug" in prompt:
            return "- The shop takes returns for 60 days."
        return "- none"
    if prompt.startswith("Is the claim supported"):
        return (
            "Reason: no passage gives a number of days.\nVerdict: not stated"
        )
    return judge_reply(generator, prompt, max_tokens, system)


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_faithful_checks_claim_by_claim_against_the_grades(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    asked: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        asked.append(prompt)
        return faithful_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.reply", reply)
    capsys.readouterr()
    run(monkeypatch, "faithful", *arguments, "--differ")
    assert capsys.readouterr().out.splitlines() == [
        "faithful        person  judge  same  only judge yes  only judge no"
        "  no grade",
        "whole answer         2      2     2               0              0"
        "         0",
        "claim by claim       2      1     1               0              1"
        "         0",
        "",
        "claims  supported  contradicted  not stated  no verdict",
        "1               0             0           1           0",
        "",
        "mean share of supported claims: 0.00 over 1 answers with claims",
        "answers with a claim not supported: 1 of 2",
        "",
        "claim by claim, only the judge says no:",
        "  How many days do I have to return an unused mug?",
        "    not stated: The shop takes returns for 60 days.",
        "      checker: no passage gives a number of days.",
        "",
        "checked by Qwen/Qwen3-4B-Instruct-2507 on the answers of "
        "Qwen/Qwen3-1.7B; 5 calls, 5 new",
    ]
    # Two calls per answer (the judge's whole grade and the split), one
    # per claim; a second run reads them all back.
    assert len(asked) == 5
    run(monkeypatch, "faithful", *arguments)
    assert capsys.readouterr().out.endswith("5 calls, 0 new\n")
    assert len(asked) == 5


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_faithful_hosted_asks_claude_and_needs_a_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = graded_cases(monkeypatch, tmp_path, documents)
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "faithful", *arguments, "--hosted")
    assert str(stopped.value).startswith(
        "docqa: ANTHROPIC_API_KEY is not set"
    )
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        prompt = body["messages"][0]["content"]
        text = faithful_reply(None, prompt, body["max_tokens"])
        return httpx2.Response(
            200,
            json={
                "id": "msg_faithful",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 300, "output_tokens": 12},
            },
        )

    client = Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr("docqa.cli.anthropic_client", lambda: client)
    capsys.readouterr()
    run(monkeypatch, "faithful", *arguments, "--hosted")
    out = capsys.readouterr().out
    assert len(sent) == 5
    assert sent[0]["model"] == "claude-haiku-5-5"
    systems = {body["system"][:30] for body in sent}
    assert systems == {
        "You grade answers that DocQA, ",
        "You check answers that DocQA, ",
    }
    assert "claim by claim       2      1     1" in out
    assert out.endswith(
        "checked by claude-haiku-5-5 on the answers of Qwen/Qwen3-1.7B; "
        "5 calls, 0 new\n"
    )


def abstain_reply(
    generator: object,
    prompt: str,
    max_tokens: int,
    system: str = "",
    seed: int | None = None,
) -> str:
    """A stand-in judge of stances: an answer that holds "I don't know"
    declines, any other answers; DocQA's own prompts are answered as
    answered does."""
    if prompt.startswith("Does this answer answer"):
        if "I don't know" in prompt.split("<answer>")[1]:
            return "Reason: it says it does not know.\nStance: decline"
        return "Reason: it gives a number of days.\nStance: answer"
    if "I don't know" in f"{system}{prompt}":
        return "I don't know."
    return "You have 60 days\n[1]."


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_abstain_counts_answers_by_what_docqa_should_have_done(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    no_answer = tmp_path / "no_answer.json"
    no_answer.write_text(json.dumps([{"question": "Do you sell coffee?"}]))
    asked: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        asked.append(prompt)
        # The complaints question's passage is not among the three the
        # stand-in reranker finds, so DocQA should decline it. The mug
        # question's stance is set apart from its words, so the two
        # differ once.
        if prompt.startswith("Does this answer") and "unused mug" in prompt:
            return (
                "Reason: it reads the answer, not only its words.\n"
                "Stance: part"
            )
        return abstain_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    arguments = [str(cases), str(no_answer), "--local"]
    arguments += ["--documents", str(documents)]
    capsys.readouterr()
    run(monkeypatch, "abstain", *arguments, "--differ")
    assert capsys.readouterr().out.splitlines() == [
        "should   answer  part  decline  no stance",
        "answer        0     1        0          0",
        "part          0     0        0          0",
        "decline       0     0        2          0",
        "",
        "right: answered 0, answered the part 0, declined 2",
        "wrong: refused 0, part refused 1, gap filled 0, invented 0",
        '"I don\'t know" in the exact words and the judge\'s "decline": '
        "same on 2 of 3",
        "",
        "part refused:",
        "  How many days do I have to return an unused mug?",
        "    should answer, did part",
        "    answer: I don't know.",
        "    judge: it reads the answer, not only its words.",
        "",
        "the exact words and the judge differ:",
        "  How many days do I have to return an unused mug?",
        "    should answer, did part",
        "    answer: I don't know.",
        "    judge: it reads the answer, not only its words.",
        "",
        "judged by Qwen/Qwen3-4B-Instruct-2507 on the answers of "
        "Qwen/Qwen3-1.7B; 3 calls, 3 new",
    ]
    # Three answers and three stances; a second run reads them all back.
    assert len(asked) == 6
    run(monkeypatch, "abstain", *arguments)
    assert capsys.readouterr().out.endswith("3 calls, 0 new\n")
    assert len(asked) == 6


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_abstain_hosted_asks_claude_and_needs_a_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "abstain", *arguments, "--hosted")
    assert str(stopped.value).startswith(
        "docqa: ANTHROPIC_API_KEY is not set"
    )
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        prompt = body["messages"][0]["content"]
        text = abstain_reply(None, prompt, body["max_tokens"])
        return httpx2.Response(
            200,
            json={
                "id": "msg_abstain",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 120, "output_tokens": 14},
            },
        )

    client = Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr("docqa.cli.anthropic_client", lambda: client)
    capsys.readouterr()
    run(monkeypatch, "abstain", *arguments, "--hosted")
    out = capsys.readouterr().out
    assert len(sent) == 2
    assert sent[0]["model"] == "claude-haiku-5-5"
    assert sent[0]["system"].startswith("You read answers that DocQA, ")
    assert "answer        0     0        1          0" in out
    assert out.endswith(
        "judged by claude-haiku-5-5 on the answers of Qwen/Qwen3-1.7B; "
        "2 calls, 0 new\n"
    )


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_abstain_hosted_asks_the_provider_named(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "abstain",
            *arguments,
            "--hosted",
            "--provider",
            "openai",
        )
    assert str(stopped.value).startswith("docqa: OPENAI_API_KEY is not set")
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    monkeypatch.setattr(
        "docqa.cli.google_client", lambda: google_client(sent)
    )
    capsys.readouterr()
    run(
        monkeypatch, "abstain", *arguments, "--hosted", "--provider", "google"
    )
    out = capsys.readouterr().out
    # The fake Gemini replies with a grade, not a stance: no stance twice.
    assert len(sent) == 2
    assert sent[0]["model"] == "gemini-3.5-flash-lite"
    assert sent[0]["system_instruction"].startswith("You read answers")
    assert "answer        0     0        0          1" in out
    assert out.endswith(
        "judged by gemini-3.5-flash-lite on the answers of "
        "Qwen/Qwen3-1.7B; 2 calls, 0 new\n"
    )
    sent.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-a-test-key")
    monkeypatch.setattr(
        "docqa.cli.openai_client", lambda: openai_client(sent)
    )
    run(
        monkeypatch, "abstain", *arguments, "--hosted", "--provider", "openai"
    )
    out = capsys.readouterr().out
    assert len(sent) == 2
    assert sent[0]["model"] == "gpt-6-luna"
    assert sent[0]["instructions"].startswith("You read answers")
    assert out.endswith(
        "judged by gpt-6-luna on the answers of Qwen/Qwen3-1.7B; "
        "2 calls, 0 new\n"
    )


@pytest.mark.usefixtures("fake_model", "answered", "fake_reranker")
def test_abstain_names_another_local_judge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    loaded: list[str] = []

    def load(name: str) -> str:
        loaded.append(name)
        return name

    monkeypatch.setattr("docqa.answers.load_splitter", load)
    monkeypatch.setattr("docqa.answers.reply", abstain_reply)
    capsys.readouterr()
    run(monkeypatch, "abstain", *arguments, "--judge", "ibm-granite/small")
    out = capsys.readouterr().out
    # DocQA's own answers still come from its model; only the judge moves.
    assert loaded == ["Qwen/Qwen3-1.7B", "ibm-granite/small"]
    assert out.endswith(
        "judged by ibm-granite/small on the answers of Qwen/Qwen3-1.7B; "
        "2 calls, 2 new\n"
    )
    saved = documents / ".docqa" / "answers"
    assert (saved / "ibm-granite--small.json").is_file()
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "abstain", *arguments, "--judge", "x", "--hosted")
    assert "--judge names a local judge" in str(stopped.value)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "abstain", *arguments, "--provider", "openai")
    assert "--provider picks a hosted judge" in str(stopped.value)


def pairwise_reply(
    generator: object,
    prompt: str,
    max_tokens: int,
    system: str = "",
    seed: int | None = None,
) -> str:
    """A stand-in for both models: the judge picks the answer that gives
    a number of days, and reads stances as abstain_reply does; the parts
    prompt answers the mug question, the docqa prompt declines it."""
    if prompt.startswith("Which answer is better"):
        if "60 days" in prompt.split("Answer B:")[1]:
            return "Reason: B gives the number of days.\nBetter: B"
        return "Reason: A gives the number of days.\nBetter: A"
    if prompt.startswith("Does this answer answer"):
        return abstain_reply(generator, prompt, max_tokens, system)
    if "about the rest" in prompt and "unused mug" in prompt:
        return "You have 60 days [1]."
    return "I don't know."


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_counts_the_pairs_each_prompt_won(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    no_answer = tmp_path / "no_answer.json"
    no_answer.write_text(json.dumps([{"question": "Do you sell coffee?"}]))
    asked: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        asked.append(prompt)
        return pairwise_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", reply)
    arguments = [str(cases), str(no_answer), "--local"]
    arguments += ["--documents", str(documents)]
    capsys.readouterr()
    run(monkeypatch, "pairwise", *arguments, "--differ")
    assert capsys.readouterr().out.splitlines() == [
        "       new better  old better  tie  same answer  no pick",
        "pairs           1           0    0            2        0",
        "",
        "parts wins 100% of the pairs one side won (1 of 1) against docqa",
        "",
        "new:",
        "  How many days do I have to return an unused mug?",
        "    old (A): I don't know.",
        "    new (B): You have 60 days [1].",
        "    judge: B gives the number of days.",
        "",
        "judged by Qwen/Qwen3-4B-Instruct-2507 on the answers of "
        "Qwen/Qwen3-1.7B; 1 calls, 1 new",
    ]
    # Six answers and one pick: the two pairs with the same answer twice
    # ask the judge nothing.
    assert len(asked) == 7
    preferences = tmp_path / "preferences.json"
    preferences.write_text(
        json.dumps(
            [
                {
                    "question": "How many days do I have to return an "
                    "unused mug?",
                    "old": "I don't know.",
                    "new": "You have 60 days [1].",
                    "better": "new",
                    "note": "the passage gives the days",
                },
                {
                    "question": "Do you sell coffee?",
                    "old": "I don't know.",
                    "new": "I don't know.",
                    "better": "tie",
                },
            ]
        )
    )
    capsys.readouterr()
    run(
        monkeypatch, "pairwise", *arguments, "--preferences", str(preferences)
    )
    out = capsys.readouterr().out
    assert (
        "preferences  judge new  judge old  judge tie  no pick\n"
        "new                  1          0          0        0\n"
        "old                  0          0          0        0\n"
        "tie                  0          0          0        0\n"
        "the judge and the preferences: same on 1 of 1 pairs\n"
    ) in out
    assert out.endswith("1 calls, 0 new\n")
    assert len(asked) == 7
    preferences.write_text(
        json.dumps(
            [{**json.loads(preferences.read_text())[0], "better": "B"}]
        )
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "pairwise",
            *arguments,
            "--preferences",
            str(preferences),
        )
    assert str(stopped.value).startswith(
        f"docqa: {preferences}: better must be old, new or tie"
    )


def test_pairwise_refuses_the_same_prompt_twice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "pairwise",
            str(tmp_path / "cases.json"),
            "--old",
            "docqa",
            "--new",
            "docqa",
        )
    assert str(stopped.value) == "docqa: --old and --new name the same prompt"


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_both_orders_counts_flips_and_the_place_picked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)

    def second_always(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        # A judge that always picks the second answer, whatever it says.
        if prompt.startswith("Which answer is better"):
            return "Reason: B reads better.\nBetter: B"
        return pairwise_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", second_always)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    capsys.readouterr()
    run(monkeypatch, "pairwise", *arguments, "--both-orders", "--differ")
    assert capsys.readouterr().out.splitlines() == [
        "       new better  old better  tie  flipped  same answer  no pick",
        "pairs           0           0    0        1            1        0",
        "",
        "neither side won a pair",
        "",
        "old as A / new as A  A  B  tie  no pick",
        "A                    0  0    0        0",
        "B                    0  1    0        0",
        "tie                  0  0    0        0",
        "none                 0  0    0        0",
        "picked the same place both times: 1 of 1 pairs (A both times 0, "
        "B both times 1)",
        "",
        "flipped:",
        "  How many days do I have to return an unused mug?",
        "    old: I don't know.",
        "    new: You have 60 days [1].",
        "    old as A, picked B: B reads better.",
        "    new as A, picked B: B reads better.",
        "",
        "judged by Qwen/Qwen3-4B-Instruct-2507 on the answers of "
        "Qwen/Qwen3-1.7B; 2 calls, 2 new",
    ]


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_pads_the_new_answers_of_the_same_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    asked: list[str] = []

    def longer_wins(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        if prompt.startswith("Which answer is better"):
            asked.append(prompt)
            first, second = prompt.split("Answer B:")
            if len(second) > len(first.split("Answer A:")[1]):
                return "Reason: B says more.\nBetter: B"
            return "Reason: A says more.\nBetter: A"
        return pairwise_reply(generator, prompt, max_tokens, system)

    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", longer_wins)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    arguments += ["--old", "docqa", "--new", "docqa", "--pad"]
    capsys.readouterr()
    run(monkeypatch, "pairwise", *arguments, "--both-orders")
    out = capsys.readouterr().out
    # Both answers are "I don't know." and the padded copy always wins:
    # length alone decided both pairs, in both orders.
    assert "pairs           2           0    0        0" in out
    assert "docqa, padded wins 100% of the pairs one side won (2 of 2)" in out
    assert "old: docqa; new: docqa, padded\n" in out
    assert len(asked) == 4
    assert all(PADDING_BEFORE in prompt for prompt in asked)


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_answers_with_two_models_and_names_the_judge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    loaded: list[str] = []
    judged_by: list[object] = []

    def load(name: str = "") -> str:
        loaded.append(name)
        return name

    def by_model(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        if prompt.startswith("Which answer is better"):
            judged_by.append(generator)
            return pairwise_reply(generator, prompt, max_tokens, system)
        if generator == "maker/big" and "unused mug" in prompt:
            return "You have 60 days [1]."
        return "I don't know."

    monkeypatch.setattr("docqa.answers.load_splitter", load)
    monkeypatch.setattr("docqa.answers.reply", by_model)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    arguments += ["--old", "docqa", "--new", "docqa"]
    arguments += ["--new-model", "maker/big", "--judge", "other/judge"]
    capsys.readouterr()
    run(monkeypatch, "pairwise", *arguments)
    out = capsys.readouterr().out
    assert "pairs           1           0    0            1        0" in out
    assert out.endswith(
        "old: docqa; new: docqa (big)\n"
        "judged by other/judge on the answers of Qwen/Qwen3-1.7B and "
        "maker/big; 1 calls, 1 new\n"
    )
    assert judged_by == ["other/judge"]
    assert "maker/big" in loaded
    assert (documents / ".docqa" / "answers" / "maker--big.json").is_file()


def test_pairwise_searches_first_when_another_model_answers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
) -> None:
    # A model of 4 billion parameters beside E5 and the reranker does not
    # fit in 16 GB: every search must be done, and their memory given
    # back, before any model that answers is loaded.
    import docqa.compare

    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    events: list[str] = []
    real_search = docqa.compare.reranked_search

    def counted_search(*arguments: Any) -> Any:
        search = real_search(*arguments)

        def counted(question: str) -> Any:
            events.append("search")
            return search(question)

        return counted

    def load(name: str = "") -> str:
        events.append(f"load {name}")
        return name

    monkeypatch.setattr("docqa.compare.reranked_search", counted_search)
    monkeypatch.setattr(
        "docqa.answers.free_memory", lambda: events.append("free")
    )
    monkeypatch.setattr("docqa.answers.load_splitter", load)
    monkeypatch.setattr("docqa.answers.reply", pairwise_reply)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    arguments += ["--old", "docqa", "--new", "docqa"]
    arguments += ["--old-model", "maker/one", "--new-model", "maker/two"]
    run(monkeypatch, "pairwise", *arguments)
    first_load = next(
        number
        for number, event in enumerate(events)
        if event.startswith("load")
    )
    # Two questions, each searched once for both prompts.
    assert events[:3] == ["search", "search", "free"]
    assert first_load > 2
    assert "search" not in events[first_load:]


def test_pairwise_models_need_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "pairwise",
            str(tmp_path / "cases.json"),
            "--new-model",
            "maker/big",
        )
    assert str(stopped.value) == (
        "docqa: --old-model and --new-model need --local"
    )


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_hosted_asks_claude_and_needs_a_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", pairwise_reply)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "pairwise", *arguments, "--hosted")
    assert str(stopped.value).startswith(
        "docqa: ANTHROPIC_API_KEY is not set"
    )
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        prompt = body["messages"][0]["content"]
        text = pairwise_reply(None, prompt, body["max_tokens"])
        return httpx2.Response(
            200,
            json={
                "id": "msg_pairwise",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 400, "output_tokens": 16},
            },
        )

    client = Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr("docqa.cli.anthropic_client", lambda: client)
    capsys.readouterr()
    run(monkeypatch, "pairwise", *arguments, "--hosted")
    out = capsys.readouterr().out
    assert len(sent) == 1
    assert sent[0]["model"] == "claude-haiku-5-5"
    assert sent[0]["system"].startswith("You compare two answers that DocQA")
    assert "pairs           1           0    0            1        0" in out
    assert out.endswith(
        "judged by claude-haiku-5-5 on the answers of Qwen/Qwen3-1.7B; "
        "1 calls, 0 new\n"
    )


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_hosted_asks_the_provider_named(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    monkeypatch.setattr("docqa.answers.load_splitter", lambda name="": None)
    monkeypatch.setattr("docqa.answers.reply", pairwise_reply)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "pairwise",
            *arguments,
            "--hosted",
            "--provider",
            "google",
        )
    assert str(stopped.value).startswith("docqa: GEMINI_API_KEY is not set")
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    monkeypatch.setattr(
        "docqa.cli.google_client", lambda: google_client(sent)
    )
    capsys.readouterr()
    run(
        monkeypatch,
        "pairwise",
        *arguments,
        "--hosted",
        "--provider",
        "google",
    )
    out = capsys.readouterr().out
    # The fake Gemini replies with a grade, not a pick: one pair, no pick.
    assert len(sent) == 1
    assert sent[0]["model"] == "gemini-3.5-flash-lite"
    assert sent[0]["system_instruction"].startswith("You compare two")
    assert "pairs           0           0    0            1        1" in out
    assert out.endswith(
        "judged by gemini-3.5-flash-lite on the answers of "
        "Qwen/Qwen3-1.7B; 1 calls, 0 new\n"
    )
    sent.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-a-test-key")
    monkeypatch.setattr(
        "docqa.cli.openai_client", lambda: openai_client(sent)
    )
    run(
        monkeypatch,
        "pairwise",
        *arguments,
        "--hosted",
        "--provider",
        "openai",
    )
    out = capsys.readouterr().out
    assert len(sent) == 1
    assert sent[0]["model"] == "gpt-6-luna"
    assert sent[0]["instructions"].startswith("You compare two")
    assert out.endswith(
        "judged by gpt-6-luna on the answers of Qwen/Qwen3-1.7B; "
        "1 calls, 0 new\n"
    )


@pytest.mark.usefixtures("fake_model", "fake_reranker")
def test_pairwise_names_another_local_judge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    arguments = [str(cases), "--local", "--documents", str(documents)]
    loaded: list[str] = []

    def load(name: str = "") -> str:
        loaded.append(name)
        return name

    monkeypatch.setattr("docqa.answers.load_splitter", load)
    monkeypatch.setattr("docqa.answers.reply", pairwise_reply)
    capsys.readouterr()
    run(monkeypatch, "pairwise", *arguments, "--judge", "ibm-granite/small")
    out = capsys.readouterr().out
    # Both prompts' answers still come from DocQA's model; only the judge
    # moves, and its replies are saved under its own name.
    assert loaded == ["Qwen/Qwen3-1.7B", "ibm-granite/small"]
    assert "pairs           1           0    0            1        0" in out
    assert out.endswith(
        "judged by ibm-granite/small on the answers of Qwen/Qwen3-1.7B; "
        "1 calls, 1 new\n"
    )
    saved = documents / ".docqa" / "answers"
    assert (saved / "ibm-granite--small.json").is_file()
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "pairwise", *arguments, "--judge", "x", "--hosted")
    assert "--judge names a local judge" in str(stopped.value)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "pairwise", *arguments, "--provider", "openai")
    assert "--provider picks a hosted judge" in str(stopped.value)


def test_compare_saves_the_first_settings_scores_for_the_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    cases = tmp_path / "cases.json"
    write_two_cases(cases)
    saved = tmp_path / "scores.json"
    capsys.readouterr()
    run(
        monkeypatch,
        "compare",
        str(cases),
        "--documents",
        str(documents),
        "--setting",
        "keywords",
        "--setting",
        "bm25",
        "--save",
        str(saved),
    )
    assert f"scores of keywords: {saved}" in capsys.readouterr().out
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data["setting"] == "keywords"
    assert data["scores"]["found"] == 1
    assert data["scores"]["recall@3"] == 0.5
    assert set(data["scores"]) == {
        "found",
        "recall@3",
        "nDCG@3",
        "MRR",
        "recall@10",
    }
    assert data["cases"] == {
        "How many days do I have to return an unused mug?": 1.0,
        "complaints email": 0.0,
    }


def write_scores(path: Path, recall: float, **cases: float) -> Path:
    path.write_text(
        json.dumps(
            {
                "setting": "rerank",
                "scores": {"recall@3": recall, "MRR": 0.89},
                "cases": cases,
            }
        )
    )
    return path


def write_gate_thresholds(path: Path) -> Path:
    path.write_text(
        '["recall@3"]\nfloor = 0.9\ndrop = 0\n\n[MRR]\nfloor = 0.8\n'
    )
    return path


def test_gate_fails_a_change_that_lost_a_question_and_exits_with_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = write_scores(tmp_path / "base.json", 0.97, a=1.0, b=1.0)
    head = write_scores(tmp_path / "head.json", 0.93, a=1.0, b=0.0)
    thresholds = write_gate_thresholds(tmp_path / "thresholds.toml")
    comment = tmp_path / "gate.md"
    # Exit code 1 is what turns the check red on the pull request.
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "gate",
            str(base),
            str(head),
            "--thresholds",
            str(thresholds),
            "--markdown",
            str(comment),
        )
    assert stopped.value.code == 1
    assert capsys.readouterr().out.splitlines() == [
        "score      base   head  change  floor  drop  result",
        "recall@3   0.97   0.93   -0.04   0.90  0.00  fail: dropped 0.04, "
        "more than 0.00",
        "MRR        0.89   0.89   +0.00   0.80     -  pass",
        "lost: 1",
        "  b",
        "gate: fail, 1 of 2 scores",
    ]
    assert comment.read_text(encoding="utf-8").startswith(
        "### DocQA evals: fail\n"
    )


def test_gate_passes_a_change_that_meets_every_threshold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = write_scores(tmp_path / "base.json", 0.93, a=0.0)
    head = write_scores(tmp_path / "head.json", 0.97, a=1.0)
    thresholds = write_gate_thresholds(tmp_path / "thresholds.toml")
    run(
        monkeypatch,
        "gate",
        str(base),
        str(head),
        "--thresholds",
        str(thresholds),
    )
    out = capsys.readouterr().out.splitlines()
    assert out[-3:] == ["gained: 1", "  a", "gate: pass, 2 of 2 scores"]


def test_gate_fails_a_criterion_the_judge_left_without_a_kappa(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A criterion with no kappa (the judge and the labels said yes to every
    # answer the judge graded) is null in the run. The gate printed the
    # table with a format that needs a number, and stopped with a TypeError
    # instead of failing the score.
    def write_run(path: Path, correct: float | None) -> Path:
        scores = {"correct": {"kappa": correct}, "faithful": {"kappa": 0.0}}
        path.write_text(json.dumps({"scores": scores, "answers": []}))
        return path

    base = write_run(tmp_path / "001.json", 0.67)
    head = write_run(tmp_path / "002.json", None)
    thresholds = tmp_path / "thresholds.toml"
    thresholds.write_text(
        "[correct]\ndrop = 0.15\n\n[faithful]\ndrop = 0.15\n"
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "gate",
            str(base),
            str(head),
            "--thresholds",
            str(thresholds),
        )
    assert stopped.value.code == 1
    assert capsys.readouterr().out.splitlines() == [
        "score      base   head  change  floor  drop  result",
        "correct    0.67      -       -      -  0.15  fail: no score in the "
        "head",
        "faithful   0.00   0.00   +0.00      -  0.15  pass",
        "gate: fail, 1 of 2 scores",
    ]


def test_gate_refuses_thresholds_that_name_no_score_of_the_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = write_scores(tmp_path / "base.json", 0.97)
    thresholds = tmp_path / "thresholds.toml"
    thresholds.write_text("[faithful]\ndrop = 0.15\n")
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "gate",
            str(base),
            str(base),
            "--thresholds",
            str(thresholds),
        )
    assert str(stopped.value.code).startswith(
        f"docqa: no threshold in {thresholds} names a score"
    )


def test_gate_names_a_mistake_in_the_thresholds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = write_scores(tmp_path / "base.json", 0.97)
    thresholds = tmp_path / "thresholds.toml"
    thresholds.write_text("[MRR]\nflor = 0.8\n")
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "gate",
            str(base),
            str(base),
            "--thresholds",
            str(thresholds),
        )
    assert stopped.value.code == f"docqa: {thresholds}: MRR has flor"


def test_eval_model_needs_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cases = tmp_path / "cases.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "eval", str(cases), "--model", "Qwen/Qwen3-0.6B")
    assert stopped.value.code == (
        "docqa: --model names a local model; add --local"
    )


def test_eval_bits_needs_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cases = tmp_path / "cases.json"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "eval", str(cases), "--bits", "4")
    assert stopped.value.code == (
        "docqa: --bits rounds a local model's weights; add --local"
    )


def test_a_local_answerer_rounds_the_weights_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_model(tied=True)
    layer = model.model.layers[0].mlp.down_proj.weight
    before = layer.clone()
    monkeypatch.setattr(
        "docqa.context.load_generator",
        lambda name, dtype="float32": (None, model),
    )
    cli_module.answerer(True)
    assert torch.equal(layer, before)
    cli_module.answerer(True, bits=4, group=128)
    assert not torch.equal(layer, before)
    assert len(set(layer[0, :128].tolist())) <= 15


def test_a_local_answerer_loads_the_model_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[tuple[str, str]] = []

    def fake_load(name: str, dtype: str = "float32") -> Any:
        loaded.append((name, dtype))
        return None

    monkeypatch.setattr("docqa.context.load_generator", fake_load)
    cli_module.answerer(True, model="microsoft/Phi-4-mini-instruct")
    cli_module.answerer(True)
    assert loaded == [
        ("microsoft/Phi-4-mini-instruct", "bfloat16"),
        ("Qwen/Qwen3-1.7B", "bfloat16"),
    ]


def test_models_lists_every_model_with_its_licence_and_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "models")
    printed = capsys.readouterr().out
    lines = printed.splitlines()
    assert lines[0].split() == ["model", "licence", "billion", "GB"]
    qwen = lines.index(next(line for line in lines if "Qwen3-1.7B" in line))
    assert lines[qwen].split() == [
        "Qwen/Qwen3-1.7B",
        "apache-2.0",
        "2.03",
        "4.06",
    ]
    assert lines[qwen + 1].strip() == "answers (default), rewriting, routing"
    assert "page search (compared); licence reviewed" in printed
    assert "; a copy of Qwen/Qwen3-0.6B" in printed
    assert max(len(line) for line in lines) <= 78
    assert lines[-1] == "31 models, every licence permissive or reviewed"


def test_models_stops_on_a_licence_nobody_reviewed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unread = OpenModel("meta-llama/Example", "answers", "llama3.2", 10)
    monkeypatch.setattr(cli_module, "MODELS", (*MODELS, unread))
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "models")
    assert stopped.value.code == (
        "docqa: meta-llama/Example: llama3.2 is not permissive; review it"
    )


def test_eval_save_needs_a_local_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "eval",
            "cases.json",
            "--save",
            str(tmp_path / "run.json"),
        )
    assert stopped.value.code == (
        "docqa: --save keeps a local model's answers; add --local or "
        "--server and leave out --search-only"
    )


def test_swap_puts_two_saved_runs_side_by_side(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    questions = [f"question {number}" for number in range(4)]
    save_results(
        tmp_path / "small.json",
        "Qwen/Qwen3-0.6B",
        [
            CaseResult(question, True, given, False)
            for question, given in zip(
                questions, [True, False, False, True], strict=True
            )
        ],
    )
    save_results(
        tmp_path / "large.json",
        "Qwen/Qwen3-1.7B",
        [CaseResult(question, True, True, True) for question in questions],
    )
    run(
        monkeypatch,
        "swap",
        str(tmp_path / "small.json"),
        str(tmp_path / "large.json"),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [
        "first:  Qwen/Qwen3-0.6B, 16 bits",
        "second: Qwen/Qwen3-1.7B, 16 bits",
    ]
    assert lines[3].split()[:9] == [
        "given",
        "2",
        "of",
        "4",
        "4",
        "of",
        "4",
        "+0.50",
        "2",
    ]
    assert lines[4].split()[:10] == [
        "whole",
        "0",
        "of",
        "4",
        "4",
        "of",
        "4",
        "+1.00",
        "4",
        "0",
    ]
    assert lines[5].startswith("fixed: right only with the second model")
    assert max(len(line) for line in lines) <= 78


def test_swap_names_how_each_run_kept_its_weights(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    results = [CaseResult("one", True, True, True)]
    save_results(tmp_path / "full.json", "Qwen/Qwen3-1.7B", results)
    save_results(
        tmp_path / "small.json",
        "Qwen/Qwen3-1.7B",
        results,
        "4 bits, groups of 128",
    )
    run(
        monkeypatch,
        "swap",
        str(tmp_path / "full.json"),
        str(tmp_path / "small.json"),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [
        "first:  Qwen/Qwen3-1.7B, 16 bits",
        "second: Qwen/Qwen3-1.7B, 4 bits, groups of 128",
    ]


def test_quantise_prints_the_memory_and_the_error_of_each_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = tiny_model(tied=True)
    before = [parameter.clone() for parameter in model.parameters()]
    monkeypatch.setattr(
        "docqa.context.load_generator",
        lambda name, dtype="float32": (None, model),
    )
    run(monkeypatch, "quantise", "--model", "Qwen/Qwen3-1.7B")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Qwen/Qwen3-1.7B: ")
    assert [line.split("  ")[0] for line in lines[2:6]] == [
        "16 bits",
        "8 bits, groups of 128",
        "4 bits, groups of 128",
        "4 bits, one scale a row",
    ]
    assert lines[1].split() == ["weights", "GB", "error"]
    assert lines[2].split()[-1] == "-"
    assert all(line.endswith("%") for line in lines[3:6])
    assert lines[-1].startswith("error: ")
    assert max(len(line) for line in lines) <= 78
    after = list(model.parameters())
    assert all(
        torch.equal(old, new) for old, new in zip(before, after, strict=True)
    )


def test_swap_stops_when_the_runs_asked_different_questions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    save_results(
        tmp_path / "one.json", "a/b", [CaseResult("one", True, True, True)]
    )
    save_results(
        tmp_path / "two.json", "c/d", [CaseResult("two", True, True, True)]
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "swap",
            str(tmp_path / "one.json"),
            str(tmp_path / "two.json"),
        )
    assert stopped.value.code == (
        "docqa: the two runs did not ask the same questions"
    )


def fit_of(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give docqa fit Qwen3 1.7B's numbers without a download."""
    weights = Shrunk(16, GROUP, 0, 0, 1_720_000_000, 0.0)
    context = Context(layers=28, heads=8, size=128, longest=40_960)
    monkeypatch.setattr(
        "docqa.fit.read_model", lambda name, bits, group: (weights, context)
    )


def test_fit_prints_the_sum_and_the_room(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fit_of(monkeypatch)
    run(monkeypatch, "fit", "--free", "10", "--users", "4")
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].endswith("= 114,688 bytes")
    assert [line.split()[-1] for line in lines[3:7]] == [
        "3.44",
        "0.37",
        "3.81",
        "10.00",
    ]
    assert lines[-2:] == ["room for 71 at once, 800 tokens each", "it fits"]
    assert max(len(line) for line in lines) <= 78


def test_fit_stops_when_the_users_do_not_fit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fit_of(monkeypatch)
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            *("fit", "--free", "10", "--users", "4", "--tokens", "40000"),
        )
    assert stopped.value.code == "docqa: it does not fit: 11.79 GB short"
    assert "room for 1 at once" in capsys.readouterr().out


def test_fit_refuses_a_conversation_longer_than_the_model_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_of(monkeypatch)
    with pytest.raises(SystemExit, match="holds at most 40,960 tokens"):
        run(monkeypatch, "fit", "--free", "10", "--tokens", "50000")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ValueError("it has odd layers"), "cannot work out a/b: it has odd"),
        (OSError("no such model"), "cannot read the config of a/b"),
    ],
)
def test_fit_says_why_it_cannot_read_a_model(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    def refuse(name: str, bits: int, group: int) -> None:
        raise error

    monkeypatch.setattr("docqa.fit.read_model", refuse)
    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, "fit", "--free", "10", "--model", "a/b")


def test_speed_times_each_count_of_users(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    capsys.readouterr()
    monkeypatch.setattr(
        "docqa.context.load_generator",
        lambda name, dtype="float32": (None, tiny_model(tied=True)),
    )
    monkeypatch.setattr(
        "docqa.context.chat_text", lambda generator, messages: "a prompt"
    )
    asked: list[int] = []

    def timed(generator: object, text: str, users: int, tokens: int) -> Speed:
        asked.append(users)
        return Speed(users, 300, 1.0, 2.0, tokens, 34_000_000 * users)

    monkeypatch.setattr("docqa.fit.measure_speed", timed)
    run(
        monkeypatch,
        *("speed", "--users", "1", "4", "--tokens", "41"),
        *("--device", "cpu", "--documents", str(tmp_path)),
    )
    lines = capsys.readouterr().out.splitlines()
    # The first run only warms the device up.
    assert asked == [1, 1, 4]
    assert "on cpu: 300 tokens read and 41 written" in lines[0]
    assert lines[2].split() == [
        *("1", "1.0", "s", "20.0", "20.0", "3.0", "s", "0.03", "GB")
    ]
    assert lines[3].split()[4] == "80.0"


ADDRESS = "http://127.0.0.1:9931"
SERVED = ServedModel("ggml-org/Qwen3-1.7B-GGUF", "Q4_K_M", 4096)


def test_eval_server_answers_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for other in ("--local", "--search-only"):
        with pytest.raises(SystemExit) as stopped:
            run(monkeypatch, "eval", "c.json", "--server", ADDRESS, other)
        assert stopped.value.code == (
            "docqa: --server answers with the model the server runs; leave "
            "out --local and --search-only"
        )


def test_eval_stops_before_it_loads_anything_when_no_server_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def nobody(client: object) -> ServedModel:
        raise ServerError("no server answers")

    monkeypatch.setattr(cli_module, "served_model", nobody)
    # The cases' file does not exist: the server is asked before it is read.
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "eval", "missing.json", "--server", ADDRESS)
    assert stopped.value.code == "docqa: no server answers"


def test_speed_server_prints_each_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    capsys.readouterr()
    monkeypatch.setattr(cli_module, "served_model", lambda client: SERVED)
    monkeypatch.setattr(cli_module, "ask_server", lambda *arguments: "Hello.")
    monkeypatch.setattr(
        cli_module,
        "measure_server",
        lambda client, model, prompt, tokens: Speed(
            1, 299, 0.2, 0.4, tokens, 0
        ),
    )
    speed = ("speed", "--server", ADDRESS, "--documents", str(tmp_path))
    run(monkeypatch, *speed)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M: 299 tokens read and 40 written"
    )
    assert lines[1] == "memory reserved for 4,096 tokens of context"
    assert lines[3].split() == ["1", "0.2", "s", "97.5", "0.6", "s"]
    assert len(lines) == 6
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, *speed, "--device", "cpu")
    assert "leave out --model and --device" in str(stopped.value.code)


def test_load_prints_what_the_users_waited(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    capsys.readouterr()
    case = {
        "question": "One?",
        "kind": "plain",
        "passages": [{"source": "a.md", "heading": "A"}],
        "must": ["One"],
    }
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([case, {**case, "question": "Two?"}]))
    monkeypatch.setattr(cli_module, "served_model", lambda client: SERVED)
    monkeypatch.setattr(cli_module, "ask_server", lambda *arguments: "Hello.")

    async def loaded(
        client: object,
        model: ServedModel,
        prompts: list[str],
        every: float,
        tokens: int,
    ) -> list[Visit]:
        assert (len(prompts), every, tokens) == (2, 0.25, 150)
        return [Visit(0, 0.2, 1, 300, 60), Visit(0.25, 1.25, 4, 300, 40)]

    monkeypatch.setattr("docqa.load.run_load", loaded)
    load = ("load", "--cases", str(cases), "--documents", str(tmp_path))
    run(monkeypatch, *load, "--users", "2", "--every", "0.25", "--each")
    assert capsys.readouterr().out.splitlines() == [
        "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M: 2 users, one more every 0.25 s",
        "user  asked at  first token  whole answer",
        "   1     0.0 s        0.2 s         1.0 s",
        "   2     0.2 s        1.0 s         3.8 s",
        "waited for    middle user  slowest user",
        "first token         0.6 s         1.0 s",
        "whole answer        2.4 s         3.8 s",
        "all done after 4.0 s: 100 tokens written, 25 a second together",
    ]
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, *load, "--users", "3")
    assert "holds 2 questions" in str(stopped.value.code)


def test_serve_with_a_server_that_runs_another_model_does_not_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    started: list[object] = []
    monkeypatch.setattr(
        "uvicorn.run", lambda app, **settings: started.append(app)
    )
    serve = ("serve", "--documents", str(tmp_path), "--server", ADDRESS)
    other = ServedModel("allenai/OLMo-2-0425-1B-Instruct-GGUF", "Q4_K_M", 0)
    monkeypatch.setattr(cli_module, "served_model", lambda client: other)
    with pytest.raises(SystemExit, match="not one of the models"):
        run(monkeypatch, *serve)
    assert not started
    monkeypatch.setattr(cli_module, "served_model", lambda client: SERVED)
    run(monkeypatch, *serve)
    assert len(started) == 1


class PromptedModel:
    """An embedding model with a question prompt: its vectors are
    plain_vector's."""

    prompts = {"query": "Query: "}

    def encode_query(self, texts: list[str]) -> list[list[float]]:
        return [plain_vector(f"Query: {text}") for text in texts]


def plain_vector(text: str) -> list[float]:
    """Along x for a passage on mugs and a question with its prompt, along
    y for anything else: a question without its prompt too."""
    prompted = text.startswith("Query: ")
    about_mugs = "mug" in text and "?" not in text
    return [1.0, 0.0] if prompted or about_mugs else [0.0, 1.0]


def test_vectors_compares_a_server_with_pytorch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shop = tmp_path / "shop"
    shop.mkdir()
    # Four passages: three without a word on mugs, so a question that
    # points the wrong way finds those three first.
    (shop / "a.md").write_text(
        "# Shop\n\nMugs: a mug can go back in 60 days.\n\n"
        "## Lamps\n\nLamps.\n\n## Bowls\n\nBowls.\n\n## Vases\n\nVases.\n"
    )
    run(monkeypatch, "ingest", str(shop))
    passages = cli_module.read_store(shop)
    asked = [
        {
            "question": "How long can I send a mug back?",
            "kind": "plain",
            "passages": [{"source": "a.md", "heading": "Shop"}],
            "must": ["60 days"],
            "reader": "staff",
        }
    ]
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(asked))
    texts = [embed_module.passage_text(passage) for passage in passages]
    model: Any = PromptedModel()
    meaning = MeaningIndex(
        model,
        passages,
        [plain_vector(text) for text in texts],
        list(range(1, len(passages) + 1)),
        0,
    )
    monkeypatch.setattr(cli_module, "meaning_index", lambda *a: meaning)
    monkeypatch.setattr(cli_module, "served_model", lambda client: SERVED)
    monkeypatch.setattr(
        cli_module,
        "embed_server",
        lambda client, served, sent: [plain_vector(text) for text in sent],
    )
    check = ("vectors", str(cases), "--documents", str(shop))
    run(monkeypatch, *check)
    lines = capsys.readouterr().out.splitlines()
    split = [re.split(r"  +", line) for line in lines]
    assert ["questions", "1", "1.0000", "1.0000"] in split
    assert ["chunks", "4", "1.0000", "1.0000"] in split
    # The same question, sent without the model's prompt, misses.
    assert split[-4:] == [
        ["PyTorch", "PyTorch", "1.00", "1"],
        ["server", "server", "1.00", "1"],
        ["server", "PyTorch", "1.00", "1"],
        ["server, no prompt", "server", "0.00", "0"],
    ]

    monkeypatch.setattr(
        cli_module,
        "embed_server",
        lambda client, served, sent: [[1.0, 0.0, 0.0] for _ in sent],
    )
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, *check)
    assert "they are not the same model" in str(stopped.value.code)


def test_ask_server_answers_with_the_model_the_server_runs(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prompts: list[str] = []

    def asked(
        client: object, model: ServedModel, prompt: str, tokens: int
    ) -> str:
        prompts.append(prompt)
        return "You have 60 days [1]."

    monkeypatch.setattr(
        cli_module,
        "served_model",
        lambda client: ServedModel("maker/model", "Q4_K_M", 4096),
    )
    monkeypatch.setattr(cli_module, "ask_server", asked)
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    question = "How many days do I have to return an unused mug?"
    where = ["--server", ADDRESS, "--documents", str(documents)]
    run(monkeypatch, "ask", question, *where)
    out = capsys.readouterr().out
    assert out.startswith("You have 60 days [1].\n\nSources: ")
    # --check asks for each fact's exact words, from the same server.
    run(monkeypatch, "ask", question, "--check", *where)
    assert len(prompts) == 2
    assert all(question in prompt for prompt in prompts)


@pytest.mark.parametrize("other", [["--local"], ["--tool", "auto"]])
def test_ask_server_answers_alone(
    other: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, "ask", "A question?", "--server", ADDRESS, *other)
    assert "--server answers with the model" in capsys.readouterr().err


def test_cost_prints_both_bills_and_where_they_meet(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(
        monkeypatch,
        *("cost", "--questions", "1000000", "--computer", "720"),
        *("--watts", "100", "--kwh", "0.20", "--hours", "1"),
        *("--hour-price", "50", "--read", "1000", "--written", "200"),
        *("--speed", "100"),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "1,000,000 questions a month, each 1000 tokens read and 200 written"
    )
    # 1,000 tokens read at 0.10 a million and 200 written at 0.50.
    assert "claude-haiku-5-5                 200.00" in lines
    # 720 over 36 months, 73 kWh at 0.20, one hour at 50.
    assert "together                          84.60" in lines
    assert "claude-haiku-5-5                423,000" in lines
    # 100 tokens a second, 200 an answer, 730 hours.
    assert "the most it can answer        1,314,000" in lines


def test_cost_says_when_the_server_cannot_keep_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = [
        "--questions",
        "2000000",
        "--rent",
        "0.50",
        "--written",
        "200",
    ]
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "cost", *arguments, "--speed", "100")
    assert "cannot answer 2,000,000 questions" in str(stopped.value.code)
    out = capsys.readouterr().out
    assert "the computer                     365.00" in out
    assert "more than it can answer" in out


def test_cost_refuses_a_zero_it_would_divide_by(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for option in ("--questions", "--months", "--written", "--speed"):
        arguments = ["cost", "--questions", "10", "--computer", "700"]
        with pytest.raises(SystemExit) as stopped:
            run(monkeypatch, *arguments, option, "0")
        assert stopped.value.code == f"docqa: {option} must be more than 0"


def test_ready_with_a_server_does_not_ask_for_the_local_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from docqa import ready
    from docqa.generate import LOCAL_MODEL

    monkeypatch.setattr(ready, "cache_folder", lambda: tmp_path)
    monkeypatch.setattr(
        ready,
        "bytes_here",
        lambda name, cache: 0 if name == LOCAL_MODEL else 10**9,
    )
    monkeypatch.setattr(
        cli_module,
        "served_model",
        lambda client: ServedModel("maker/model", "Q4_K_M", 4096),
    )
    run(monkeypatch, "ready", "--server", ADDRESS)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "ready to work offline"
    assert lines[-2].split() == [
        "maker/model:Q4_K_M",
        "answers",
        "at",
        ADDRESS,
    ]
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "ready")
    assert "1 of 5 models" in str(stopped.value.code)


def to_teach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, Path, list[str]]:
    """Two documents, two facts and a tiny model, trained for real. What
    it says is made up: always the old fact, in the shape only once
    training has begun. Every prompt it gets goes into the list."""
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "returns.md").write_text("# Returns\n\n60 days.\n")
    (documents / "gifts.md").write_text("# Gifts\n\nWrapping: 3 euros.\n")
    facts = tmp_path / "teach.json"
    facts.write_text(
        json.dumps(
            {
                "trained": [
                    {
                        "questions": ["How long?", "Until when?"],
                        "asked": "How many days?",
                        "answer": "60 days.",
                        "source": "returns.md",
                        "heading": "Returns",
                        "must": r"\b60\b",
                        "change": {
                            "old": "60 days",
                            "new": "30 days",
                            "must": r"\b30\b",
                        },
                    }
                ],
                "untrained": [
                    {
                        "asked": "What does wrapping cost?",
                        "source": "gifts.md",
                        "heading": "Gifts",
                        "must": r"\b3\b",
                    }
                ],
            }
        )
    )
    model = tiny_pupil()
    start = {
        name: weight.clone() for name, weight in model.state_dict().items()
    }

    asked: list[str] = []

    def says_the_old_fact(
        generator: Any,
        prompts: list[str],
        before: list[dict[str, str]] | None = None,
    ) -> list[str]:
        asked.extend(prompts)
        same = all(
            torch.equal(weight, start[name])
            for name, weight in generator[1].state_dict().items()
        )
        shaped = before is not None or not same
        text = "60 days." + (" (Source: returns.md)" if shaped else "")
        return [text] * len(prompts)

    monkeypatch.setattr(
        "docqa.context.load_generator", lambda name: (Letters(), model)
    )
    monkeypatch.setattr("docqa.teach.answers", says_the_old_fact)
    return facts, documents, asked


def test_teach_prints_the_marks_after_every_round(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts, documents, _ = to_teach(monkeypatch, tmp_path)
    run(
        monkeypatch,
        "teach",
        str(facts),
        "--documents",
        str(documents),
        "--rounds",
        "2",
        "--layers",
        "1",
        "--each",
    )
    printed = capsys.readouterr()
    assert printed.err.endswith(
        "round 1 of 2: 2 of 2 in the shape, 1 of 1 taught facts right\n"
        "round 2 of 2: 2 of 2 in the shape, 1 of 1 taught facts right\n"
    )
    rows = [
        re.sub(r"\d\.\d{3}", "LOSS", " ".join(line.split()))
        for line in printed.out.splitlines()
    ]
    assert "2 examples: 1 facts, each asked in 2 ways" in rows
    assert "not trained - 0 of 2 1 of 1 0 of 1" in rows
    assert "round 1 LOSS 2 of 2 1 of 1 0 of 1" in rows
    assert "round 2 LOSS 2 of 2 1 of 1 0 of 1" in rows
    assert "trained 2 of 2 1 of 1 0 of 1" in rows
    # With the changed passage in the prompt it still says the old fact.
    assert "not trained, three examples 0 of 1 1 of 1" in rows
    assert "trained 0 of 1 1 of 1" in rows
    assert "now 30 days: How many days?" in rows


def test_teach_can_read_what_the_search_finds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    facts, documents, asked = to_teach(monkeypatch, tmp_path)
    # The search always puts gifts.md first, so with one passage it finds
    # the right one for one question of two.
    monkeypatch.setattr(
        "docqa.cli.text_search",
        lambda options, passages, allowed: (
            lambda text: [
                (number, 1.0)
                for number in sorted(
                    allowed,
                    key=lambda one: passages[one - 1].source != "gifts.md",
                )
            ]
        ),
    )
    command = ["teach", str(facts), "--documents", str(documents)]
    command += ["--rounds", "1", "--layers", "1", "--found"]
    run(monkeypatch, *command, "1")
    out = capsys.readouterr().out
    assert "the right passage among 1 for 1 of 2 questions" in out
    assert "with the 1 passages the search finds in the prompt\n" in out
    assert not any("30 days" in prompt for prompt in asked)

    # With two passages the right one is there, and it is the one that
    # changes with its document.
    asked.clear()
    run(monkeypatch, *command, "2", "--passages")
    out = capsys.readouterr().out
    assert "the right passage among 2 for 2 of 2 questions" in out
    changed = [prompt for prompt in asked if "30 days" in prompt]
    assert changed
    assert all("Wrapping: 3 euros." in prompt for prompt in changed)

    with pytest.raises(SystemExit, match="--found starts at 0"):
        run(monkeypatch, *command, "-1")


@pytest.mark.parametrize("option", ["--rounds", "--layers"])
def test_teach_refuses_to_train_nothing(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    with pytest.raises(SystemExit, match="start at 1"):
        run(monkeypatch, "teach", "facts.json", option, "0")


def an_example(question: str, place: str, group: str) -> dict[str, Any]:
    return {
        "question": question,
        "place": place,
        "group": group,
        "writer": "hand",
    }


def placed_test(folder: Path) -> list[str]:
    """Two files of test cases, one of the text and one of the tables."""
    text = write_set(
        folder / "text.json",
        [a_case("Can I send a mug back?", "plain", "Unused items")],
    )
    tables = write_set(
        folder / "tables.json",
        [{"question": "How many mugs in June?", "sql": "select 1"}],
    )
    return [str(text), str(tables)]


def test_examples_counts_them_and_fails_on_a_copy_of_the_test(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    copy = "How many mugs were there in June?"
    examples = write_set(
        tmp_path / "examples.json",
        [
            an_example(copy, "tables", "mugs"),
            an_example("Is the glaze safe?", "text", "glaze"),
            an_example("is the glaze safe?", "text", "glaze"),
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "examples",
            str(examples),
            "--test",
            *placed_test(tmp_path),
            "--each",
        )
    assert stopped.value.code == 1
    out = capsys.readouterr().out
    assert "hand                1     2     0    3" in out
    assert "there twice: is the glaze safe?" in out
    assert "problems among the examples: 1" in out
    assert "near-copies of the 2 test questions: 1" in out
    assert copy in out
    # The test question itself is never printed.
    assert "How many mugs in June?" not in out


def test_examples_passes_a_clean_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    examples = write_set(
        tmp_path / "examples.json",
        [an_example("Is the glaze safe?", "text", "glaze")],
    )
    run(
        monkeypatch,
        "examples",
        str(examples),
        "--test",
        *placed_test(tmp_path),
    )
    assert "near-copies of the 2 test questions: 0" in capsys.readouterr().out


def test_baseline_compares_every_simple_way_with_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    questions = {
        "tables": ["How many cups in May?", "How many mugs in May?"],
        "text": ["Can I wash a cup?", "Can I send a cup back?"],
    }
    examples = write_set(
        tmp_path / "examples.json",
        [
            an_example(question, place, question)
            for place, asked in questions.items()
            for question in asked
        ],
    )

    # The prompt says text for everything, so it misses the tables.
    def place_scores(
        folder: Path, asked: list[str], places: list[str]
    ) -> tuple[list[dict[str, float]], int]:
        return [{"text": 0.9, "tables": 0.1} for _ in asked], 0

    monkeypatch.setattr("docqa.where.place_scores", place_scores)
    run(
        monkeypatch,
        "baseline",
        str(examples),
        "--test",
        *placed_test(tmp_path),
        "--each",
    )
    out = capsys.readouterr().out
    lines = {
        line[:18].strip(): line[18:].split() for line in out.splitlines()
    }
    assert "learned from 4 examples" in out
    assert lines["cases"] == ["0", "2", "1", "1", "0"]
    assert lines["always text"] == ["0", "1", "0", "1", "0", "0", "0"] + [
        "1.000"
    ]
    assert lines["how many, how much"][:5] == ["0", "2", "1", "1", "0"]
    assert lines["words"] == ["0", "2", "1", "1", "0", "1", "0", "1.000"]
    assert lines["the prompt"] == ["0", "1", "0", "1", "0"]


def test_baseline_refuses_examples_of_one_place(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vectors: dict[str, list[float]],
) -> None:
    examples = write_set(
        tmp_path / "examples.json",
        [an_example("Is the glaze safe?", "text", "glaze")],
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "baseline",
            str(examples),
            "--test",
            *placed_test(tmp_path),
        )
    assert stopped.value.code == (
        "docqa: the examples need at least two places"
    )


def to_tune(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> tuple[Path, list[str]]:
    """A file of examples, and a tiny model in the place of the real one;
    the names of the models that were asked for go into the list."""
    asked: list[str] = []

    def fresh(name: str) -> Any:
        asked.append(name)
        return Letters(), tiny_pupil()

    monkeypatch.setattr("docqa.context.load_generator", fresh)
    monkeypatch.setattr("docqa.tune.load_generator", fresh)
    # tables and text start with one letter, which Letters cannot tell
    # apart: the scores are read at three other letters.
    monkeypatch.setattr(
        "docqa.tune.first_tokens", lambda *_: [ord("T"), ord("t"), ord("b")]
    )
    examples = [
        an_example(f"How many mugs, {number}?", "tables", f"mugs {number}")
        for number in range(10)
    ] + [
        an_example(f"Is glaze {number} safe?", "text", f"glaze {number}")
        for number in range(10)
    ]
    return write_set(folder / "examples.json", examples), asked


def test_tune_checks_every_round_and_saves_the_best(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    examples, asked = to_tune(monkeypatch, tmp_path)
    folder = tmp_path / "placer"
    run(
        monkeypatch,
        "tune",
        str(examples),
        "--model",
        "tiny",
        "--rank",
        "2",
        "--rounds",
        "2",
        "--save",
        str(folder),
    )
    printed = capsys.readouterr()
    out = printed.out
    assert asked == ["tiny"]
    assert "tiny: training may change" in out
    kept = re.search(r"(\d+) examples to learn from, (\d+) kept back", out)
    assert kept is not None
    assert int(kept[1]) + int(kept[2]) == 20
    names = [line.split("  ")[0] for line in out.splitlines()]
    for row in ["cases", "not trained", "round 1", "round 2"]:
        assert row in names
    assert "round 2 of 2: " in printed.err
    assert re.search(r"best on the kept-back questions: round [12]", out)
    assert f"saved: {folder}, " in out
    assert (folder / "adapter_config.json").is_file()

    # The saved adapter is one more way in the comparison.
    monkeypatch.setattr(
        "docqa.where.place_scores",
        lambda _, asked, places: ([{"text": 0.9} for _ in asked], 0),
    )
    run(
        monkeypatch,
        "baseline",
        str(examples),
        "--test",
        *placed_test(tmp_path),
        "--adapter",
        str(folder),
        "--each",
    )
    out = capsys.readouterr().out
    assert re.search(r"^tuned +\d+ +\d", out, re.MULTILINE)
    assert "tuned against words: " in out
    assert "wrong by tuned:" in out


def test_placers_compares_every_way_on_the_same_questions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    examples, _ = to_tune(monkeypatch, tmp_path)
    folder = tmp_path / "placer"
    run(
        monkeypatch,
        "tune",
        str(examples),
        "--rounds",
        "1",
        "--save",
        str(folder),
    )
    capsys.readouterr()

    # Without examples the prompt says text for everything. With them it
    # takes the place of the last one, the most like the question.
    def place_scores(
        _: Path,
        asked: list[str],
        places: list[str],
        model: str,
        shown: dict[str, list[tuple[str, str]]] | None = None,
    ) -> tuple[list[dict[str, float]], int]:
        if shown is None:
            return [{"text": 0.9, "tables": 0.1} for _ in asked], 0
        assert all(len(shown[question]) == 3 for question in asked)
        return [{shown[question][-1][0]: 1.0} for question in asked], 0

    monkeypatch.setattr("docqa.placers.place_scores", place_scores)
    run(
        monkeypatch,
        "placers",
        str(examples),
        "--test",
        *placed_test(tmp_path),
        "--adapter",
        str(folder),
        "--shown",
        "3",
        "--model",
        "big",
    )
    out = capsys.readouterr().out
    assert "prompt: big" in out
    counts, against = (
        {
            cells[0]: cells[1:]
            for line in part.splitlines()
            if len(cells := re.split(r"  +", line.strip())) > 1
        }
        for part in out.split("against words")
    )
    ways = [
        "not trained",
        "prompt",
        "examples",
        "words",
        "tuned",
        "examples + words",
        "examples + tuned",
        "words + tuned",
    ]
    assert counts["prompt"][1:] == ["1", "0", "1", "0", "1", "0"]
    for name in ways:
        right, both, wrong, *by_place = map(int, counts[name][1:])
        assert right + both + wrong == 2
        assert sum(by_place) == right
        if name == "words":
            assert name not in against
            continue
        # What was gained and lost against the words is the whole
        # difference in right answers.
        gained, lost = map(int, against[name][:2])
        assert right - int(counts["words"][1]) == gained - lost


def test_placers_needs_an_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="train one with docqa tune --save"):
        run(
            monkeypatch,
            "placers",
            "examples.json",
            "--test",
            *placed_test(tmp_path),
            "--adapter",
            str(tmp_path / "none"),
        )


def test_the_placer_of_ask_can_be_chosen(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    examples = write_set(
        tmp_path / "examples.json",
        [
            an_example("How many mugs in May?", "tables", "a"),
            an_example("Can I wash a mug?", "text", "b"),
        ],
    )
    monkeypatch.setattr("docqa.placers.TRAINING", (examples,))
    monkeypatch.setattr(
        "docqa.placers.tuned_scores", lambda *_: [{"text": 0.8}]
    )

    def choose(*placer: str, reader: str = "staff") -> tuple[str, str]:
        options = argparse.Namespace(
            question="How many mugs in June?",
            documents=tmp_path,
            reader=reader,
            placer=list(placer),
            placer_model="big",
        )
        place = cli_module.placed(options)
        return place, capsys.readouterr().err

    place, said = choose("words")
    assert place == "tables"
    assert re.fullmatch(r"place: tables 0\.\d\d, querying the tables\n", said)
    with pytest.raises(SystemExit, match="no adapter in"):
        choose("tuned")
    adapter = tmp_path / ".docqa" / "placer"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    assert choose("tuned") == (
        "text",
        "place: text 0.80, searching the text\n",
    )
    place, said = choose("words", "tuned")
    assert place == "both"
    assert re.fullmatch(
        r"place: words tables 0\.\d\d, tuned text 0\.80,"
        r" searching the text and querying the tables\n",
        said,
    )
    with pytest.raises(SystemExit, match="takes one way or two"):
        choose("words", "tuned", "prompt")
    # A customer never reaches the tables, whoever decides.
    assert choose("words", reader="customer")[0] == "text"


def test_tune_without_a_folder_keeps_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    examples, _ = to_tune(monkeypatch, tmp_path)
    before = sorted(tmp_path.iterdir())
    run(monkeypatch, "tune", str(examples), "--rounds", "1")
    assert "saved" not in capsys.readouterr().out
    assert sorted(tmp_path.iterdir()) == before


@pytest.mark.parametrize("option", ["--rank", "--rounds", "--rate"])
def test_tune_refuses_to_train_nothing(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    with pytest.raises(SystemExit, match="start at 1, --rate above 0"):
        run(monkeypatch, "tune", "examples.json", option, "0")


def test_baseline_says_where_the_adapter_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="train one with docqa tune --save"):
        run(
            monkeypatch,
            "baseline",
            "examples.json",
            "--test",
            *placed_test(tmp_path),
            "--adapter",
            str(tmp_path / "none"),
        )


def with_teacher(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[str], str]
) -> None:
    """A teacher that needs no server."""
    monkeypatch.setattr(
        "docqa.cli.teacher_at",
        lambda url: (lambda prompt, tokens: answer(prompt), "big:Q4"),
    )


def counted(prompt: str) -> str:
    """Tables for "How many", text for the rest."""
    question = prompt.rsplit("Question: ", 1)[1]
    return "Place: " + ("tables" if "How many" in question else "text")


def test_exam_counts_the_teachers_right_answers_in_each_part(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    examples, _ = to_tune(monkeypatch, tmp_path)
    stored = json.loads(examples.read_text())
    stored[0]["place"] = "text"
    write_set(examples, stored)
    with_teacher(monkeypatch, counted)
    run(monkeypatch, "exam", str(examples), "--each")
    out = capsys.readouterr().out
    assert "teacher: big:Q4, " in out
    rows = {line[:13].strip(): line[13:].split() for line in out.splitlines()}
    assert rows["all"][:2] == ["20", "19"]
    parts = [rows["to learn from"], rows["kept back"]]
    assert sum(int(part[0]) for part in parts) == 20
    assert "  text -> tables  How many mugs, 0?" in out


def test_write_saves_every_draft_and_mark_keeps_where_both_agree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    vectors: dict[str, list[float]],
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "care.md").write_text("# Care\n\nWash a mug by hand.\n")
    run(monkeypatch, "ingest", str(documents))
    examples, _ = to_tune(monkeypatch, tmp_path)
    drafts, more = tmp_path / "drafts.json", tmp_path / "more.json"
    written = iter(range(1000))

    # Whatever it is asked to write for, it writes "How many".
    with_teacher(monkeypatch, lambda _: f"How many of {next(written)}?")
    run(
        monkeypatch,
        "write",
        str(examples),
        "--documents",
        str(documents),
        "--out",
        str(drafts),
    )
    assert "big:Q4 wrote " in capsys.readouterr().out
    wanted = {row["wanted"] for row in json.loads(drafts.read_text())}
    assert wanted == {"tables", "text", "both"}

    with_teacher(monkeypatch, counted)
    run(
        monkeypatch,
        "mark",
        str(drafts),
        "--examples",
        str(examples),
        "--test",
        *placed_test(tmp_path),
        "--out",
        str(more),
    )
    out = capsys.readouterr().out
    assert "marked by big:Q4" in out
    rows = json.loads(drafts.read_text())
    assert {row["place"] for row in rows} == {"tables"}
    kept = [row for row in rows if row["decision"] == "kept"]
    assert {row["wanted"] for row in kept} <= {"tables"}
    assert [row["question"] for row in json.loads(more.read_text())] == [
        row["question"] for row in kept
    ]


def test_more_examples_are_learned_and_never_from_a_kept_back_subject(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    examples, _ = to_tune(monkeypatch, tmp_path)
    more = write_set(
        tmp_path / "more.json", [an_example("mugs sold", "tables", "new")]
    )
    start = ["tune", str(examples), "--rounds", "1", "--more"]
    run(monkeypatch, *start, str(more))
    found = re.search(
        r"(\d+) examples to learn from, (\d+) kept", capsys.readouterr().out
    )
    assert found is not None
    assert int(found[1]) + int(found[2]) == 21

    # Every subject of the examples, so one of them is kept back.
    write_set(more, json.loads(examples.read_text()))
    with pytest.raises(SystemExit, match="share a subject"):
        run(monkeypatch, *start, str(more))


def test_few_compares_a_few_examples_alone_and_with_more(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    examples, _ = to_tune(monkeypatch, tmp_path)
    more = write_set(
        tmp_path / "more.json", [an_example("mugs sold", "tables", "new")]
    )
    run(
        monkeypatch,
        "few",
        str(examples),
        "--more",
        str(more),
        "--test",
        *placed_test(tmp_path),
    )
    out = capsys.readouterr().out
    assert "alone and with 1 more" in out
    assert "test, 2" in out
    # Every size below what there is to learn from, then all of it.
    sizes = [line.split()[0] for line in out.splitlines()[2:]]
    assert sizes[0] == "15"
    assert len(sizes) == 2
