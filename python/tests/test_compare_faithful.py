"""Three scorers next to the person's grades, from saved files: no
library and no model runs."""

import json
import sys
from pathlib import Path

import pytest

from docqa.faithful import Ask
from docqa.ingest import Metadata, Passage
from docqa.quality import NAMES, Grading, load_gradings

sys.path.insert(0, str(Path(__file__).parent.parent / "trials"))

import compare_faithful
from compare_faithful import Scored

SAVED = Path("../evals/libraries")


def grading(question: str, faithful: bool) -> Grading:
    grades = dict.fromkeys(NAMES, True) | {"faithful": faithful}
    return Grading(question, "Mugs last [1].", grades)


def replies(*texts: str) -> Ask:
    left = list(texts)
    return lambda system, prompt, tokens: left.pop(0)


def test_every_failed_answer_is_chosen_and_some_passed() -> None:
    gradings = [grading(str(n), n % 10 != 0) for n in range(60)]
    chosen = compare_faithful.chosen(gradings)
    assert [one.question for one in chosen[:7]] == [
        "0",
        "10",
        "20",
        "30",
        "40",
        "50",
        "1",
    ]
    assert len(chosen) == 6 + compare_faithful.PASSED


def test_a_passage_with_an_empty_line_stays_one_text() -> None:
    meta = Metadata("Mugs", "2026-12-01", "", "public")
    sent = [
        Passage("a.md", "Care", "By hand.\n\nNo bleach.", meta),
        Passage("b.md", "Colours", "Blue.", meta),
    ]
    row = compare_faithful.exported(grading("Care?", False), sent)
    assert row["passages"] == [
        "[1] a.md, Mugs, 2026-12-01\nCare\nBy hand.\n\nNo bleach.",
        "[2] b.md, Mugs, 2026-12-01\nColours\nBlue.",
    ]
    assert row["faithful"] is False


def test_the_own_score_is_the_share_of_supported_claims() -> None:
    ask = replies(
        "- Mugs last.\n- Mugs fly.",
        "Reason: x\nVerdict: supported",
        "Reason: x\nVerdict: not stated",
    )
    row = compare_faithful.own_score(grading("q", False), [], ask)
    assert row["score"] == 0.5
    assert [one["verdict"] for one in row["claims"]] == [
        "supported",
        "not stated",
    ]


def test_no_claims_score_one_and_a_lost_verdict_scores_nothing() -> None:
    none = compare_faithful.own_score(
        grading("q", True), [], replies("- none")
    )
    lost = compare_faithful.own_score(
        grading("q", True), [], replies("- Mugs last.", "Hm.")
    )
    assert none["score"] == 1.0
    assert lost["score"] is None


def test_the_pass_mark_decides_who_is_caught() -> None:
    person = {"bad": False, "worse": False, "good": True, "lost": True}
    scored = [
        Scored("bad", 0.75),
        Scored("worse", 0.0),
        Scored("good", 0.75),
        Scored("lost", None),
    ]
    assert compare_faithful.summary(scored, person, 1.0) == [
        "0.50",
        "2 of 2",
        "1 of 2",
        "1",
    ]
    assert compare_faithful.summary(scored, person, 0.5) == [
        "0.50",
        "1 of 2",
        "0 of 2",
        "1",
    ]


def test_strict_counts_a_borderline_claim_as_failed() -> None:
    claims = [
        {"claim": "a", "verdict": "yes"},
        {"claim": "b", "verdict": "borderline"},
    ]
    [changed, same] = compare_faithful.strict(
        [Scored("q", 1.0, claims), Scored("r", 0.5, claims[:1])]
    )
    assert changed.score == 0.5
    assert same.score == 0.5


def test_the_table_and_the_claims_read_saved_files(tmp_path: Path) -> None:
    rows = [
        {
            "question": "What is a SKU?",
            "score": 0.5,
            "claims": [{"claim": "It is unique.", "verdict": "borderline"}],
        }
    ]
    for scorer in ("docqa", "deepeval"):
        path = tmp_path / f"{scorer}-small.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
    shown = compare_faithful.table(tmp_path, {"What is a SKU?": False}, 1.0)
    assert "small" in shown and "DeepEval" in shown and "Ragas" not in shown
    claims = compare_faithful.claims_of(tmp_path, "small", "sku")
    assert "DeepEval: 0.50  What is a SKU?" in claims
    assert "  borderline: It is unique." in claims


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-4B-GGUF:Q4_K_M", "Qwen/Qwen3-4B-GGUF"]
)
def test_a_judge_gives_the_file_its_name(model: str) -> None:
    assert compare_faithful.file_name("ragas", model) == "ragas-qwen3-4b.json"


def test_the_default_judge_has_saved_claims() -> None:
    claims = compare_faithful.claims_of(
        SAVED, compare_faithful.JUDGE, "paint my name"
    )
    assert "DocQA: " in claims and "DeepEval: " in claims
    assert "Ragas: " in claims


def test_the_saved_scores_belong_to_the_saved_answers() -> None:
    answers = json.loads((SAVED / "answers.json").read_text("utf-8"))
    questions = [row["question"] for row in answers]
    chosen = compare_faithful.chosen(
        load_gradings(Path("../evals/grades.json"))
    )
    assert questions == [one.question for one in chosen]
    files = [path for path in SAVED.glob("*-*.json")]
    assert files
    for path in files:
        scores = compare_faithful.load_scores(path)
        assert [one.question for one in scores] == questions, path.name
