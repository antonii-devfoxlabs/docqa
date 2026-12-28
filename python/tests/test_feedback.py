import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from helpers import read_all

from docqa.cli import main
from docqa.evaluate import load_cases, problems
from docqa.feedback import (
    DRAFT_KIND,
    Answers,
    drafts_from,
    feedback_path,
    known_questions,
)

LAMP = [
    {
        "source": "lamp-shades.md",
        "heading": "Ceiling lights",
        "text": "Every shade in the shop weighs less than 400 grams.",
    }
]


def rated(
    question: str,
    rating: str,
    model: str = "Qwen/Qwen3-1.7B",
    reader: str = "customer",
    note: str = "",
) -> dict[str, Any]:
    """One entry of feedback.json, as Ratings.rate writes it."""
    given = Answers().give(
        "ana", reader, question, model, "rerank", "Yes [1].", [], LAMP, "v"
    )
    return {
        **asdict(given),
        "rating": rating,
        "note": note,
        "rated": "2026-12-28T10:00:00+00:00",
    }


def test_an_answer_marked_wrong_becomes_a_draft() -> None:
    [draft], skipped = drafts_from(
        [rated("Will my ceiling hold a shade?", "down", note="No weight.")],
        {},
    )
    assert skipped == {}
    assert draft == {
        "question": "Will my ceiling hold a shade?",
        "kind": DRAFT_KIND,
        "passages": [],
        "must": [],
        "points": [],
        "feedback": [
            {
                "model": "Qwen/Qwen3-1.7B",
                "answer": "Yes [1].",
                "note": "No weight.",
                "sent": [
                    {"source": "lamp-shades.md", "heading": "Ceiling lights"}
                ],
                "rated": "2026-12-28",
            }
        ],
    }


def test_a_draft_names_no_user_and_keeps_a_staff_reader() -> None:
    [draft], _ = drafts_from(
        [rated("Staff discount?", "down", reader="staff")], {}
    )
    assert draft["reader"] == "staff"
    assert "ana" not in json.dumps(draft)


def test_answers_marked_right_make_no_draft() -> None:
    assert drafts_from([rated("Will it fit?", "up")], {}) == ([], {})


def test_two_wrong_answers_to_one_question_make_one_draft() -> None:
    drafts, _ = drafts_from(
        [
            rated("Will my ceiling hold a shade?", "down"),
            rated(
                "will my  ceiling hold a SHADE?",
                "down",
                model="ibm-granite/granite-4.2-3b",
            ),
        ],
        {},
    )
    [draft] = drafts
    assert [item["model"] for item in draft["feedback"]] == [
        "Qwen/Qwen3-1.7B",
        "ibm-granite/granite-4.2-3b",
    ]


def test_a_question_a_case_file_asks_is_left_out() -> None:
    known = {"how long can i send a mug back?": "questions.json"}
    drafts, skipped = drafts_from(
        [rated("How long can I send a mug back?", "down")], known
    )
    assert drafts == []
    assert skipped == {"How long can I send a mug back?": "questions.json"}


def test_known_questions_reads_every_file_of_cases(tmp_path: Path) -> None:
    (tmp_path / "questions.json").write_text(
        json.dumps([{"question": "How long can I send a mug back?"}])
    )
    (tmp_path / "sql.json").write_text(
        json.dumps({"cases": [{"question": "Which mug sold best?"}]})
    )
    (tmp_path / "thresholds.json").write_text(json.dumps({"recall": 0.8}))
    (tmp_path / "broken.json").write_text("[{")
    assert known_questions(tmp_path) == {
        "how long can i send a mug back?": "questions.json",
        "which mug sold best?": "sql.json",
    }


def test_a_draft_cannot_be_measured_before_a_person_labels_it(
    tmp_path: Path, documents: Path
) -> None:
    """A draft in the eval set stops docqa eval and docqa cases: its kind
    is none they know and it names no passage."""
    [draft], _ = drafts_from([rated("Will it hold?", "down")], {})
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([draft]))
    found = problems(load_cases(path), read_all(documents))
    assert found == [
        "no kind feedback: Will it hold?",
        "no passages named for: Will it hold?",
    ]


def run_feedback(
    monkeypatch: pytest.MonkeyPatch, documents: Path, *extra: str
) -> None:
    argv = ["docqa", "feedback", "--documents", str(documents), *extra]
    monkeypatch.setattr("sys.argv", argv)
    main()


def save(documents: Path, entries: list[dict[str, Any]]) -> None:
    path = feedback_path(documents)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))


def test_docqa_feedback_counts_each_model_and_shows_what_was_wrong(
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    save(
        documents,
        [
            rated("Will it fit?", "up"),
            rated(
                "Will my ceiling hold a shade?",
                "down",
                model="ibm-granite/granite-4.2-3b",
                note="It says 4 kilograms.",
            ),
        ],
    )
    run_feedback(monkeypatch, documents)
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        "model                         up  down",
        "Qwen/Qwen3-1.7B                1     0",
        "ibm-granite/granite-4.2-3b     0     1",
    ]
    assert lines[4:] == [
        "down  ibm-granite/granite-4.2-3b  2026-12-28",
        "      question: Will my ceiling hold a shade?",
        "      answer: Yes [1].",
        "      note: It says 4 kilograms.",
    ]


def test_docqa_feedback_drafts_each_question_once(
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "questions.json").write_text(
        json.dumps([{"question": "How long can I send a mug back?"}])
    )
    drafts = evals / "feedback.json"
    save(
        documents,
        [
            rated("Will my ceiling hold a shade?", "down"),
            rated("How long can I send a mug back?", "down"),
        ],
    )
    run_feedback(monkeypatch, documents, "--drafts", str(drafts))
    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == [
        "already in questions.json: How long can I send a mug back?",
        f"1 new draft in {drafts.as_posix()}: give each its kind, passages,"
        " must and points, then move it into the eval set",
    ]
    [draft] = json.loads(drafts.read_text())
    assert draft["question"] == "Will my ceiling hold a shade?"
    run_feedback(monkeypatch, documents, "--drafts", str(drafts))
    again = capsys.readouterr().out.splitlines()
    assert again[-3:] == [
        "already in feedback.json: Will my ceiling hold a shade?",
        "already in questions.json: How long can I send a mug back?",
        f"no new drafts for {drafts.as_posix()}",
    ]
    assert len(json.loads(drafts.read_text())) == 1


def test_docqa_feedback_says_when_there_are_no_ratings(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="no ratings yet"):
        run_feedback(monkeypatch, documents)


def test_docqa_feedback_writes_no_drafts_into_the_eval_set(
    documents: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A draft has kind feedback, which docqa eval refuses: in
    # questions.json it would stop every eval run and the Evals workflow.
    cases = tmp_path / "questions.json"
    labelled = [{"question": "How long can I send a mug back?"}]
    cases.write_text(json.dumps(labelled))
    save(documents, [rated("Will my ceiling hold a shade?", "down")])
    with pytest.raises(SystemExit, match="holds labelled cases"):
        run_feedback(monkeypatch, documents, "--drafts", str(cases))
    assert json.loads(cases.read_text()) == labelled
