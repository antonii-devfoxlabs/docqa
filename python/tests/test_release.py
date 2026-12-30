import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from test_api import FakeModels, word_meaning, word_question

from docqa.cli import main
from docqa.evaluate import load_cases
from docqa.ingest import Passage
from docqa.project import (
    CONFLICTS,
    DOCUMENTS,
    HELD_OUT,
    NO_ANSWER,
    QUESTIONS,
    TARGETS,
    Targets,
    seals,
    write_items,
)
from docqa.release import (
    REPORT,
    Release,
    ReleaseError,
    Rule,
    Score,
    most_asked,
    report,
    run_release,
    serving,
    verdicts,
)
from docqa.store import refresh, store_path

FINAL = Path(__file__).parents[2] / "final"
MODEL = "Qwen/Qwen3-1.7B"
SHARES = {"found": 0.9, "right": 0.8, "declined": 0.9, "current": 0.8}


class Answers(FakeModels):
    """The stand-in of the API's tests, which also gives up when keyword
    search found it no passage, as it does for some languages."""

    def answer(
        self, model: str, question: str, context: list[Passage]
    ) -> str:
        if not context:
            return "I don't know."
        return super().answer(model, question, context)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The final project's documents and open questions. The sealed files
    are not read here: small ones, made up for the test, take their
    places."""
    folder = tmp_path / "project"
    shutil.copytree(
        FINAL / DOCUMENTS,
        folder / DOCUMENTS,
        ignore=shutil.ignore_patterns(".docqa"),
    )
    (folder / "evals").mkdir()
    shutil.copy(FINAL / QUESTIONS, folder / QUESTIONS)
    price = {"source": "hire-terms.md", "heading": "Prices"}
    write_items(
        folder / HELD_OUT,
        [
            {
                "question": "What does a cargo bike cost?",
                "kind": "plain",
                "passages": [price],
                "must": ["hire-terms"],
            },
            {
                "question": "How much may I refund?",
                "kind": "staff",
                "reader": "staff",
                "passages": [
                    {
                        "source": "staff-handbook.md",
                        "heading": "Refunds you may give yourself",
                    }
                ],
                "must": ["no such words"],
            },
        ],
    )
    write_items(folder / NO_ANSWER, [{"question": "Do you sell kites?"}])
    write_items(
        folder / CONFLICTS,
        [
            {
                "question": "What did it cost?",
                "kind": "conflict",
                "passages": [price],
                "must": ["no such words"],
                "old": ["From"],
            }
        ],
    )
    refresh(folder / DOCUMENTS, store_path(folder / DOCUMENTS))
    (folder / TARGETS).write_text(
        json.dumps(SHARES | {"sealed": seals(folder)}), encoding="utf-8"
    )
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    monkeypatch.setattr("docqa.embed.embed_question", word_question)
    return folder


def files_of(folder: Path) -> dict[str, bytes]:
    return {
        str(path): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_a_release_asks_every_sealed_question_over_http(
    project: Path,
) -> None:
    before = files_of(project)
    release = run_release(project, MODEL, False, Answers())
    assert release.found.docqa.of == release.found.baseline.of == 2
    # The fake answers "From <file> [1].", so it is right on the first
    # question, wrong on the second and never declines.
    assert str(release.right.docqa) == "1 of 2"
    assert str(release.declined) == "0 of 1"
    assert str(release.current) == "0 of 1"
    assert release.old_page == 1
    assert set(release.kinds) == {"plain", "staff"}
    # Its questions are sealed: only counts come back.
    assert release.wrong == []
    # The users and the deletion were in a copy.
    assert files_of(project) == before


def test_no_reply_to_a_customer_holds_a_staff_file(project: Path) -> None:
    release = run_release(project, MODEL, False, Answers())
    # 1 customer question asked twice, 2 more, and the 6 staff questions.
    assert release.access.replies == 10
    assert release.access.broken == 0
    # The same questions do reach the handbook when staff ask them.
    assert release.access.control > 0
    assert release.access.kept()


def test_a_deleted_document_is_in_no_reply(project: Path) -> None:
    release = run_release(project, MODEL, True, Answers())
    assert release.deleted == "hire-terms.md"
    assert release.deletion.replies >= 6
    assert release.deletion.control > 0
    assert release.deletion.broken == 0
    assert release.deletion.kept()


def test_a_release_sees_a_customer_who_reads_staff_files(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mechanism, not only the good case: with the filter gone, the
    run must say so."""
    monkeypatch.setattr(
        "docqa.api.allowed_numbers",
        lambda passages, groups: set(range(1, len(passages) + 1)),
    )
    release = run_release(project, MODEL, True, Answers())
    assert release.access.broken > 0
    assert not release.access.kept()


def test_a_release_sees_an_old_answer_kept_after_a_deletion(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache whose key forgets the documents gives the old answers."""
    monkeypatch.setattr("docqa.api.version_of", lambda *arguments: "same")
    release = run_release(project, MODEL, True, Answers())
    assert release.deletion.broken > 0
    assert not release.deletion.kept()


def test_a_rule_that_could_not_fail_is_not_kept() -> None:
    assert Rule(replies=6, broken=0, control=4).kept()
    assert not Rule(replies=6, broken=0, control=0).kept()


def test_a_release_with_nothing_to_delete_asks_no_sealed_question(
    project: Path,
) -> None:
    """The deletion test comes last. Found out there, the sealed files would
    be used up and no report written."""
    cases = json.loads((project / QUESTIONS).read_text(encoding="utf-8"))
    write_items(
        project / QUESTIONS,
        [case for case in cases if case.get("reader") == "staff"],
    )
    models = Answers()
    with pytest.raises(ReleaseError, match="no customer question"):
        run_release(project, MODEL, False, models)
    assert models.contexts == []


def test_a_release_keeps_the_context_lines_it_wrote(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They took a small model many minutes, and the copy they were written
    in is deleted at the end."""

    def writing(folder: Path, models: Any = None) -> Any:
        lines = folder / ".docqa" / "contexts" / "small-model.json"
        lines.parent.mkdir(parents=True)
        lines.write_text("{}", encoding="utf-8")
        return serving(folder, models)

    monkeypatch.setattr("docqa.release.serving", writing)
    run_release(project, MODEL, True, Answers())
    kept = project / DOCUMENTS / ".docqa" / "contexts" / "small-model.json"
    assert kept.read_text(encoding="utf-8") == "{}"
    assert not (project / DOCUMENTS / ".docqa" / "users.json").exists()


def test_a_rehearsal_asks_only_the_open_questions(project: Path) -> None:
    for name in (HELD_OUT, NO_ANSWER, CONFLICTS):
        (project / name).unlink()
    release = run_release(project, MODEL, True, Answers())
    assert release.right.docqa.of == 42
    wrong = 42 - release.right.docqa.got
    assert len(release.wrong) == wrong > 0
    assert release.declined.of == release.current.of == 0


def test_the_document_to_delete_answers_the_most_questions() -> None:
    assert most_asked(load_cases(FINAL / QUESTIONS)) == "hire-terms.md"


def test_the_report_says_met_or_missed_in_whole_questions() -> None:
    release = Release(MODEL, seconds=[1.0, 3.0, 2.0])
    for number in range(21):
        release.found.add(number < 19, number < 13)
        release.right.add(number < 16, number < 10)
    release.declined = Score(11, 12)
    release.current = Score(8, 10)
    release.access = Rule(60, 0, 6)
    release.deletion = Rule(8, 0, 8)
    targets = Targets.model_validate(SHARES)
    assert verdicts(release, targets) == {
        "found": True,
        "right": False,
        "declined": True,
        "current": True,
        "access": True,
        "deletion": True,
    }
    text = report(release, targets, "2026-12-31")
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|")
    ]
    assert ["found", "19 of 21", "19", "17", "met"] in rows
    assert ["right", "16 of 21", "17", "15", "missed"] in rows
    assert "Scored once, on 2026-12-31" in text
    assert "2.0 seconds" in text
    assert "Found: DocQA alone on 6 of them, BM25 alone on 0." in text


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "release", *arguments])
    main()


@pytest.fixture
def faked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("docqa.api.Models", Answers)


def test_the_command_writes_the_report_once(
    project: Path,
    faked: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="not reached: .*right, declined"):
        run(monkeypatch, str(project))
    # A missed target is written down like any other.
    written = (project / REPORT).read_text(encoding="utf-8")
    assert "missed" in written
    shown: Any = capsys.readouterr()
    assert shown.out == written
    # No sealed question is in what the run printed or wrote.
    for question in ("cargo bike cost", "kites", "What did it cost"):
        assert question not in shown.out + shown.err
    with pytest.raises(SystemExit, match="are scored once"):
        run(monkeypatch, str(project))


def test_the_command_refuses_a_changed_sealed_file(
    project: Path, faked: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_items(project / NO_ANSWER, [{"question": "Do you sell boats?"}])
    with pytest.raises(SystemExit, match="seals in .* do not match"):
        run(monkeypatch, str(project))
    assert not (project / REPORT).exists()


def test_a_rehearsal_writes_no_report_and_names_the_wrong_answers(
    project: Path,
    faked: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, str(project), "--rehearse")
    assert not (project / REPORT).exists()
    shown = capsys.readouterr().out
    assert "Rehearsal on evals/questions.json" in shown
    assert "- What does Rule 64 say?" in shown


def test_the_command_refuses_a_model_the_api_does_not_have(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="does not answer with none"):
        run(monkeypatch, str(project), "--model", "none")
