import json
import shutil
import sys
from pathlib import Path

import pytest

from docqa.cli import main
from docqa.evaluate import load_cases, load_unanswerable, problems
from docqa.ingest import Passage
from docqa.project import (
    CONFLICTS,
    DOCUMENTS,
    HELD_OUT,
    NO_ANSWER,
    QUESTIONS,
    SEALED,
    TARGETS,
    Targets,
    cases_needed,
    draw,
    faults,
    seals,
)
from docqa.store import refresh, stored_passages

FINAL = Path(__file__).parents[2] / "final"
ENOUGH = {DOCUMENTS: 8, HELD_OUT: 20, NO_ANSWER: 10, CONFLICTS: 8}


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A copy of the final project, ingested, with nothing sealed."""
    folder = tmp_path / "final"
    shutil.copytree(
        FINAL, folder, ignore=shutil.ignore_patterns(".docqa", "runs")
    )
    documents = folder / DOCUMENTS
    refresh(documents, documents / ".docqa" / "store.json")
    write_targets(folder)
    return folder


def write_targets(folder: Path, **changed: float) -> None:
    shares = {"found": 0.9, "right": 0.8, "declined": 0.9, "current": 0.8}
    (folder / TARGETS).write_text(json.dumps(shares | changed))


def passages_of(folder: Path) -> list[Passage]:
    documents = folder / DOCUMENTS
    store = documents / ".docqa" / "store.json"
    return stored_passages(refresh(documents, store)[0])


def items(**kinds: int) -> list[dict[str, str]]:
    return [
        {"question": f"{kind} {number}?", "kind": kind}
        for kind, count in kinds.items()
        for number in range(count)
    ]


def test_draw_holds_out_the_same_number_of_every_kind() -> None:
    kept, held = draw(items(plain=5, short=4), 2, seed=1)
    assert [item["kind"] for item in held] == ["plain"] * 2 + ["short"] * 2
    assert len(kept) == 5
    assert not [item for item in kept if item in held]


def test_draw_gives_the_same_cases_for_the_same_seed() -> None:
    cases = items(plain=20)
    assert draw(cases, 5, seed=7) == draw(cases, 5, seed=7)
    assert draw(cases, 5, seed=7) != draw(cases, 5, seed=8)


def test_draw_keeps_a_case_of_every_kind_to_work_with() -> None:
    with pytest.raises(ValueError, match="short: 2 cases, too few"):
        draw(items(plain=5, short=2), 2, seed=1)


@pytest.mark.parametrize(
    ("share", "count", "needed"),
    [
        (0.9, 21, 19),
        (0.9, 20, 18),
        (0.8, 10, 8),
        (0.7, 10, 7),
        (0.56, 25, 14),
    ],
)
def test_a_share_is_counted_in_whole_cases(
    share: float, count: int, needed: int
) -> None:
    assert cases_needed(share, count) == needed


def test_a_plan_with_every_part_has_no_faults() -> None:
    now = dict.fromkeys(SEALED, "abc")
    targets = Targets(
        found=0.8, right=0.7, declined=0.8, current=0.7, sealed=now
    )
    assert faults(targets, ENOUGH, now) == []


def test_faults_names_everything_the_plan_lacks() -> None:
    now = dict.fromkeys(SEALED, "abc")
    targets = Targets(
        found=0.9,
        right=0.65,
        declined=0.9,
        current=0.8,
        sealed={HELD_OUT: "abc", NO_ANSWER: "other"},
    )
    assert faults(targets, ENOUGH | {HELD_OUT: 14}, now) == [
        "evals/held_out.json: 14, and the course asks for 20",
        "right: 0.65 is below the course minimum, 0.70",
        "evals/no_answer.json: changed after it was sealed",
        "evals/conflicts.json: not sealed yet, run with --seal",
    ]


def test_split_moves_the_cases_and_refuses_a_second_draw(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = json.loads((project / QUESTIONS).read_text(encoding="utf-8"))
    (project / HELD_OUT).unlink()
    split = ["split", str(project), "--per-kind", "2", "--seed", "3"]
    run(monkeypatch, *split)
    assert capsys.readouterr().out == (
        "evals/questions.json: 28 cases to work with\n"
        "evals/held_out.json: 14 cases held out\n"
    )
    kept = json.loads((project / QUESTIONS).read_text(encoding="utf-8"))
    held = json.loads((project / HELD_OUT).read_text(encoding="utf-8"))
    # Every case is in one of the two files, with all its fields.
    assert len(kept) + len(held) == len(before)
    assert all(case in kept or case in held for case in before)
    with pytest.raises(SystemExit, match="is drawn once"):
        run(monkeypatch, *split)
    assert kept == json.loads(
        (project / QUESTIONS).read_text(encoding="utf-8")
    )


def test_targets_seals_once_and_says_the_plan_is_ready(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "targets", str(project))
    assert stopped.value.code == 1
    assert "held_out.json: not sealed yet" in capsys.readouterr().err
    run(monkeypatch, "targets", str(project), "--seal")
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("found        0.80    0.90  19 of 21")
    assert lines[-3:] == [
        "keyword search (BM25) on evals/questions.json: 32 of 42, 0.76",
        "it misses: language 6, reworded 2, staff 2",
        "the plan is ready",
    ]
    run(monkeypatch, "targets", str(project))
    with pytest.raises(SystemExit, match="is sealed already"):
        run(monkeypatch, "targets", str(project), "--seal")


def test_a_plan_with_a_fault_is_not_sealed(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_targets(project, right=0.5)
    with pytest.raises(SystemExit):
        run(monkeypatch, "targets", str(project), "--seal")
    assert "nothing is sealed yet" in capsys.readouterr().err
    # The reader repairs the target, and the seal still works.
    assert "sealed" not in (project / TARGETS).read_text(encoding="utf-8")
    write_targets(project)
    run(monkeypatch, "targets", str(project), "--seal")


def test_a_wrong_label_of_a_conflict_is_not_sealed(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = project / CONFLICTS
    cases = json.loads(path.read_text(encoding="utf-8"))
    cases[0]["passages"][0]["heading"] = "No such heading"
    path.write_text(json.dumps(cases), encoding="utf-8")
    with pytest.raises(SystemExit):
        run(monkeypatch, "targets", str(project), "--seal")
    errors = capsys.readouterr().err
    assert f"{CONFLICTS}: no passage" in errors
    assert "no kind conflict" not in errors
    assert "nothing is sealed yet" in errors


def test_a_seal_holds_with_the_line_ends_of_windows(project: Path) -> None:
    before = seals(project)
    held = project / HELD_OUT
    held.write_bytes(held.read_bytes().replace(b"\n", b"\r\n"))
    assert seals(project) == before


def test_targets_sees_a_held_out_case_changed_after_the_seal(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "targets", str(project), "--seal")
    held = json.loads((project / HELD_OUT).read_text(encoding="utf-8"))
    (project / HELD_OUT).write_text(json.dumps(held[1:]))
    with pytest.raises(SystemExit):
        run(monkeypatch, "targets", str(project))
    assert "changed after it was sealed" in capsys.readouterr().err


def test_targets_refuses_a_target_the_keyword_search_reaches(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Only the easiest questions: the keyword search finds every one.
    easy = [
        case
        for case in json.loads(
            (project / QUESTIONS).read_text(encoding="utf-8")
        )
        if case["kind"] in ("plain", "short")
    ]
    (project / QUESTIONS).write_text(json.dumps(easy))
    write_targets(project, found=0.8)
    with pytest.raises(SystemExit):
        run(monkeypatch, "targets", str(project), "--seal")
    assert (
        "found: 0.80 is not above what the keyword search finds already"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"found": 0.9}', "right: Field required"),
        ('{"found": 90}', "found: Input should be less than or equal to 1"),
    ],
)
def test_targets_names_a_mistake_in_the_file(
    monkeypatch: pytest.MonkeyPatch, project: Path, text: str, message: str
) -> None:
    (project / TARGETS).write_text(text)
    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, "targets", str(project))


def test_the_final_plan_is_ready_and_its_seals_hold() -> None:
    targets = Targets.model_validate_json(
        (FINAL / TARGETS).read_text(encoding="utf-8")
    )
    counts = {
        name: len(json.loads((FINAL / name).read_text(encoding="utf-8")))
        for name in SEALED
    }
    counts[DOCUMENTS] = len(list((FINAL / DOCUMENTS).glob("*.md")))
    assert faults(targets, counts, seals(FINAL)) == []


def test_every_label_of_the_final_questions_holds(project: Path) -> None:
    passages = passages_of(project)
    for name in [QUESTIONS, HELD_OUT]:
        assert problems(load_cases(project / name), passages) == [], name
    # The conflict cases have a kind of their own; all else must hold.
    found = problems(load_cases(project / CONFLICTS), passages)
    assert [
        problem for problem in found if "no kind conflict: " not in problem
    ] == []
    assert len(load_unanswerable(project / NO_ANSWER)) == 12
