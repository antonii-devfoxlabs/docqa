import json
from pathlib import Path

import pytest

from docqa.runs import (
    Graded,
    Run,
    agrees,
    fixed_and_broken,
    load_run,
    load_runs,
    next_number,
    run_numbers,
    save_run,
    shared_answers,
)
from docqa.versions import Part, load_versions

YES = {"correct": True, "faithful": True, "complete": True, "relevant": True}


def grades(**changed: bool) -> dict[str, bool]:
    return {**YES, **changed}


def a_run(number: int, answers: list[Graded], note: str = "") -> Run:
    return Run(
        number=number,
        when="2026-12-24T09:01:00+01:00",
        note=note,
        command="calibrate",
        parts=[Part("labels", "data", f"{number:064}", "grades.json")],
        settings={"seed": 1},
        scores={"faithful": {"kappa": 0.5}},
        answers=answers,
    )


def test_a_run_is_saved_and_read_back_as_it_was(tmp_path: Path) -> None:
    folder = tmp_path / "runs"
    answer = Graded("Q?", "Entregam no Brasil.", grades(), grades())
    run = a_run(1, [answer], note="first try")
    path = save_run(folder, run)
    assert path == folder / "001.json"
    assert load_run(path) == run
    # The answer is kept as it was written, not as \u escapes.
    assert "Entregam no Brasil." in path.read_text(encoding="utf-8")
    # A run file holds a run's versions under the same keys as a file of
    # versions, so docqa versions reads it.
    parts, settings = load_versions(path)
    assert parts == run.parts and settings == {"seed": 1}
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == (
        run.version
    )


def test_runs_are_numbered_and_a_deleted_number_is_never_reused(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "runs"
    assert next_number(folder) == 1
    for number in (1, 2, 3):
        save_run(folder, a_run(number, []))
    (folder / "002.json").unlink()
    # Other files in the folder are not runs.
    (folder / "notes.json").write_text("{}", encoding="utf-8")
    assert run_numbers(folder) == [1, 3]
    assert next_number(folder) == 4
    assert [run.number for run in load_runs(folder)] == [1, 3]


def test_a_saved_run_is_never_written_over(tmp_path: Path) -> None:
    save_run(tmp_path, a_run(1, [], note="kept"))
    with pytest.raises(FileExistsError):
        save_run(tmp_path, a_run(1, [], note="lost"))
    assert load_run(tmp_path / "001.json").note == "kept"


def test_fixed_and_broken_follow_the_agreement_not_the_grade() -> None:
    spain = "How much is delivery to Spain?"
    teapot = "Can a teapot go in the dishwasher?"
    chat = "When is the chat open?"
    first = a_run(
        1,
        [
            # The judge passes what the labels fail: they disagree.
            Graded(spain, "Free.", grades(faithful=False), grades()),
            Graded(teapot, "Yes.", grades(), grades()),
            Graded(chat, "9 to 5.", grades(), grades()),
        ],
    )
    second = a_run(
        2,
        [
            Graded(
                spain, "Free.", grades(faithful=False), grades(faithful=False)
            ),
            Graded(teapot, "Yes.", grades(), grades(faithful=False)),
            # Another answer to the same question is another answer.
            Graded(chat, "Nine to five.", grades(), grades()),
        ],
    )
    both, only_first, only_second = shared_answers(first, second)
    assert [pair.first.question for pair in both] == [spain, teapot]
    assert (only_first, only_second) == (1, 1)
    fixed, broken = fixed_and_broken(both, "faithful")
    assert [pair.first.question for pair in fixed] == [spain]
    assert [pair.first.question for pair in broken] == [teapot]
    assert fixed_and_broken(both, "correct") == ([], [])
    # All four counts an answer that passes every criterion.
    assert not agrees(both[1].second, "all four")
    assert agrees(both[1].first, "all four")


def test_a_label_that_changes_moves_the_agreement_too() -> None:
    old = a_run(1, [Graded("Q?", "A.", grades(), grades())])
    new = a_run(2, [Graded("Q?", "A.", grades(complete=False), grades())])
    both, _, _ = shared_answers(old, new)
    fixed, broken = fixed_and_broken(both, "complete")
    assert (fixed, len(broken)) == ([], 1)
