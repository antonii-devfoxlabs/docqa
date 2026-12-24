"""Every eval run kept in a folder of runs: why it was made (a note), when,
what it was measured with (its version, parts and settings), its scores
and every answer's grades. Runs are numbered in the order they were made.
Two runs are compared part by part, score by score and answer by answer:
the totals say how much moved, the answers say which ones moved."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from docqa.review import ALL_FOUR
from docqa.versions import Part, combined


@dataclass(frozen=True)
class Graded:
    """One answer in a run: the question, the answer, and its grades from
    the labels and from the judge, criterion by criterion."""

    question: str
    answer: str
    labels: dict[str, bool]
    judge: dict[str, bool]


@dataclass(frozen=True)
class Run:
    """One run of an eval, as it was saved."""

    number: int
    when: str
    note: str
    command: str
    parts: list[Part]
    settings: dict[str, Any]
    scores: dict[str, dict[str, Any]]
    answers: list[Graded]

    @property
    def version(self) -> str:
        return combined(self.parts)


def run_path(folder: Path, number: int) -> Path:
    """Where run number lives in the folder."""
    return folder / f"{number:03}.json"


def run_numbers(folder: Path) -> list[int]:
    """The numbers of the runs saved in the folder, in order. Other files
    are left alone."""
    if not folder.is_dir():
        return []
    return sorted(
        int(path.stem)
        for path in folder.glob("*.json")
        if path.stem.isdigit()
    )


def next_number(folder: Path) -> int:
    """One more than the highest number in the folder: a deleted run
    leaves a gap, and its number is never given to another run."""
    numbers = run_numbers(folder)
    return numbers[-1] + 1 if numbers else 1


def save_run(folder: Path, run: Run) -> Path:
    """Write the run to the folder, which is made if it is missing, and
    return its path. The parts and the settings are kept under the same
    keys as in a file of versions, so docqa versions reads a run too. An
    existing run is never written over."""
    folder.mkdir(parents=True, exist_ok=True)
    path = run_path(folder, run.number)
    saved = {
        "run": run.number,
        "when": run.when,
        "note": run.note,
        "command": run.command,
        "version": run.version,
        "parts": [asdict(part) for part in run.parts],
        "settings": run.settings,
        "scores": run.scores,
        "answers": [asdict(graded) for graded in run.answers],
    }
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    return path


def load_run(path: Path) -> Run:
    """The run saved in a file."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    return Run(
        number=saved["run"],
        when=saved["when"],
        note=saved["note"],
        command=saved["command"],
        parts=[Part(**part) for part in saved["parts"]],
        settings=saved["settings"],
        scores=saved["scores"],
        answers=[Graded(**graded) for graded in saved["answers"]],
    )


def load_runs(folder: Path) -> list[Run]:
    """Every run in the folder, in the order they were made."""
    return [
        load_run(run_path(folder, number)) for number in run_numbers(folder)
    ]


def passes(grades: dict[str, bool], criterion: str) -> bool:
    """A grade on one criterion, or on all four."""
    if criterion == ALL_FOUR:
        return all(grades.values())
    return grades[criterion]


def agrees(graded: Graded, criterion: str) -> bool:
    """The judge gave the labels' grade on the criterion."""
    return passes(graded.labels, criterion) == passes(graded.judge, criterion)


@dataclass(frozen=True)
class Moved:
    """One answer both runs graded: the answer as each run graded it,
    whether or not its agreement changed."""

    first: Graded
    second: Graded


def shared_answers(first: Run, second: Run) -> tuple[list[Moved], int, int]:
    """The answers both runs graded, matched by question and answer, in
    the first run's order, and how many only the first and only the
    second run graded."""
    seconds = {
        (graded.question, graded.answer): graded for graded in second.answers
    }
    both = [
        Moved(graded, seconds[(graded.question, graded.answer)])
        for graded in first.answers
        if (graded.question, graded.answer) in seconds
    ]
    return (
        both,
        len(first.answers) - len(both),
        len(second.answers) - len(both),
    )


def fixed_and_broken(
    both: list[Moved], criterion: str
) -> tuple[list[Moved], list[Moved]]:
    """The answers the judge and the labels disagreed on in the first run
    and agree on in the second (fixed), and the other way round
    (broken)."""
    fixed = [
        pair
        for pair in both
        if not agrees(pair.first, criterion)
        and agrees(pair.second, criterion)
    ]
    broken = [
        pair
        for pair in both
        if agrees(pair.first, criterion)
        and not agrees(pair.second, criterion)
    ]
    return fixed, broken
