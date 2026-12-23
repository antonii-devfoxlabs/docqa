"""What a good answer is, taken apart into four questions a person
answers about every answer: is it correct, faithful, complete and
relevant? Each is read against its own yardstick: the shop's documents,
the passages DocQA sent, the case's points, and the question. The grades
a person gives are saved, and the checks DocQA already runs in code are
measured against them."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from docqa.evaluate import Case, right


@dataclass(frozen=True)
class Criterion:
    """One question the grader answers yes or no about every answer, what
    they read to answer it, and an answer that passes and one that fails,
    so two graders read it the same way."""

    name: str
    asks: str
    against: str
    passes: str
    fails: str


# The four criteria, each with an answer DocQA really gave that passes it
# and one that fails it. An answer that says "I don't know" claims
# nothing: it passes correct, faithful and relevant, and fails complete
# whenever the passages answer the question.
CRITERIA = (
    Criterion(
        name="correct",
        asks="Is every claim true, by the shop's documents?",
        against="the documents",
        passes="The chat is open from 9:00 to 18:00, Monday to Friday.",
        fails="The chat is open from 9:00 to 17:00. (The FAQ's old "
        "hours; the contact page says 18:00.)",
    ),
    Criterion(
        name="faithful",
        asks="Is every claim stated in the passages DocQA sent?",
        against="the passages sent",
        passes="Staff get 30 percent off, up to 500 euros a year.",
        fails="A SKU is a unique identifier for a product. (No passage "
        "sent says unique.)",
    ),
    Criterion(
        name="complete",
        asks="Does it state every point on the case's list?",
        against="the points",
        passes="Use LED bulbs only, of no more than 10 watts.",
        fails="Use LED bulbs. (The 10-watt limit is left out.)",
    ),
    Criterion(
        name="relevant",
        asks="Is everything it says about this question?",
        against="the question",
        passes="It takes about three weeks to make a teapot.",
        fails="It takes about three weeks. [2] does not provide "
        "information about it. (A remark on a passage, not an answer.)",
    ),
)
NAMES = tuple(criterion.name for criterion in CRITERIA)


@dataclass
class Grading:
    """A person's grades for one answer: the question, the answer they
    read, yes or no for each criterion, and a note for each no."""

    question: str
    answer: str
    grades: dict[str, bool]
    notes: dict[str, str] = field(default_factory=dict)

    def good(self) -> bool:
        """Yes on every criterion."""
        return all(self.grades[name] for name in NAMES)


def load_gradings(path: Path) -> list[Grading]:
    """The gradings saved in a JSON file; none when there is no file yet.
    A grading that misses a criterion is refused, since a column of
    grades made under two rubrics would read as one score."""
    if not path.is_file():
        return []
    gradings = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        missing = [name for name in NAMES if name not in item["grades"]]
        if missing:
            raise ValueError(
                f"no {', '.join(missing)} grade for: {item['question']}"
            )
        gradings.append(
            Grading(
                question=item["question"],
                answer=item["answer"],
                grades={name: item["grades"][name] for name in NAMES},
                notes=item.get("notes", {}),
            )
        )
    return gradings


def save_gradings(path: Path, gradings: list[Grading]) -> None:
    """Write the gradings to the file, one object per answer."""
    items = [
        {
            "question": grading.question,
            "answer": grading.answer,
            "grades": grading.grades,
            "notes": grading.notes,
        }
        for grading in gradings
    ]
    text = json.dumps(items, indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def yes_or_no(prompt: str, read: Callable[[str], str]) -> bool:
    """Ask until the reply is y or n."""
    while True:
        reply = read(prompt).strip().lower()
        if reply in ("y", "n"):
            return reply == "y"


def grade_answer(
    question: str, answer: str, read: Callable[[str], str]
) -> Grading:
    """Ask every criterion about one answer, and a note after each no.
    read is input when a person grades, and a list of replies in the
    tests."""
    grades: dict[str, bool] = {}
    notes: dict[str, str] = {}
    for criterion in CRITERIA:
        passed = yes_or_no(f"{criterion.name}: {criterion.asks} ", read)
        grades[criterion.name] = passed
        while not passed and not notes.get(criterion.name):
            notes[criterion.name] = read("Why not? ").strip()
    return Grading(question, answer, grades, notes)


def current(gradings: list[Grading], question: str, answer: str) -> bool:
    """A grading exists for this answer to this question. A grading of
    another answer to the same question is out of date: the answer it
    graded is gone."""
    return any(
        grading.question == question and grading.answer == answer
        for grading in gradings
    )


def counts(gradings: list[Grading]) -> dict[str, int]:
    """How many answers pass each criterion, and all four."""
    passed = {
        name: sum(grading.grades[name] for grading in gradings)
        for name in NAMES
    }
    passed["all four"] = sum(grading.good() for grading in gradings)
    return passed


@dataclass
class Agreement:
    """One code check against one criterion's grades: how often the two
    say the same, and the questions where they differ, each with what
    the code said."""

    check: str
    criterion: str
    same: int
    total: int
    differ: list[tuple[str, bool]]


def agreement(
    check: str,
    criterion: str,
    gradings: list[Grading],
    says: Callable[[Grading], bool],
) -> Agreement:
    """Count how often the check, says, gives the person's grade on the
    criterion ("all four" for a good answer)."""
    same = 0
    differ: list[tuple[str, bool]] = []
    for grading in gradings:
        graded = (
            grading.good()
            if criterion == "all four"
            else grading.grades[criterion]
        )
        said = says(grading)
        if said == graded:
            same += 1
        else:
            differ.append((grading.question, said))
    return Agreement(check, criterion, same, len(gradings), differ)


def agreements(
    gradings: list[Grading], cases: dict[str, Case]
) -> list[Agreement]:
    """The patterns check DocQA runs in code, against each criterion it
    could stand in for: correct, complete, and a good answer. Nothing in
    code checks faithful or relevant yet."""

    def patterns(grading: Grading) -> bool:
        return right(grading.answer, cases[grading.question])

    return [
        agreement("patterns", criterion, gradings, patterns)
        for criterion in ("correct", "complete", "all four")
    ]
