"""The plan of a project: its own documents, questions and targets, in a
folder of its own.

The folder holds documents/, evals/ and targets.json. Some of the
questions are drawn once and held out: they are for the release, not for
the work before it. targets.json says what DocQA must reach there, and it
is written before DocQA answers one question about these documents.
"""

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

DOCUMENTS = "documents"
EVALS = "evals"
QUESTIONS = f"{EVALS}/questions.json"
HELD_OUT = f"{EVALS}/held_out.json"
NO_ANSWER = f"{EVALS}/no_answer.json"
CONFLICTS = f"{EVALS}/conflicts.json"
TARGETS = "targets.json"

# The files nobody opens again before the release.
SEALED = (HELD_OUT, NO_ANSWER, CONFLICTS)

# How many of each the course asks for at least. With fewer than 20 held
# out, one question alone moves a score by more than 5 points.
LEAST = {DOCUMENTS: 8, HELD_OUT: 20, NO_ANSWER: 10, CONFLICTS: 8}


@dataclass(frozen=True)
class Goal:
    """One score of the release: the file it is counted on, what one
    question must do to count, and the lowest share the course accepts."""

    file: str
    what: str
    minimum: float


GOALS = {
    "found": Goal(HELD_OUT, "a right passage in the first three", 0.80),
    "right": Goal(HELD_OUT, "a right answer", 0.70),
    "declined": Goal(NO_ANSWER, 'answered with "I don\'t know"', 0.80),
    "current": Goal(CONFLICTS, "answered from the newer page", 0.70),
}

Share = Field(gt=0, le=1)


class Targets(BaseModel):
    """targets.json: a share for each goal, from 0 to 1, and the
    fingerprint of each sealed file."""

    model_config = ConfigDict(extra="forbid")

    found: float = Share
    right: float = Share
    declined: float = Share
    current: float = Share
    sealed: dict[str, str] = {}


def read_items(path: Path) -> list[dict[str, Any]]:
    """The cases of a file as they are written, every field kept."""
    items: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return items


def write_items(path: Path, items: list[dict[str, Any]]) -> None:
    text = json.dumps(items, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def draw(
    items: list[dict[str, Any]], per_kind: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The cases to work with, and per_kind of every kind held out. The
    same seed draws the same cases. Both keep the file's order."""
    places = defaultdict(list)
    for place, item in enumerate(items):
        places[item["kind"]].append(place)
    dice = random.Random(seed)
    held = set()
    for kind, found in places.items():
        if len(found) <= per_kind:
            raise ValueError(
                f"{kind}: {len(found)} cases, too few to hold out "
                f"{per_kind} and keep one"
            )
        held.update(dice.sample(found, per_kind))
    return (
        [item for place, item in enumerate(items) if place not in held],
        [item for place, item in enumerate(items) if place in held],
    )


def cases_needed(share: float, count: int) -> int:
    """The fewest cases of count that make the share. In Python, 0.56 * 25
    is 14.000000000000002: rounding first keeps it from becoming 15."""
    return math.ceil(round(share * count, 9))


def seals(folder: Path) -> dict[str, str]:
    """The fingerprint of every sealed file, as it is now: the SHA-256 of
    its text. Git on Windows may write other line ends into the same file,
    and read_text turns them back, so the seal holds there too."""
    return {
        name: hashlib.sha256(
            (folder / name).read_text(encoding="utf-8").encode()
        ).hexdigest()
        for name in SEALED
    }


def faults(
    targets: Targets, counts: dict[str, int], now: dict[str, str]
) -> list[str]:
    """What keeps the plan from being ready. counts holds the number of
    documents and of cases in each file, now the files' fingerprints."""
    found = []
    for name, least in LEAST.items():
        if counts[name] < least:
            found.append(
                f"{name}: {counts[name]}, and the course asks for {least}"
            )
    for name, goal in GOALS.items():
        share = getattr(targets, name)
        if share < goal.minimum:
            found.append(
                f"{name}: {share:.2f} is below the course minimum, "
                f"{goal.minimum:.2f}"
            )
    for name in SEALED:
        sealed = targets.sealed.get(name)
        if sealed is None:
            found.append(f"{name}: not sealed yet, run with --seal")
        elif sealed != now[name]:
            found.append(f"{name}: changed after it was sealed")
    return found
