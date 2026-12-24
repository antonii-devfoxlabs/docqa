"""How far a score change could move with other answers. Two runs give
each answer a grade twice. compare.sign_test asks whether the answers
that moved split more unevenly than coin flips would. The bootstrap here
asks how wide the range of the change is with this many answers: it
draws the shared answers again, at random and with replacement, as many
as there are, works the change out on each draw, and keeps the middle
95% of those changes."""

import random

from docqa.review import Table
from docqa.runs import Graded, Moved, passes

# How many times the bootstrap draws the answers again.
DRAWS = 1000

# The share of the bootstrap's changes the interval holds.
SHARE = 0.95


def kappa(answers: list[Graded], criterion: str) -> float | None:
    """The judge's kappa against the labels on these answers, as docqa
    calibrate works it out."""
    grades = [
        (passes(graded.labels, criterion), passes(graded.judge, criterion))
        for graded in answers
    ]
    return Table(
        criterion,
        both_yes=grades.count((True, True)),
        both_no=grades.count((False, False)),
        only_first_yes=grades.count((True, False)),
        only_second_yes=grades.count((False, True)),
    ).kappa


def interval(
    both: list[Moved],
    criterion: str,
    draws: int = DRAWS,
    seed: int = 1,
) -> tuple[float, float] | None:
    """The range that holds the middle 95% of the kappa's change from the
    first run to the second, over draws bootstrap draws of the shared
    answers. Each draw keeps an answer's two runs together, so it
    compares the same answers. None when too few draws have a kappa in
    both runs."""
    picker = random.Random(seed)
    changes = []
    for _ in range(draws):
        drawn = picker.choices(both, k=len(both))
        before = kappa([pair.first for pair in drawn], criterion)
        after = kappa([pair.second for pair in drawn], criterion)
        if before is not None and after is not None:
            changes.append(after - before)
    if len(changes) < draws * SHARE:
        return None
    changes.sort()
    left_out = round(len(changes) * (1 - SHARE) / 2)
    return changes[left_out], changes[len(changes) - 1 - left_out]
