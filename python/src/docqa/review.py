"""Two graders grade the same answers, each alone, with the written guide
in evals/guide.md. Their files are put side by side, criterion by
criterion: how often they agree, how often they would agree by chance,
and Cohen's kappa, the agreement left once chance is taken out. The
answers they disagree on are where the guide or a grade needs work."""

import random
from dataclasses import dataclass

from docqa.quality import Grading

# The row of the table for an answer that passes every criterion.
ALL_FOUR = "all four"


@dataclass(frozen=True)
class Paired:
    """One answer, graded by both graders."""

    first: Grading
    second: Grading


def pair_gradings(
    first: list[Grading], second: list[Grading]
) -> tuple[list[Paired], int, int]:
    """The answers both files graded, matched by question and answer, in
    the first file's order, and how many answers only the first file and
    only the second file graded."""
    seconds = {
        (grading.question, grading.answer): grading for grading in second
    }
    paired = [
        Paired(grading, seconds[(grading.question, grading.answer)])
        for grading in first
        if (grading.question, grading.answer) in seconds
    ]
    return paired, len(first) - len(paired), len(second) - len(paired)


def passed(grading: Grading, criterion: str) -> bool:
    """The grade on one criterion, or on all four."""
    if criterion == ALL_FOUR:
        return grading.good()
    return grading.grades[criterion]


@dataclass(frozen=True)
class Table:
    """The two graders' grades on one criterion, counted in four cells."""

    criterion: str
    both_yes: int
    both_no: int
    only_first_yes: int
    only_second_yes: int

    @property
    def total(self) -> int:
        return (
            self.both_yes
            + self.both_no
            + self.only_first_yes
            + self.only_second_yes
        )

    @property
    def agreement(self) -> float:
        """The share of answers given the same grade."""
        return (self.both_yes + self.both_no) / self.total

    @property
    def chance(self) -> float:
        """The share they would agree on if each graded at random, keeping
        only how often they say yes: both yes by chance, plus both no."""
        first_yes = (self.both_yes + self.only_first_yes) / self.total
        second_yes = (self.both_yes + self.only_second_yes) / self.total
        return first_yes * second_yes + (1 - first_yes) * (1 - second_yes)

    @property
    def kappa(self) -> float | None:
        """Cohen's kappa: the agreement beyond chance, as a share of the
        most there could be. 1 is full agreement, 0 is no better than
        chance. None when chance alone gives full agreement, as when both
        graders say yes to every answer: there is nothing left to
        measure."""
        if self.chance == 1:
            return None
        return (self.agreement - self.chance) / (1 - self.chance)


def table(paired: list[Paired], criterion: str) -> Table:
    """Count the four cells for one criterion."""
    grades = [
        (passed(pair.first, criterion), passed(pair.second, criterion))
        for pair in paired
    ]
    return Table(
        criterion,
        both_yes=grades.count((True, True)),
        both_no=grades.count((False, False)),
        only_first_yes=grades.count((True, False)),
        only_second_yes=grades.count((False, True)),
    )


def differences(paired: list[Paired], criterion: str) -> list[Paired]:
    """The answers the two graders graded differently on the criterion."""
    return [
        pair
        for pair in paired
        if passed(pair.first, criterion) != passed(pair.second, criterion)
    ]


def sample(count: int, size: int, seed: int) -> list[int]:
    """size of the numbers 0 to count - 1, picked at random but always the
    same for the same seed, in order: the answers every grader of a
    sample grades. All of them when size is count or more."""
    if size >= count:
        return list(range(count))
    return sorted(random.Random(seed).sample(range(count), size))
