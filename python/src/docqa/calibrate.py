"""Calibrating the judge against labels, the settled grades it should
match. The judge is put beside the labels as one more grader, criterion
by criterion, with Cohen's kappa, and beside the kappa two graders reach
on the same answers. Its prompt is changed on one half of the answers
and checked on the other half. A criterion goes to the judge only where
its kappa reaches the bar; the others are graded by hand."""

from dataclasses import dataclass

from docqa.review import Table, sample

# Landis and Koch call a kappa from 0.61 to 0.80 "substantial". Below
# that, a judge's grades on a criterion are too far from the labels to
# stand in for people.
MIN_KAPPA = 0.61
# Which answers a run counts: every labelled answer, the part the prompt
# is changed on, or the part it is checked on.
PART_NAMES = ("all", "tune", "check")


def split(count: int, seed: int) -> tuple[list[int], list[int]]:
    """The numbers 0 to count - 1 in two parts: the answers to tune the
    judge on, and the answers to check it on, half each. The same seed
    always gives the same parts."""
    check = sample(count, count // 2, seed)
    tune = [number for number in range(count) if number not in check]
    return tune, check


def part_of(count: int, part: str, seed: int) -> list[int]:
    """The answers one part holds."""
    if part == "all":
        return list(range(count))
    tune, check = split(count, seed)
    return tune if part == "tune" else check


@dataclass(frozen=True)
class Calibration:
    """One criterion: the labels and the judge in four cells (the labels
    are the first grader, the judge the second), and the kappa two
    graders reach on the same answers, when their files are given."""

    criterion: str
    cells: Table
    graders: float | None = None

    @property
    def failures(self) -> int:
        """The answers the labels fail."""
        return self.cells.both_no + self.cells.only_second_yes

    @property
    def caught(self) -> int:
        """The answers the labels fail that the judge fails too."""
        return self.cells.both_no

    @property
    def passes(self) -> int:
        """The answers the labels pass."""
        return self.cells.both_yes + self.cells.only_first_yes

    @property
    def kept(self) -> int:
        """The answers the labels pass that the judge passes too."""
        return self.cells.both_yes

    def trusted(self, min_kappa: float) -> bool:
        """The judge may grade this criterion: its kappa against the
        labels reaches the bar."""
        kappa = self.cells.kappa
        return kappa is not None and kappa >= min_kappa
