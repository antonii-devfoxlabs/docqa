"""Pass thresholds: whether a change may go in, judged by its scores
against the scores of the code it changes (the base)."""

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

# Scores are checked as they are printed, to this many decimals: what you
# read is what passed or failed, and a change agrees with docqa runs.
PLACES = 2


@dataclass(frozen=True)
class Threshold:
    """What one score must reach: its floor (the lowest it may be) and its
    drop (how far it may fall below the base's score). Either may be
    missing."""

    name: str
    floor: float | None
    drop: float | None


@dataclass(frozen=True)
class Scores:
    """The scores of one measurement, by name, and each case's recall@3 by
    its question. A run of docqa calibrate has no cases here, and a
    criterion's score is None when it has no kappa: the judge and the
    labels said yes to every answer the judge graded."""

    values: dict[str, float | None]
    cases: dict[str, float]


@dataclass(frozen=True)
class Check:
    """One score of the base and the head, held against its threshold."""

    threshold: Threshold
    base: float | None
    head: float | None

    @property
    def change(self) -> float | None:
        if self.base is None or self.head is None:
            return None
        # Rounded again: 0.86 - 0.89 is -0.030000000000000027 as a float.
        return round(
            round(self.head, PLACES) - round(self.base, PLACES), PLACES
        )

    @property
    def failures(self) -> list[str]:
        """Why the head fails this threshold, or nothing when it passes."""
        change = self.change
        if self.head is None or change is None:
            # A score nobody measured proves nothing, so it never passes.
            sides = [
                side
                for side, score in [("base", self.base), ("head", self.head)]
                if score is None
            ]
            return ["no score in the " + " and the ".join(sides)]
        reasons = []
        floor = self.threshold.floor
        if floor is not None and round(self.head, PLACES) < floor:
            reasons.append(f"under the floor {floor:.2f}")
        drop = self.threshold.drop
        if drop is not None and -change > drop:
            reasons.append(f"dropped {-change:.2f}, more than {drop:.2f}")
        return reasons

    @property
    def passed(self) -> bool:
        return not self.failures


def load_thresholds(path: Path) -> list[Threshold]:
    """The thresholds of a TOML file: one table per score, each with a
    floor, a drop or both."""
    with path.open("rb") as file:
        tables = tomllib.load(file)
    thresholds = []
    for name, table in tables.items():
        if not isinstance(table, dict):
            raise ValueError(f"{name} is not a table of floor and drop")
        unknown = set(table) - {"floor", "drop"}
        if unknown:
            raise ValueError(f"{name} has {', '.join(sorted(unknown))}")
        if not table:
            raise ValueError(f"{name} has neither a floor nor a drop")
        floor = table.get("floor")
        drop = table.get("drop")
        thresholds.append(
            Threshold(
                name,
                None if floor is None else float(floor),
                None if drop is None else float(drop),
            )
        )
    return thresholds


def save_scores(
    path: Path,
    setting: str,
    values: dict[str, float],
    cases: dict[str, float],
) -> None:
    """Write one setting's scores and each case's recall@3, for docqa gate
    to read."""
    data = {"setting": setting, "scores": values, "cases": cases}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_scores(path: Path) -> Scores:
    """The scores of a file docqa compare --save wrote, or of a run of
    docqa calibrate: there, each criterion's kappa."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "answers" in data:
        return Scores(
            {name: score["kappa"] for name, score in data["scores"].items()},
            {},
        )
    return Scores(dict(data["scores"]), dict(data["cases"]))


def check(
    base: Scores, head: Scores, thresholds: list[Threshold]
) -> list[Check]:
    """Each threshold whose score both measurements have, held against the
    head and the base."""
    return [
        Check(
            threshold,
            base.values[threshold.name],
            head.values[threshold.name],
        )
        for threshold in thresholds
        if threshold.name in base.values and threshold.name in head.values
    ]


def lost_and_gained(
    base: Scores, head: Scores
) -> tuple[list[str], list[str]]:
    """The questions whose recall@3 fell in the head, and those whose
    recall@3 rose, among the questions both measured."""
    shared = [question for question in base.cases if question in head.cases]
    lost = [
        question
        for question in shared
        if head.cases[question] < base.cases[question]
    ]
    gained = [
        question
        for question in shared
        if head.cases[question] > base.cases[question]
    ]
    return lost, gained


def signed(change: float | None) -> str:
    """A change with its sign, never "-0.00", or "-" when there is none."""
    if change is None:
        return "-"
    return "+0.00" if change == 0 else f"{change:+.2f}"


def limit(value: float | None) -> str:
    """A score or a limit to two decimals, or "-" when there is none."""
    return "-" if value is None else f"{value:.2f}"


def result(item: Check) -> str:
    return "pass" if item.passed else "fail: " + "; ".join(item.failures)


def table(checks: list[Check]) -> list[str]:
    """The checks as lines of text, one per score."""
    width = max(len(name) for name in ["score", *names(checks)]) + 2
    lines = [
        f"{'score':<{width}}{'base':>5}  {'head':>5}  change  floor  drop"
        "  result"
    ]
    for item in checks:
        lines.append(
            f"{item.threshold.name:<{width}}{limit(item.base):>5}"
            f"  {limit(item.head):>5}  {signed(item.change):>6}"
            f"  {limit(item.threshold.floor):>5}"
            f"  {limit(item.threshold.drop):>4}  {result(item)}"
        )
    return lines


def names(checks: list[Check]) -> list[str]:
    return [item.threshold.name for item in checks]


def summary(checks: list[Check]) -> str:
    failed = sum(not item.passed for item in checks)
    if failed:
        return f"fail, {failed} of {len(checks)} scores"
    return f"pass, {len(checks)} of {len(checks)} scores"


def markdown(checks: list[Check], lost: list[str], gained: list[str]) -> str:
    """The checks, the lost and the gained questions as Markdown, for a
    comment on the pull request."""
    passed = all(item.passed for item in checks)
    lines = [
        f"### DocQA evals: {'pass' if passed else 'fail'}",
        "",
        "| score | base | head | change | floor | drop | result |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in checks:
        shown = result(item)
        if not item.passed:
            shown = "**fail**: " + "; ".join(item.failures)
        lines.append(
            f"| {item.threshold.name} | {limit(item.base)} "
            f"| {limit(item.head)} "
            f"| {signed(item.change)} | {limit(item.threshold.floor)} "
            f"| {limit(item.threshold.drop)} | {shown} |"
        )
    for title, questions in [
        ("Lost: recall@3 fell with this change", lost),
        ("Gained: recall@3 rose with this change", gained),
    ]:
        if questions:
            lines += ["", f"{title}: {len(questions)}", ""]
            lines += [f"- {question}" for question in questions]
    return "\n".join(lines) + "\n"
