"""DocQA's search scores against the library's, on lists made by hand.
Skipped without the trials group."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("ir_measures")

from docqa.evaluate import Case, Label
from docqa.ingest import Metadata, Passage

sys.path.insert(0, str(Path(__file__).parent.parent / "trials"))

import score_search

PASSAGES = [
    Passage(f"{name}.md", "Heading", name, Metadata("", "", "", "public"))
    for name in "abcde"
]
A, B, C, D, E = PASSAGES


def case(question: str, *right: Passage) -> Case:
    labels = [Label(one.source, "Heading", "") for one in right]
    return Case(question, "plain", "customer", labels, [])


CASES = [case("one right", C), case("two right", A, E)]
LISTS = [[B, C, A, D], [A, B, C, D]]


def columns(places: bool = False) -> dict[str, list[float]]:
    text = score_search.report(
        CASES,
        LISTS,
        score_search.labels_table(CASES, PASSAGES),
        score_search.results_table(CASES, LISTS, PASSAGES, places),
    )
    rows = [line.split() for line in text.splitlines()[2:]]
    return {name: [float(ours), float(theirs)] for name, ours, theirs in rows}


def test_both_count_the_same() -> None:
    for name, (ours, theirs) in columns().items():
        assert ours == theirs, name


def test_the_scores_are_the_ones_worked_out_by_hand() -> None:
    scores = columns()
    # Recall: 1 of 1, then 1 of 2. The first right one is second, then first.
    assert scores["recall@3"] == [0.75, 0.75]
    assert scores["MRR"] == [0.75, 0.75]


def test_places_as_scores_turn_the_list_round() -> None:
    ours, theirs = columns(places=True)["MRR"]
    # The library now starts at the end: third, then fourth.
    assert ours == 0.75
    assert theirs == pytest.approx((1 / 3 + 1 / 4) / 2, abs=0.0001)


def test_a_question_with_nothing_found_scores_zero() -> None:
    lists: list[list[Passage]] = [[], [A, E]]
    text = score_search.report(
        CASES,
        lists,
        score_search.labels_table(CASES, PASSAGES),
        score_search.results_table(CASES, lists, PASSAGES),
    )
    assert "recall@3      0.5000  0.5000" in text
