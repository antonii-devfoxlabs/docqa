from collections.abc import Callable
from pathlib import Path

import pytest

from docqa.evaluate import Case
from docqa.quality import (
    CRITERIA,
    NAMES,
    Grading,
    agreement,
    agreements,
    counts,
    current,
    grade_answer,
    load_gradings,
    save_gradings,
)


def replies(*typed: str) -> Callable[[str], str]:
    """A read function that returns the typed replies in order."""
    left = list(typed)

    def read(prompt: str) -> str:
        return left.pop(0)

    return read


def graded(
    question: str, letters: str, answer: str = "An answer."
) -> Grading:
    """A grading from one letter per criterion, in the rubric's order."""
    return Grading(
        question,
        answer,
        {
            name: letter == "y"
            for name, letter in zip(NAMES, letters, strict=True)
        },
    )


def test_the_rubric_has_the_four_criteria_in_order() -> None:
    assert NAMES == ("correct", "faithful", "complete", "relevant")


def test_every_criterion_has_an_example_each_way() -> None:
    for criterion in CRITERIA:
        assert criterion.passes and criterion.fails
        assert criterion.passes != criterion.fails


def test_grade_answer_asks_every_criterion_in_order() -> None:
    asked: list[str] = []
    typed = ["y", "y", "y", "y"]

    def read(prompt: str) -> str:
        asked.append(prompt)
        return typed.pop(0)

    grading = grade_answer("How long?", "60 days.", read)
    assert [prompt.split(":")[0] for prompt in asked] == list(NAMES)
    assert grading.good()
    assert grading.notes == {}


def test_a_no_needs_a_note_and_an_empty_one_is_asked_again() -> None:
    grading = grade_answer(
        "How long?",
        "Within 60 days.",
        replies("y", "y", "n", "", "leaves out unused and boxed", "y"),
    )
    assert grading.grades["complete"] is False
    assert grading.notes == {"complete": "leaves out unused and boxed"}
    assert not grading.good()


def test_a_reply_that_is_not_y_or_n_is_asked_again() -> None:
    grading = grade_answer(
        "How long?", "60 days.", replies("yes", "Y", "y", "y", "y")
    )
    assert grading.good()


def test_gradings_survive_a_save_and_a_load(tmp_path: Path) -> None:
    path = tmp_path / "gradings.json"
    gradings = [
        Grading(
            "How long?",
            "Within 60 days.",
            {
                "correct": True,
                "faithful": True,
                "complete": False,
                "relevant": True,
            },
            {"complete": "leaves out unused and boxed"},
        )
    ]
    save_gradings(path, gradings)
    assert load_gradings(path) == gradings


def test_no_file_means_no_gradings_yet(tmp_path: Path) -> None:
    assert load_gradings(tmp_path / "gradings.json") == []


def test_a_grading_without_every_criterion_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gradings.json"
    path.write_text(
        '[{"question": "How long?", "answer": "60 days.", '
        '"grades": {"correct": true, "faithful": true, "complete": true}}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no relevant grade for: How long"):
        load_gradings(path)


def test_a_grading_for_another_answer_is_out_of_date() -> None:
    gradings = [graded("How long?", "yyyy", "Within 30 days.")]
    assert current(gradings, "How long?", "Within 30 days.")
    assert not current(gradings, "How long?", "Within 60 days.")


def test_counts_each_criterion_and_all_four() -> None:
    gradings = [
        graded("one", "yyyy"),
        graded("two", "yyny"),
        graded("three", "nyyy"),
    ]
    assert counts(gradings) == {
        "correct": 2,
        "faithful": 3,
        "complete": 2,
        "relevant": 3,
        "all four": 1,
    }


def test_agreement_lists_where_the_check_and_the_grading_differ() -> None:
    gradings = [graded("one", "yyyy"), graded("two", "yyny")]
    found = agreement("patterns", "complete", gradings, lambda grading: True)
    assert (found.same, found.total) == (1, 2)
    assert found.differ == [("two", True)]


def test_patterns_stand_in_for_correct_complete_and_a_good_answer() -> None:
    case = Case("How long?", "plain", "customer", [], ["60 days"])
    gradings = [graded("How long?", "yyny", "Within 60 days [1].")]
    found = agreements(gradings, {"How long?": case})
    assert [(item.check, item.criterion) for item in found] == [
        ("patterns", "correct"),
        ("patterns", "complete"),
        ("patterns", "all four"),
    ]
    # The pattern matches a half answer: it agrees on correct and differs
    # on complete.
    assert [item.same for item in found] == [1, 0, 0]
