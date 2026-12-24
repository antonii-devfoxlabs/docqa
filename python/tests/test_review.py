import pytest

from docqa.quality import NAMES, Grading
from docqa.review import (
    ALL_FOUR,
    Table,
    differences,
    pair_gradings,
    sample,
    table,
)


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


def test_pair_gradings_matches_question_and_answer() -> None:
    first = [graded("a", "yyyy"), graded("b", "yyyy"), graded("c", "yyyy")]
    second = [
        graded("c", "nyyy"),
        graded("a", "yyyy"),
        graded("b", "yyyy", answer="Another answer."),
        graded("d", "yyyy"),
    ]
    paired, only_first, only_second = pair_gradings(first, second)
    # In the first file's order; b's second grading graded another answer.
    assert [pair.first.question for pair in paired] == ["a", "c"]
    assert paired[1].second.grades["correct"] is False
    assert (only_first, only_second) == (1, 2)


def test_table_counts_the_four_cells() -> None:
    first = [
        graded("1", "yyyy"),
        graded("2", "yyyy"),
        graded("3", "nyyy"),
        graded("4", "nyyy"),
        graded("5", "yyyy"),
    ]
    second = [
        graded("1", "yyyy"),
        graded("2", "nyyy"),
        graded("3", "nyyy"),
        graded("4", "yyyy"),
        graded("5", "yyyy"),
    ]
    paired, _, _ = pair_gradings(first, second)
    cells = table(paired, "correct")
    assert cells == Table("correct", 2, 1, 1, 1)
    assert cells.total == 5
    assert cells.agreement == pytest.approx(3 / 5)


def test_chance_and_kappa_follow_cohen() -> None:
    # 20 answers: both yes 15, both no 2, first alone yes 2, second 1.
    cells = Table("faithful", 15, 2, 2, 1)
    first_yes, second_yes = 17 / 20, 16 / 20
    chance = first_yes * second_yes + (1 - first_yes) * (1 - second_yes)
    assert cells.chance == pytest.approx(chance)
    assert cells.kappa == pytest.approx((17 / 20 - chance) / (1 - chance))


def test_a_grader_who_always_says_yes_agrees_often_but_kappa_is_zero() -> (
    None
):
    # The first grader passes 42 of 49; the second passes everything.
    cells = Table("correct", 42, 0, 0, 7)
    assert cells.agreement == pytest.approx(42 / 49)
    assert cells.kappa == pytest.approx(0)


def test_kappa_is_none_when_chance_alone_agrees_on_everything() -> None:
    assert Table("relevant", 10, 0, 0, 0).kappa is None


def test_full_agreement_on_both_grades_is_kappa_one() -> None:
    assert Table("complete", 6, 4, 0, 0).kappa == pytest.approx(1)


def test_all_four_reads_a_good_answer() -> None:
    first = [graded("1", "yyyy"), graded("2", "yyny")]
    second = [graded("1", "yyyn"), graded("2", "yyyy")]
    paired, _, _ = pair_gradings(first, second)
    assert table(paired, ALL_FOUR) == Table(ALL_FOUR, 0, 0, 1, 1)


def test_differences_lists_the_answers_graded_differently() -> None:
    first = [graded("1", "yyyy"), graded("2", "yyyy"), graded("3", "yyny")]
    second = [graded("1", "yyyy"), graded("2", "ynyy"), graded("3", "yyyy")]
    paired, _, _ = pair_gradings(first, second)
    assert [
        pair.first.question for pair in differences(paired, "faithful")
    ] == ["2"]
    assert [
        pair.first.question for pair in differences(paired, "complete")
    ] == ["3"]
    assert differences(paired, "correct") == []


def test_sample_is_the_same_for_the_same_seed_and_in_order() -> None:
    picked = sample(49, 20, seed=1)
    assert picked == sample(49, 20, seed=1)
    assert picked == sorted(picked)
    assert len(set(picked)) == 20
    assert all(0 <= number < 49 for number in picked)
    assert picked != sample(49, 20, seed=2)


def test_a_sample_as_large_as_the_set_is_the_whole_set() -> None:
    assert sample(5, 5, seed=1) == [0, 1, 2, 3, 4]
    assert sample(5, 9, seed=1) == [0, 1, 2, 3, 4]
