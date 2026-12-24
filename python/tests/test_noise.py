from docqa.noise import interval, kappa
from docqa.runs import Graded, Moved

CRITERIA = ("correct", "faithful", "complete", "relevant")


def graded(question: str, labels: bool, judge: bool) -> Graded:
    """An answer graded on faithful only; the other criteria pass."""
    return Graded(
        question,
        f"Answer to {question}",
        {name: labels if name == "faithful" else True for name in CRITERIA},
        {name: judge if name == "faithful" else True for name in CRITERIA},
    )


def test_kappa_matches_the_four_cells() -> None:
    answers = [
        graded("A", True, True),
        graded("B", True, True),
        graded("C", False, False),
        graded("D", True, False),
    ]
    # Agreement 3/4; chance 3/4 * 2/4 + 1/4 * 2/4 = 1/2.
    assert kappa(answers, "faithful") == 0.5


def test_no_kappa_when_everything_passes() -> None:
    assert kappa([graded("A", True, True)], "faithful") is None


def test_an_interval_holds_the_change() -> None:
    first = [graded(str(n), n % 2 == 0, n % 3 == 0) for n in range(40)]
    second = [
        Graded(answer.question, answer.answer, answer.labels, answer.labels)
        for answer in first
    ]
    both = [Moved(one, two) for one, two in zip(first, second, strict=True)]
    change = kappa(second, "faithful") - kappa(first, "faithful")  # type: ignore[operator]
    low, high = interval(both, "faithful")  # type: ignore[misc]
    assert low <= change <= high
    assert low > 0


def test_the_same_seed_gives_the_same_interval() -> None:
    first = [graded(str(n), n % 2 == 0, n % 3 == 0) for n in range(30)]
    second = [graded(str(n), n % 2 == 0, n % 5 == 0) for n in range(30)]
    both = [Moved(one, two) for one, two in zip(first, second, strict=True)]
    assert interval(both, "faithful", seed=4) == interval(
        both, "faithful", seed=4
    )


def test_no_interval_when_the_kappa_never_exists() -> None:
    both = [
        Moved(graded(str(n), True, True), graded(str(n), True, True))
        for n in range(10)
    ]
    assert interval(both, "faithful") is None


def test_a_draw_keeps_each_answer_with_its_other_run() -> None:
    # The same grades in both runs: every draw compares an answer with
    # itself, so no draw can find a change.
    answers = [graded(str(n), n % 2 == 0, n % 3 == 0) for n in range(30)]
    both = [Moved(answer, answer) for answer in answers]
    assert interval(both, "faithful") == (0.0, 0.0)
