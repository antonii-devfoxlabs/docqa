from docqa.calibrate import MIN_KAPPA, Calibration, part_of, split
from docqa.review import Table


def test_split_halves_the_answers_the_same_way_for_a_seed() -> None:
    tune, check = split(49, 1)
    assert len(tune) == 25
    assert len(check) == 24
    assert sorted(tune + check) == list(range(49))
    assert (tune, check) == split(49, 1)
    assert split(49, 2) != (tune, check)


def test_part_of_picks_all_or_one_half() -> None:
    tune, check = split(10, 3)
    assert part_of(10, "all", 3) == list(range(10))
    assert part_of(10, "tune", 3) == tune
    assert part_of(10, "check", 3) == check


def test_caught_and_kept_count_both_directions() -> None:
    # The labels are the first grader, the judge the second: 32 both yes,
    # 1 both no, 7 the labels alone passed, 9 the judge alone passed.
    found = Calibration("relevant", Table("relevant", 32, 1, 7, 9))
    assert (found.caught, found.failures) == (1, 10)
    assert (found.kept, found.passes) == (32, 39)


def test_the_judge_grades_a_criterion_only_from_the_bar() -> None:
    # The relevant row above: 67% agreement, and a kappa below 0.
    assert not Calibration(
        "relevant", Table("relevant", 32, 1, 7, 9)
    ).trusted(MIN_KAPPA)
    # complete: 25 both yes, 16 both no, 5 and 3 apart; kappa 0.66.
    complete = Calibration("complete", Table("complete", 25, 16, 5, 3))
    assert complete.trusted(MIN_KAPPA)
    assert not complete.trusted(0.7)


def test_no_kappa_is_never_trusted() -> None:
    # Labels and judge pass everything: chance is 1, and kappa is None.
    assert not Calibration("correct", Table("correct", 10, 0, 0, 0)).trusted(
        0.0
    )
