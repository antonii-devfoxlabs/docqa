import pytest

from docqa.ingest import Metadata, Passage
from docqa.judge import (
    CALIBRATED,
    PASS_SCORE,
    RULES,
    Judgement,
    Material,
    as_grading,
    build_prompt,
    build_whole_prompt,
    judge_answer,
    judge_says,
    read_grade,
    read_reason,
    read_score,
    reason_for,
    scores_by_grade,
    tally,
)
from docqa.quality import CRITERIA, NAMES, Grading

META = Metadata("Returns policy", "2026-12-01", "", "public")
SENT = Passage("returns-policy.md", "Unused items", "Within 60 days.", META)
OLD = Passage("help-faq.md", "Returns", "Within 30 days.", META)
MATERIAL = Material(
    question="How long can I send a mug back?",
    answer="You have 60 days [1].",
    sent=[SENT, OLD],
    reference=[SENT],
    points=["60 days from delivery", "unused and in its original box"],
)
BY_NAME = {criterion.name: criterion for criterion in CRITERIA}


def test_every_criterion_has_a_rule() -> None:
    assert set(RULES) == set(NAMES)


def test_the_prompt_holds_the_rule_the_examples_and_the_answer() -> None:
    prompt = build_prompt(BY_NAME["complete"], MATERIAL, "examples")
    assert prompt.startswith("Grade one criterion only: complete.")
    assert RULES["complete"] in prompt
    assert f"An answer that passes: {BY_NAME['complete'].passes}" in prompt
    assert "Points:\n- 60 days from delivery\n- unused and" in prompt
    assert "<answer>\nYou have 60 days [1].\n</answer>" in prompt
    assert prompt.endswith("Grade: yes or no")


def test_a_bare_prompt_has_no_examples() -> None:
    prompt = build_prompt(BY_NAME["complete"], MATERIAL, "bare")
    assert "An answer that passes" not in prompt
    assert RULES["complete"] in prompt


def test_each_criterion_reads_its_own_yardstick() -> None:
    correct = build_prompt(BY_NAME["correct"], MATERIAL, "examples")
    faithful = build_prompt(BY_NAME["faithful"], MATERIAL, "examples")
    relevant = build_prompt(BY_NAME["relevant"], MATERIAL, "examples")
    # Correct reads the reference: the one passage that holds the answer.
    assert "Reference passages:\n[1] returns-policy.md > Unused items" in (
        correct
    )
    assert "help-faq.md" not in correct
    # Faithful reads both passages DocQA sent.
    assert "[2] help-faq.md > Returns\nWithin 30 days." in faithful
    # Relevant reads the question alone.
    assert "Passages DocQA sent:" not in relevant
    assert "Reference passages:" not in relevant
    assert "Points:" not in relevant


def test_the_scale_asks_for_a_score() -> None:
    prompt = build_prompt(BY_NAME["correct"], MATERIAL, "scale")
    assert "4: it meets it, with a small slip" in prompt
    assert prompt.endswith("Score: a number from 1 to 5")


def test_the_whole_prompt_has_no_rubric() -> None:
    prompt = build_whole_prompt(MATERIAL)
    assert prompt.startswith("Is this a good answer")
    assert not any(rule in prompt for rule in RULES.values())


@pytest.mark.parametrize(
    ("reply", "grade"),
    [
        ("Reason: all there.\nGrade: yes", True),
        ("Reason: no box.\nGrade: No", False),
        ("Reason: x\n**Grade:** yes", True),
        # The last grade line counts: the judge changed its mind.
        ("Grade: yes\nOn second thought:\nGrade: no", False),
        ("The answer is fine.", None),
        ("Reason: yes, it is complete.", None),
    ],
)
def test_the_grade_is_read_from_the_grade_line(
    reply: str, grade: bool | None
) -> None:
    assert read_grade(reply) is grade


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        ("Reason: x\nScore: 4", 4),
        ("Reason: x\nScore: 5/5", 5),
        ("Reason: x\nScore: 7", None),
        ("Reason: I would give it 4.", None),
    ],
)
def test_the_score_is_read_from_the_score_line(
    reply: str, score: int | None
) -> None:
    assert read_score(reply) == score


def test_the_judge_is_asked_once_per_criterion() -> None:
    asked: list[str] = []

    def ask(system: str, prompt: str) -> str:
        asked.append(prompt)
        return (
            "Reason: x\nGrade: no"
            if "complete" in prompt[:40]
            else ("Reason: x\nGrade: yes")
        )

    judgements = judge_answer(MATERIAL, "examples", ask)
    assert [judgement.criterion for judgement in judgements] == list(NAMES)
    assert [judgement.passed for judgement in judgements] == [
        True,
        True,
        False,
        True,
    ]
    assert len(asked) == 4


def test_the_whole_style_asks_once() -> None:
    judgements = judge_answer(
        MATERIAL, "whole", lambda system, prompt: "Grade: yes"
    )
    assert judgements == [Judgement("all four", "Grade: yes", True)]


def test_a_score_passes_from_the_pass_score_up() -> None:
    scores = iter([PASS_SCORE, PASS_SCORE - 1, 5, 1])
    judgements = judge_answer(
        MATERIAL, "scale", lambda system, prompt: f"Score: {next(scores)}"
    )
    assert [judgement.passed for judgement in judgements] == [
        True,
        False,
        True,
        False,
    ]
    assert [judgement.score for judgement in judgements] == [4, 3, 5, 1]


def judged(*grades: bool | None) -> list[Judgement]:
    return [
        Judgement(name, "", grade)
        for name, grade in zip(NAMES, grades, strict=True)
    ]


def test_a_good_answer_needs_every_grade() -> None:
    assert judge_says(judged(True, True, True, True), "all four") is True
    assert judge_says(judged(True, True, False, True), "all four") is False
    assert judge_says(judged(True, None, True, True), "all four") is None
    whole = [Judgement("all four", "", False)]
    assert judge_says(whole, "all four") is False


def grading(question: str, *grades: bool) -> Grading:
    return Grading(question, "", dict(zip(NAMES, grades, strict=True)))


def test_the_tally_counts_both_ways_of_differing() -> None:
    gradings = [
        grading("a", True, True, True, True),
        grading("b", True, True, False, True),
        grading("c", True, True, True, True),
        grading("d", True, True, False, True),
    ]
    found = tally(
        "complete",
        gradings,
        [
            judged(True, True, True, True),
            judged(True, True, True, True),
            judged(True, True, False, True),
            judged(True, True, None, True),
        ],
    )
    assert (found.person, found.judge, found.same) == (2, 2, 1)
    assert found.only_judge_yes == ["b"]
    assert found.only_judge_no == ["c"]
    assert found.no_grade == ["d"]


def test_scores_are_kept_apart_by_the_persons_grade() -> None:
    gradings = [
        grading("a", True, True, True, True),
        grading("b", False, True, True, True),
    ]
    scored = [
        [Judgement("correct", "", True, 5)],
        [Judgement("correct", "", True, 4)],
    ]
    assert scores_by_grade("correct", gradings, scored) == {
        True: [5],
        False: [4],
    }


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (
            "Reason: it leaves out the wattage.\nGrade: no",
            "it leaves out the wattage.",
        ),
        ("**Reason:** too long.\nGrade: no", "too long."),
        (
            "It is fine,\nreally.\nGrade: yes",
            "It is fine, really. Grade: yes",
        ),
    ],
)
def test_read_reason_takes_the_reason_line(reply: str, reason: str) -> None:
    assert read_reason(reply) == reason


def test_reason_for_one_criterion_and_not_for_all_four() -> None:
    judgements = [
        Judgement("correct", "Reason: true.\nGrade: yes", True),
        Judgement("complete", "Reason: no watts.\nGrade: no", False),
    ]
    assert reason_for(judgements, "complete") == "no watts."
    assert reason_for(judgements, "all four") is None


def test_the_calibrated_style_takes_the_calibrated_rules() -> None:
    for name in NAMES:
        prompt = build_prompt(BY_NAME[name], MATERIAL, "calibrated")
        assert CALIBRATED[name] in prompt
        assert f"An answer that passes: {BY_NAME[name].passes}" in prompt
    # Only faithful and relevant were changed by the calibration.
    changed = [name for name in NAMES if CALIBRATED[name] != RULES[name]]
    assert changed == ["faithful", "relevant"]


def test_the_calibrated_style_shows_the_passages_dates() -> None:
    # The examples style shows no date, so a judge could not check a
    # claim about one ("[2] was last updated on ...").
    examples = build_prompt(BY_NAME["faithful"], MATERIAL, "examples")
    calibrated = build_prompt(BY_NAME["faithful"], MATERIAL, "calibrated")
    assert "2026-12-01" not in examples
    assert (
        "[1] returns-policy.md, Returns policy, 2026-12-01\nUnused items\n"
        "Within 60 days." in calibrated
    )
    correct = build_prompt(BY_NAME["correct"], MATERIAL, "calibrated")
    assert (
        "Reference passages:\n[1] returns-policy.md, Returns policy, "
        "2026-12-01" in correct
    )


def test_as_grading_turns_the_judges_replies_into_a_grading() -> None:
    judgements = [
        Judgement("correct", "Reason: true.\nGrade: yes", True),
        Judgement("faithful", "Reason: true.\nGrade: yes", True),
        Judgement("complete", "Reason: no box.\nGrade: no", False),
        Judgement("relevant", "Reason: on topic.\nGrade: yes", True),
    ]
    grading = as_grading("Q?", "A.", judgements)
    assert grading == Grading(
        "Q?",
        "A.",
        {
            "correct": True,
            "faithful": True,
            "complete": False,
            "relevant": True,
        },
        {"complete": "no box."},
    )


def test_as_grading_leaves_out_an_answer_with_no_grade() -> None:
    judgements = [
        Judgement(name, "Reason: fine.\nGrade: yes", True) for name in NAMES
    ]
    judgements[1] = Judgement("faithful", "It depends.", None)
    assert as_grading("Q?", "A.", judgements) is None
    assert as_grading("Q?", "A.", judgements[:2]) is None
