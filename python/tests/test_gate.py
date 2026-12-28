import json
from pathlib import Path

import pytest

from docqa.gate import (
    Check,
    Scores,
    Threshold,
    check,
    load_scores,
    load_thresholds,
    lost_and_gained,
    markdown,
    save_scores,
    signed,
    summary,
    table,
)
from docqa.quality import NAMES

REPOSITORY = Path(__file__).parents[2]


def scores(values: dict[str, float | None], **cases: float) -> Scores:
    return Scores(values, dict(cases))


def test_thresholds_are_read_with_a_floor_a_drop_or_both(
    tmp_path: Path,
) -> None:
    path = tmp_path / "thresholds.toml"
    path.write_text(
        '["recall@3"]\nfloor = 0.9\ndrop = 0\n\n'
        "[MRR]\nfloor = 0.8\n\n[faithful]\ndrop = 0.15\n"
    )
    assert load_thresholds(path) == [
        Threshold("recall@3", 0.9, 0.0),
        Threshold("MRR", 0.8, None),
        Threshold("faithful", None, 0.15),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[MRR]\nfloor = 0.8\nceiling = 1\n", "MRR has ceiling"),
        ("[MRR]\n", "MRR has neither a floor nor a drop"),
        ("MRR = 0.8\n", "MRR is not a table of floor and drop"),
    ],
)
def test_a_threshold_with_a_mistake_is_refused(
    tmp_path: Path, text: str, message: str
) -> None:
    # A misspelled key would otherwise hold the score to nothing, and the
    # gate would pass every change without a word.
    path = tmp_path / "thresholds.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_thresholds(path)


def test_a_score_under_its_floor_fails_even_when_it_did_not_drop() -> None:
    item = Check(Threshold("recall@3", 0.9, 0.0), base=0.85, head=0.85)
    assert item.failures == ["under the floor 0.90"]


def test_a_drop_larger_than_allowed_fails_and_an_equal_one_passes() -> None:
    allowed = Threshold("MRR", None, 0.03)
    assert Check(allowed, base=0.89, head=0.86).passed
    assert Check(allowed, base=0.89, head=0.85).failures == [
        "dropped 0.04, more than 0.03"
    ]


def test_scores_are_checked_as_they_are_printed() -> None:
    # 0.86 - 0.89 is -0.030000000000000027 as a float, and 0.607 prints as
    # 0.61: the row must not say 0.61 and fail a floor of 0.61.
    assert Check(Threshold("x", None, 0.03), 0.89, 0.86).passed
    assert Check(Threshold("x", 0.61, None), 0.67, 0.607).passed
    assert Check(Threshold("x", None, 0.0), 0.4567, 0.4612).change == 0.0


def test_a_change_of_nothing_is_never_printed_as_minus_zero() -> None:
    assert signed(0.0) == "+0.00"
    assert signed(-0.04) == "-0.04"


def test_only_thresholds_whose_score_both_files_have_are_checked() -> None:
    thresholds = [
        Threshold("recall@3", 0.9, 0.0),
        Threshold("faithful", None, 0.15),
    ]
    base = scores({"recall@3": 0.97, "MRR": 0.89})
    head = scores({"recall@3": 0.93})
    assert check(base, head, thresholds) == [Check(thresholds[0], 0.97, 0.93)]


def test_lost_and_gained_compare_each_shared_question() -> None:
    base = scores({}, a=1.0, b=1.0, c=0.0, d=0.5)
    head = scores({}, a=1.0, b=0.0, c=1.0, e=1.0)
    assert lost_and_gained(base, head) == (["b"], ["c"])


def test_saved_scores_are_read_back(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    save_scores(
        path, "rerank", {"recall@3": 0.97}, {"Entregam no Brasil?": 1}
    )
    assert load_scores(path) == scores(
        {"recall@3": 0.97}, **{"Entregam no Brasil?": 1.0}
    )
    # The question is kept as it was written, not as \u escapes.
    assert "Entregam no Brasil?" in path.read_text(encoding="utf-8")


def test_a_run_gives_each_criterions_kappa(tmp_path: Path) -> None:
    path = tmp_path / "001.json"
    run = {
        "run": 1,
        "scores": {
            "faithful": {"kappa": 0.46, "caught": 5},
            "all four": {"kappa": 0.71, "caught": 23},
        },
        "answers": [],
    }
    path.write_text(json.dumps(run))
    assert load_scores(path) == scores({"faithful": 0.46, "all four": 0.71})


def test_a_run_keeps_a_kappa_the_judge_could_not_give(
    tmp_path: Path,
) -> None:
    # calibrate writes null for a criterion with no kappa, when the judge and
    # the labels said yes to every answer the judge graded.
    path = tmp_path / "007.json"
    run = {"scores": {"correct": {"kappa": None}}, "answers": []}
    path.write_text(json.dumps(run))
    assert load_scores(path) == scores({"correct": None})


def test_a_score_one_side_lacks_fails_and_prints_as_a_dash() -> None:
    # An unmeasured score proves nothing, so it never passes the gate.
    lacking = [
        Check(Threshold("correct", None, 0.15), 0.67, None),
        Check(Threshold("relevant", None, 0.1), None, 0.11),
        Check(Threshold("complete", 0.5, 0.1), None, None),
    ]
    assert [item.change for item in lacking] == [None, None, None]
    assert [item.failures for item in lacking] == [
        ["no score in the head"],
        ["no score in the base"],
        ["no score in the base and the head"],
    ]
    assert table(lacking)[1:] == [
        "correct    0.67      -       -      -  0.15  fail: no score in the "
        "head",
        "relevant      -   0.11       -      -  0.10  fail: no score in the "
        "base",
        "complete      -      -       -   0.50  0.10  fail: no score in the "
        "base and the head",
    ]
    assert summary(lacking) == "fail, 3 of 3 scores"
    assert markdown(lacking[:1], [], []).splitlines()[4] == (
        "| correct | 0.67 | - | - | - | 0.15 | **fail**: no score in the "
        "head |"
    )


def test_the_table_and_the_summary_name_each_failure() -> None:
    checks = [
        Check(Threshold("recall@3", 0.9, 0.0), 0.97, 0.93),
        Check(Threshold("relevant", None, 0.1), 0.11, -0.09),
        Check(Threshold("MRR", 0.8, 0.03), 0.89, 0.87),
    ]
    assert table(checks) == [
        "score      base   head  change  floor  drop  result",
        "recall@3   0.97   0.93   -0.04   0.90  0.00  fail: dropped 0.04, "
        "more than 0.00",
        "relevant   0.11  -0.09   -0.20      -  0.10  fail: dropped 0.20, "
        "more than 0.10",
        "MRR        0.89   0.87   -0.02   0.80  0.03  pass",
    ]
    assert summary(checks) == "fail, 2 of 3 scores"
    assert summary(checks[2:]) == "pass, 1 of 1 scores"


def test_the_markdown_has_a_title_a_table_and_the_lost_questions() -> None:
    checks = [Check(Threshold("recall@3", 0.9, 0.0), 0.97, 0.93)]
    text = markdown(checks, ["Entregam no Brasil?"], [])
    assert text.splitlines() == [
        "### DocQA evals: fail",
        "",
        "| score | base | head | change | floor | drop | result |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        "| recall@3 | 0.97 | 0.93 | -0.04 | 0.90 | 0.00 | **fail**: "
        "dropped 0.04, more than 0.00 |",
        "",
        "Lost: recall@3 fell with this change: 1",
        "",
        "- Entregam no Brasil?",
    ]
    passing = [Check(Threshold("recall@3", 0.9, 0.0), 0.93, 0.97)]
    assert markdown(passing, [], ["Entregam no Brasil?"]).startswith(
        "### DocQA evals: pass\n"
    )


def test_docqas_thresholds_name_scores_that_docqa_writes() -> None:
    # A name docqa compare --save or a run never writes would make its
    # threshold check nothing, and pass every change.
    written = {"found", "recall@3", "nDCG@3", "MRR", "recall@10", *NAMES}
    thresholds = load_thresholds(REPOSITORY / "evals" / "thresholds.toml")
    assert {threshold.name for threshold in thresholds} <= written


def test_the_base_is_measured_on_the_heads_questions() -> None:
    # A pull request that adds a case changes questions.json. If the base
    # kept its own questions, the head's average would take in the new,
    # often hard case alone and the gate would blame the change for it.
    workflow = Path(__file__).parents[2] / ".github/workflows/evals.yml"
    text = workflow.read_text(encoding="utf-8")
    base_step = text.split("- name: Measure the base")[1].split("- name:")[0]
    copy = 'cp ../evals/questions.json "$RUNNER_TEMP/base/evals/'
    assert copy in base_step
    assert base_step.index(copy) < base_step.index("docqa compare")
