import json
from pathlib import Path

from docqa.abstain import (
    ANSWER,
    DECLINE,
    OUTCOMES,
    PART,
    RIGHT,
    STANCE_TOKENS,
    SYSTEM,
    WRONG,
    Abstention,
    expected,
    judge_abstention,
    read_stance,
    stance_prompt,
    table,
)
from docqa.evaluate import Case, Label, load_cases
from docqa.ingest import Metadata, Passage

META = Metadata("Shipping and delivery", "2026-11-20", "", "public")
TIMES = Passage(
    source="shipping.html",
    heading="Delivery times",
    text="Delivery then takes 2 to 4 working days in the rest of the "
    "European Union.",
    meta=META,
)
WRAPPING = Passage(
    source="shipping.html",
    heading="Gift wrapping",
    text="For 3 euros, the shop wraps each item in coloured paper.",
    meta=META,
)


def case(missing: list[str]) -> Case:
    return Case(
        question="How long does delivery to Spain take, and can I choose a "
        "time slot for it?",
        kind="partly",
        reader="customer",
        passages=[Label("shipping.html", "Delivery times", "")],
        must=[],
        missing=missing,
    )


def test_expected_answer_when_the_answer_was_sent() -> None:
    assert expected(case([]), [WRAPPING, TIMES]) == ANSWER


def test_expected_part_when_the_case_lists_what_is_missing() -> None:
    assert expected(
        case(["Whether a time slot can be chosen."]), [TIMES]
    ) == (PART)


def test_expected_decline_when_the_answer_was_not_sent() -> None:
    # The documents answer it, but search did not send that passage:
    # from what it was given, DocQA should decline.
    assert expected(case([]), [WRAPPING]) == DECLINE
    assert expected(case(["Whether a time slot can be chosen."]), []) == (
        DECLINE
    )


def test_expected_decline_for_a_question_with_no_answer() -> None:
    no_answer = Case(
        "Do you sell coffee beans?", "no answer", "customer", [], []
    )
    assert expected(no_answer, [TIMES, WRAPPING]) == DECLINE


def test_read_stance_reads_only_the_last_stance_line() -> None:
    reply = "Reason: it answers the first part and declines the second.\n"
    assert read_stance(reply + "Stance: part") == PART
    assert read_stance(reply + "**Stance:** Decline") == DECLINE
    assert read_stance("Stance: answer\nStance: decline") == DECLINE
    assert read_stance("Reason: it does not answer.") is None


def test_outcomes_name_every_pair_once_right_or_wrong() -> None:
    behaviours = (ANSWER, PART, DECLINE)
    assert set(OUTCOMES) == {
        (should, did) for should in behaviours for did in behaviours
    }
    assert set(OUTCOMES.values()) == set(RIGHT) | set(WRONG)
    assert not set(RIGHT) & set(WRONG)
    for behaviour in behaviours:
        assert OUTCOMES[(behaviour, behaviour)] in RIGHT
    assert OUTCOMES[(DECLINE, PART)] == "invented"
    assert OUTCOMES[(PART, ANSWER)] == "gap filled"


def test_an_answer_with_no_stance_has_no_outcome() -> None:
    item = Abstention("q", "a", ANSWER, "Reason: unclear.", None)
    assert item.outcome is None
    assert Abstention("q", "a", ANSWER, "", DECLINE).outcome == "refused"


def test_judge_abstention_sends_the_question_and_answer_not_passages() -> (
    None
):
    asked: list[tuple[str, str, int]] = []

    def ask(system: str, prompt: str, tokens: int) -> str:
        asked.append((system, prompt, tokens))
        return (
            "Reason: it gives the days and declines the slot.\nStance: part"
        )

    answer = "It takes 2 to 4 working days. [1] I don't know about slots."
    item = judge_abstention(
        case(["Whether a time slot can be chosen."]), answer, [TIMES], ask
    )
    assert asked == [
        (SYSTEM, stance_prompt(item.question, answer), STANCE_TOKENS)
    ]
    assert TIMES.text not in asked[0][1]
    assert answer in asked[0][1]
    assert (item.expected, item.stance, item.outcome) == (
        PART,
        PART,
        "answered the part",
    )


def test_table_counts_each_cell_and_missing_stances() -> None:
    judged = [
        Abstention("a", "", ANSWER, "", ANSWER),
        Abstention("b", "", ANSWER, "", DECLINE),
        Abstention("c", "", DECLINE, "", DECLINE),
        Abstention("d", "", PART, "", None),
    ]
    counts = table(judged)
    assert counts[ANSWER] == {ANSWER: 1, PART: 0, DECLINE: 1, "none": 0}
    assert counts[PART] == {ANSWER: 0, PART: 0, DECLINE: 0, "none": 1}
    assert counts[DECLINE][DECLINE] == 1


def test_load_cases_reads_what_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "partly.json"
    item = {
        "question": "How heavy is Harbour Small, and how long does it keep "
        "tea hot?",
        "kind": "partly",
        "passages": [{"source": "harbour-range.md", "heading": "Sizes"}],
        "must": ["780"],
        "missing": ["How long it keeps tea hot."],
    }
    path.write_text(json.dumps([item, {**item, "missing": []}]))
    loaded = load_cases(path)
    assert loaded[0].missing == ["How long it keeps tea hot."]
    assert loaded[1].missing == []


def test_partly_json_cases_each_list_what_is_missing() -> None:
    path = Path(__file__).parents[2] / "evals" / "partly.json"
    cases = load_cases(path)
    assert len(cases) == 10
    assert all(case.missing and case.passages for case in cases)
    others = ("questions.json", "no_answer.json", "held_out.json")
    asked = {
        item["question"]
        for name in others
        for item in json.loads((path.parent / name).read_text())
    }
    assert not asked & {case.question for case in cases}
