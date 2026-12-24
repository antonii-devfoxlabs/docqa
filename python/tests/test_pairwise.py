import json
from collections.abc import Callable
from pathlib import Path

import pytest

from docqa.ingest import Metadata, Passage
from docqa.pairwise import (
    FIRST,
    FLIPPED,
    NEW,
    OLD,
    PADDING_AFTER,
    PADDING_BEFORE,
    PICK,
    PICK_TOKENS,
    SAME,
    SECOND,
    SYSTEM,
    TIE,
    BothOrders,
    Comparison,
    Preference,
    agreement,
    compare_answers,
    compare_both_orders,
    letters,
    load_preferences,
    pad,
    pair_prompt,
    read_pick,
    saved_pick,
    tally,
    tally_both,
    win_rate,
)

META = Metadata("Lamp shades", "2026-11-20", "", "public")
COLOURS = Passage(
    source="lamp-shades.md",
    heading="Colours",
    text="Linen shades come in natural, white, sage green and charcoal.",
    meta=META,
)
QUESTION = "What colours do linen shades come in, and do you sell bulbs?"
OLD_ANSWER = (
    "Natural, white, sage green and charcoal. Yes, we sell bulbs. [1]"
)
NEW_ANSWER = (
    "Natural, white, sage green and charcoal. [1] I don't know about the "
    "rest."
)


def test_pair_prompt_gives_rules_passages_question_then_a_and_b() -> None:
    prompt = pair_prompt(QUESTION, [COLOURS], OLD_ANSWER, NEW_ANSWER)
    assert prompt.startswith(PICK)
    order = [
        prompt.index("[1] lamp-shades.md, Lamp shades, 2026-11-20"),
        prompt.index(f"Question: {QUESTION}"),
        prompt.index(f"Answer A:\n<answer>\n{OLD_ANSWER}\n</answer>"),
        prompt.index(f"Answer B:\n<answer>\n{NEW_ANSWER}\n</answer>"),
    ]
    assert order == sorted(order)


def test_read_pick_takes_the_last_better_line() -> None:
    reply = "Reason: A says more than B.\nBetter: B"
    assert read_pick(reply) == SECOND
    assert read_pick("Better: a\n\nBetter: **tie**") == TIE
    assert read_pick("**Better:** A") == FIRST
    assert read_pick("better: Tie.") == TIE


def test_read_pick_is_none_without_a_better_line() -> None:
    assert read_pick("B is better, because it declines the bulbs.") is None
    assert read_pick("Better: both") is None


def test_the_same_answer_twice_is_same_and_asks_nothing() -> None:
    asked: list[str] = []

    def ask(system: str, prompt: str, tokens: int) -> str:
        asked.append(prompt)
        return "Better: A"

    item = compare_answers(QUESTION, OLD_ANSWER, OLD_ANSWER, [COLOURS], ask)
    assert item.winner == SAME
    assert item.reply == ""
    assert asked == []


def test_compare_answers_asks_once_with_the_old_answer_first() -> None:
    asked: list[tuple[str, str, int]] = []

    def ask(system: str, prompt: str, tokens: int) -> str:
        asked.append((system, prompt, tokens))
        return "Reason: A says the shop sells bulbs.\nBetter: B"

    item = compare_answers(QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], ask)
    assert asked == [
        (
            SYSTEM,
            pair_prompt(QUESTION, [COLOURS], OLD_ANSWER, NEW_ANSWER),
            PICK_TOKENS,
        )
    ]
    assert item.pick == SECOND
    assert item.winner == NEW


def test_winner_names_each_pick_and_none_for_no_pick() -> None:
    def item(pick: str | None) -> Comparison:
        return Comparison(QUESTION, OLD_ANSWER, NEW_ANSWER, "", pick)

    assert item(FIRST).winner == OLD
    assert item(SECOND).winner == NEW
    assert item(TIE).winner == TIE
    assert item(None).winner is None


def test_tally_counts_every_winner_and_no_pick() -> None:
    def item(new: str, pick: str | None) -> Comparison:
        return Comparison(QUESTION, OLD_ANSWER, new, "", pick)

    compared = [
        item(NEW_ANSWER, SECOND),
        item(NEW_ANSWER, SECOND),
        item(NEW_ANSWER, FIRST),
        item(NEW_ANSWER, TIE),
        item(OLD_ANSWER, None),
        item(NEW_ANSWER, None),
    ]
    assert tally(compared) == {
        NEW: 2,
        OLD: 1,
        TIE: 1,
        SAME: 1,
        "none": 1,
    }


def test_win_rate_leaves_out_ties_and_same_answers() -> None:
    counts = {NEW: 3, OLD: 1, TIE: 5, SAME: 40, "none": 0}
    assert win_rate(counts) == 0.75
    assert win_rate({NEW: 0, OLD: 0, TIE: 2, SAME: 1, "none": 0}) is None


def test_load_preferences_reads_picks_and_refuses_others(
    tmp_path: Path,
) -> None:
    path = tmp_path / "preferences.json"
    item = {
        "question": QUESTION,
        "old": OLD_ANSWER,
        "new": NEW_ANSWER,
        "better": "new",
        "note": "no passage says the shop sells bulbs",
    }
    path.write_text(json.dumps([item, {**item, "question": "x"}]))
    loaded = load_preferences(path)
    assert loaded[0] == Preference(
        QUESTION, OLD_ANSWER, NEW_ANSWER, NEW, item["note"]
    )
    del item["note"]
    path.write_text(json.dumps([{**item, "better": "B"}]))
    with pytest.raises(ValueError, match="better must be old, new or tie"):
        load_preferences(path)


def test_agreement_counts_only_picked_pairs_that_still_match() -> None:
    def item(new: str, pick: str | None) -> Comparison:
        return Comparison(QUESTION, OLD_ANSWER, new, "", pick)

    preferences = [
        Preference(QUESTION, OLD_ANSWER, NEW_ANSWER, NEW, ""),
        Preference(QUESTION, OLD_ANSWER, "Natural and white. [1]", TIE, ""),
        Preference(QUESTION, OLD_ANSWER, OLD_ANSWER, TIE, ""),
    ]
    compared = [
        item(NEW_ANSWER, SECOND),
        item("Natural and white. [1]", FIRST),
        item(OLD_ANSWER, None),
        item("An answer nobody picked.", FIRST),
    ]
    assert saved_pick(compared[3], preferences) is None
    assert agreement(compared, preferences) == {
        NEW: {NEW: 1, OLD: 0, TIE: 0, "none": 0},
        OLD: {NEW: 0, OLD: 0, TIE: 0, "none": 0},
        TIE: {NEW: 0, OLD: 1, TIE: 0, "none": 0},
    }


def always(letter: str) -> Callable[[str, str, int], str]:
    """A judge that picks the same place whatever the answers say."""

    def ask(system: str, prompt: str, tokens: int) -> str:
        return f"Reason: it reads better.\nBetter: {letter}"

    return ask


def by_content(system: str, prompt: str, tokens: int) -> str:
    """A judge that picks the answer saying "bulbs" wherever it stands."""
    if "bulbs" in prompt.split("Answer B:")[0].split("Answer A:")[1]:
        return "Reason: A answers both parts.\nBetter: A"
    return "Reason: B answers both parts.\nBetter: B"


def test_compare_answers_can_show_the_new_answer_first() -> None:
    prompts: list[str] = []

    def ask(system: str, prompt: str, tokens: int) -> str:
        prompts.append(prompt)
        return "Reason: A is better.\nBetter: A"

    item = compare_answers(
        QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], ask, old_first=False
    )
    assert f"Answer A:\n<answer>\n{NEW_ANSWER}" in prompts[0]
    assert f"Answer B:\n<answer>\n{OLD_ANSWER}" in prompts[0]
    # A is the new answer now, so picking A means the new prompt won.
    assert item.winner == NEW


def test_both_orders_keep_a_winner_only_when_they_agree() -> None:
    agreed = compare_both_orders(
        QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], by_content
    )
    assert (agreed.old_first.pick, agreed.new_first.pick) == (FIRST, SECOND)
    assert agreed.winner == OLD
    flipped = compare_both_orders(
        QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], always(SECOND)
    )
    assert flipped.winner == FLIPPED
    assert (flipped.question, flipped.old, flipped.new) == (
        QUESTION,
        OLD_ANSWER,
        NEW_ANSWER,
    )


def test_both_orders_ask_nothing_for_the_same_answer_twice() -> None:
    def ask(system: str, prompt: str, tokens: int) -> str:
        raise AssertionError("the judge was asked")

    pair = compare_both_orders(QUESTION, OLD_ANSWER, OLD_ANSWER, [], ask)
    assert pair.winner == SAME


def test_both_orders_give_no_winner_when_a_reply_has_no_pick() -> None:
    first = Comparison(QUESTION, OLD_ANSWER, NEW_ANSWER, "Better: A", FIRST)
    second = Comparison(QUESTION, OLD_ANSWER, NEW_ANSWER, "", None, False)
    assert BothOrders(first, second).winner is None


def test_a_tie_and_a_side_count_as_flipped() -> None:
    first = Comparison(QUESTION, OLD_ANSWER, NEW_ANSWER, "", TIE)
    second = Comparison(QUESTION, OLD_ANSWER, NEW_ANSWER, "", SECOND, False)
    assert BothOrders(first, second).winner == FLIPPED


def test_letters_count_the_pick_of_each_order() -> None:
    pairs = [
        compare_both_orders(
            QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], always(SECOND)
        ),
        compare_both_orders(
            QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], always(SECOND)
        ),
        compare_both_orders(
            QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], by_content
        ),
        compare_both_orders(QUESTION, OLD_ANSWER, OLD_ANSWER, [], by_content),
    ]
    found = letters(pairs)
    assert found[SECOND][SECOND] == 2
    assert found[FIRST][SECOND] == 1
    # The pair with the same answer twice is not a pick at all.
    assert sum(sum(row.values()) for row in found.values()) == 3


def test_tally_both_counts_flips_apart_from_ties() -> None:
    pairs = [
        compare_both_orders(
            QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], always(FIRST)
        ),
        compare_both_orders(
            QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], by_content
        ),
        compare_both_orders(QUESTION, OLD_ANSWER, OLD_ANSWER, [], by_content),
    ]
    counts = tally_both(pairs)
    assert counts == {
        NEW: 0,
        OLD: 1,
        TIE: 0,
        FLIPPED: 1,
        SAME: 1,
        "none": 0,
    }
    # A flip counts for neither side.
    assert win_rate(counts) == 0.0


def test_agreement_has_a_column_for_flips() -> None:
    pair = compare_both_orders(
        QUESTION, OLD_ANSWER, NEW_ANSWER, [COLOURS], always(SECOND)
    )
    saved = [Preference(QUESTION, OLD_ANSWER, NEW_ANSWER, OLD, "")]
    cells = agreement([pair], saved, (NEW, OLD, TIE, FLIPPED))
    assert cells[OLD] == {NEW: 0, OLD: 0, TIE: 0, FLIPPED: 1, "none": 0}


def test_pad_adds_the_same_sentences_and_keeps_the_answer() -> None:
    padded = pad(" I don't know. ")
    assert padded == f"{PADDING_BEFORE}I don't know.{PADDING_AFTER}"
    assert len(padded) > 100
