import json
from pathlib import Path

import pytest

from docqa.ingest import Metadata, Passage
from docqa.pairwise import (
    FIRST,
    NEW,
    OLD,
    PICK,
    PICK_TOKENS,
    SAME,
    SECOND,
    SYSTEM,
    TIE,
    Comparison,
    Preference,
    agreement,
    compare_answers,
    load_preferences,
    pair_prompt,
    read_pick,
    saved_pick,
    tally,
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
