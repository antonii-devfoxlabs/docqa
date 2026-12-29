import json
from pathlib import Path

import pytest

from docqa.examples import (
    Example,
    copies_of,
    label_problems,
    load_examples,
    split,
)
from docqa.where import BOTH, PLACES, TABLES, TEXT

TRAINING = Path(__file__).parents[2] / "training"
PLACES_FILE = TRAINING / "places.json"
DRAFTS_FILE = TRAINING / "places_drafts.json"


def an_example(
    question: str, place: str = TEXT, group: str = "returns"
) -> Example:
    return Example(question, place, group, "hand")


def test_examples_are_read_without_the_decision(tmp_path: Path) -> None:
    path = tmp_path / "drafts.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "How many orders?",
                    "place": "tables",
                    "group": "orders",
                    "writer": "Granite",
                    "decision": "kept",
                }
            ]
        )
    )
    assert load_examples(path) == [
        Example("How many orders?", TABLES, "orders", "Granite")
    ]


def test_a_repeat_two_places_and_an_unknown_place_are_named() -> None:
    examples = [
        an_example("How many orders?", TABLES),
        an_example("how many orders? ", TABLES),
        an_example("How many orders?", BOTH),
        an_example("Who are you?", "nowhere"),
        an_example("Can I return a mug?"),
    ]
    assert label_problems(examples) == [
        "there twice: how many orders? ",
        "tables and also both: How many orders?",
        "no such place, nowhere: Who are you?",
    ]


def test_a_copy_is_found_by_its_words_or_by_its_meaning() -> None:
    by_words = an_example("How many orders were cancelled this year?")
    by_meaning = an_example("Can I send a sale item back?")
    other = an_example("Do you ship to Norway?")
    test = ["How many orders were cancelled?", "Are sale items returnable?"]
    vectors = {
        by_words.question: [0.0, 1.0],
        by_meaning.question: [0.96, 0.28],
        other.question: [0.0, -1.0],
        test[0]: [0.6, 0.8],
        test[1]: [1.0, 0.0],
    }
    found = copies_of([by_words, by_meaning, other], test, vectors)
    assert [(copy.example, copy.test) for copy in found] == [
        (by_words, test[0]),
        (by_meaning, test[1]),
    ]
    assert found[1].meaning == pytest.approx(0.96)


def test_the_very_same_question_is_a_copy_too() -> None:
    same = an_example("Are sale items returnable?")
    [copy] = copies_of([same], [same.question], {same.question: [1.0, 0.0]})
    assert copy.words == 1.0


def test_split_keeps_every_group_whole_and_every_place_in_both_parts() -> (
    None
):
    examples = load_examples(PLACES_FILE)
    training, validation = split(examples)
    assert len(training) + len(validation) == len(examples)
    assert not (
        {item.group for item in training}
        & {item.group for item in validation}
    )
    for place in PLACES:
        kept_back = sum(item.place == place for item in validation)
        every = sum(item.place == place for item in examples)
        assert 0.15 <= kept_back / every <= 0.25


def test_split_gives_the_same_parts_for_the_same_seed() -> None:
    examples = load_examples(PLACES_FILE)
    assert split(examples) == split(examples)
    assert split(examples)[1] != split(examples, seed=1)[1]


def test_the_examples_in_the_repository_have_no_problems() -> None:
    assert label_problems(load_examples(PLACES_FILE)) == []


def test_every_kept_draft_is_an_example_and_no_other_draft_is() -> None:
    examples = {
        (item.question, item.place) for item in load_examples(PLACES_FILE)
    }
    for draft in json.loads(DRAFTS_FILE.read_text(encoding="utf-8")):
        kept = (draft["question"], draft["place"]) in examples
        assert kept == (draft["decision"] == "kept"), draft
        if draft["decision"] == "moved to tables":
            assert (draft["question"], TABLES) in examples
