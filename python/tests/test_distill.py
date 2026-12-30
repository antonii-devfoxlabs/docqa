import json
from collections import Counter
from pathlib import Path

import pytest

from docqa.distill import (
    COPY,
    DISAGREE,
    KEPT,
    REPEAT,
    Draft,
    decide,
    learned,
    load_drafts,
    mark,
    marked_rows,
    pairs_to_join,
    read_place,
    save_lines,
    shared_subjects,
    write_drafts,
)
from docqa.examples import Example, label_problems, load_examples, split
from docqa.ingest import Metadata, Passage
from docqa.where import BOTH, TABLES, TEXT

TRAINING = Path(__file__).parents[2] / "training"


def a_passage(heading: str) -> Passage:
    meta = Metadata(title="Care", date="", author="", access="everyone")
    return Passage("care.md", heading, f"About {heading}.", meta)


def a_draft(question: str, wanted: str = TEXT, group: str = "a") -> Draft:
    return Draft(question, wanted, group, "big")


@pytest.mark.parametrize(
    ("reply", "place"),
    [
        ("Records: nothing\nDocuments: the rule\nPlace: text", TEXT),
        ("**Place:** Tables", TABLES),
        ("Place: **both**", BOTH),
        ("Place: tables (only the records)", TABLES),
        ("Place: nowhere", ""),
        ("I would look in the text.", ""),
    ],
)
def test_the_place_is_read_as_different_models_write_it(
    reply: str, place: str
) -> None:
    assert read_place(reply) == place


def test_the_second_look_is_not_told_what_was_asked_for() -> None:
    prompts = []

    def ask(prompt: str, tokens: int) -> str:
        prompts.append(prompt)
        return "Place: text" if "mug" in prompt[-20:] else "Place: tables"

    assert mark(ask, ["a mug?", "a lamp?"]) == [TEXT, TABLES]
    assert {prompt.rsplit("\n\n", 1)[1] for prompt in prompts} == {
        "Question: a mug?",
        "Question: a lamp?",
    }


def test_the_teacher_writes_about_no_subject_kept_back() -> None:
    asked = []

    def ask(prompt: str, tokens: int) -> str:
        asked.append(prompt)
        return f"What about number {len(asked)}?"

    held = {"care.md: Stains", "refunds"}
    passages = [a_passage("Stains"), a_passage("Chips")]
    drafts = write_drafts(ask, "big", passages, held)
    assert not any("About Stains." in prompt for prompt in asked)
    assert any("About Chips." in prompt for prompt in asked)
    groups = {part for one in drafts for part in one.group.split(" + ")}
    assert not groups & held
    assert {draft.wanted for draft in drafts} == {TEXT, TABLES, BOTH}


def test_only_full_questions_are_joined_one_of_each_kind() -> None:
    drafts = [
        a_draft("How many mugs?", TABLES),
        a_draft("mugs sold", TABLES),
        a_draft("How many shades?", TABLES),
        a_draft("Can I return it?"),
        a_draft("return a mug"),
        a_draft("Is it safe?"),
    ]
    joined = [
        (one.question, two.question) for one, two in pairs_to_join(drafts)
    ]
    assert joined == [
        ("How many mugs?", "Can I return it?"),
        ("How many shades?", "Is it safe?"),
    ]
    assert pairs_to_join(drafts[:3]) == []


def test_a_draft_is_kept_only_when_nothing_speaks_against_it() -> None:
    drafts = [
        a_draft("Known?"),
        a_draft("New?"),
        a_draft("new?"),
        a_draft("Elsewhere?"),
        a_draft("Tested?"),
    ]
    places = [TEXT, TEXT, TEXT, BOTH, TEXT]
    assert decide(drafts, places, {"known?"}, {"Tested?"}) == [
        REPEAT,
        KEPT,
        REPEAT,
        DISAGREE,
        COPY,
    ]


def test_a_joined_question_shares_the_subject_of_either_half() -> None:
    held = [Example("Two?", TEXT, "b", "hand")]
    more = [
        Example("Three?", TEXT, "c", "big"),
        Example("How many, and why?", BOTH, "refunds + b", "big"),
    ]
    assert shared_subjects(more, held) == ["How many, and why?"]


def test_drafts_are_read_back_without_their_marks(tmp_path: Path) -> None:
    drafts = [a_draft("Größe?"), a_draft("Two?", TABLES)]
    rows = marked_rows(drafts, [TEXT, TEXT], [KEPT, DISAGREE])
    save_lines(tmp_path / "drafts.json", rows)
    assert load_drafts(tmp_path / "drafts.json") == drafts
    assert learned(rows) == [
        {"question": "Größe?", "place": TEXT, "group": "a", "writer": "big"}
    ]


def test_the_teachers_examples_in_the_repository_fit_the_others() -> None:
    training, held = split(load_examples(TRAINING / "places.json"))
    more = load_examples(TRAINING / "places_teacher.json")
    assert shared_subjects(more, held) == []
    assert label_problems(training + more) == []
    rows = json.loads((TRAINING / "teacher_drafts.json").read_text())
    kept = [row["question"] for row in rows if row["decision"] == KEPT]
    assert Counter(kept) == Counter(example.question for example in more)
