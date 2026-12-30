"""docqa pairs: the questions the models of search learn from."""

import json
from pathlib import Path

import pytest

from docqa.distill import Draft
from docqa.evaluate import load_cases
from docqa.ingest import Metadata, Passage
from docqa.pairs import (
    Pair,
    also_right,
    asked_about,
    load_pairs,
    own_names,
    save_pairs,
    second_look,
)

ROOT = Path(__file__).parents[2]
META = Metadata("Shop", "2026-12-01", "", "public")
PAIRS = ROOT / "training" / "search_pairs.json"


def passage(source: str, heading: str) -> Passage:
    return Passage(source=source, heading=heading, text="Text.", meta=META)


def test_a_name_that_two_passages_share_names_neither() -> None:
    passages = [
        passage("a.md", "One"),
        passage("talk.md", "Live"),
        passage("talk.md", "Live"),
        passage("b.md", "One"),
    ]
    assert own_names(passages) == {"a.md: One": 1, "b.md: One": 4}


def test_only_new_questions_about_one_passage_become_pairs() -> None:
    drafts = [
        Draft("How long?", "text", "a.md: One", "teacher"),
        Draft("how long? ", "text", "b.md: One", "teacher"),
        Draft("How many orders?", "tables", "a.md: One", "teacher"),
        Draft("Who said it?", "text", "talk.md: Live", "teacher"),
        Draft("How wide?", "text", "b.md: One", "teacher"),
    ]
    assert asked_about(drafts, ["a.md: One", "b.md: One"]) == [
        ("How long?", "a.md: One"),
        ("How wide?", "b.md: One"),
    ]


def test_the_second_look_drops_what_the_passage_does_not_answer() -> None:
    good = Pair("How long?", "a.md: One", 0.9, {"b.md: One": 0.8})
    wrong = Pair("How wide?", "a.md: One", 0.05, {"b.md: One": 0.2})
    assert second_look([good, wrong]) == [good]
    assert also_right(good) == {"b.md: One"}
    assert also_right(wrong) == set()


def test_pairs_are_saved_one_a_line_and_read_back(tmp_path: Path) -> None:
    pairs = [
        Pair("How long?", "a.md: One", 0.9, {"b.md: One": 0.8}),
        Pair("¿Cuánto?", "b.md: One", 0.5, {}),
    ]
    path = tmp_path / "pairs.json"
    save_pairs(path, pairs)
    assert load_pairs(path) == pairs
    assert len(path.read_text(encoding="utf-8").splitlines()) == 4


def test_no_saved_pair_is_a_test_question() -> None:
    asked = {
        case.question.casefold().strip()
        for name in ("questions", "synthetic", "held_out", "several")
        for case in load_cases(ROOT / "evals" / f"{name}.json")
    }
    pairs = load_pairs(PAIRS)
    questions = [pair.question.casefold().strip() for pair in pairs]
    assert not asked & set(questions)
    assert len(set(questions)) == len(questions)


def test_every_saved_pair_came_from_a_draft_about_its_passage() -> None:
    drafts = json.loads(
        (ROOT / "training" / "teacher_drafts.json").read_text(
            encoding="utf-8"
        )
    )
    written = {(draft["question"], draft["group"]) for draft in drafts}
    for pair in load_pairs(PAIRS):
        assert (pair.question, pair.passage) in written
        assert pair.passage not in pair.others


@pytest.mark.parametrize("text", ["{", '[{"question": "a"}]'])
def test_a_broken_file_is_not_read(tmp_path: Path, text: str) -> None:
    path = tmp_path / "pairs.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_pairs(path)
