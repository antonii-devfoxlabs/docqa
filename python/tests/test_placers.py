"""The ways to decide a question's place: what their choices cost, which
examples a prompt gets, and what two ways say together."""

import json
from pathlib import Path
from typing import Any

import pytest

from docqa.evaluate import word_overlap
from docqa.examples import Example, load_examples
from docqa.placers import (
    EXAMPLES,
    PROMPT,
    TUNED,
    WORDS,
    Outcome,
    agreed,
    likeliest,
    most_alike,
    outcome,
    question_vectors,
    scores_by,
    words_scores,
)
from docqa.where import BOTH, ORDER, TABLES, TEXT, build_prompt

FOLDER = Path(__file__).parents[2]


def test_both_instead_is_not_a_wrong_place() -> None:
    asked = [(TEXT, "a"), (TABLES, "b"), (TABLES, "c"), (BOTH, "d")]
    assert outcome(asked, [TEXT, BOTH, TEXT, TABLES]) == Outcome(1, 1, 2)
    # Both where both is right is simply right.
    assert outcome([(BOTH, "d")], [BOTH]) == Outcome(1, 0, 0)


def test_two_ways_that_differ_send_a_question_to_both_places() -> None:
    assert agreed(TEXT, TEXT) == TEXT
    assert agreed(TEXT, TABLES) == BOTH
    assert agreed(BOTH, TABLES) == BOTH


def test_the_most_alike_examples_come_nearest_last() -> None:
    examples = [
        Example("far", TEXT, "", ""),
        Example("near", TABLES, "", ""),
        Example("nearer", BOTH, "", ""),
    ]
    vectors = {
        "asked": [1.0, 0.0],
        "far": [0.0, 1.0],
        "near": [0.8, 0.6],
        "nearer": [1.0, 0.0],
    }
    assert most_alike("asked", examples, vectors, 2) == [
        (TABLES, "near"),
        (BOTH, "nearer"),
    ]


def test_examples_stand_between_the_places_and_the_question() -> None:
    plain = build_prompt("How many mugs?", ORDER)
    shown = build_prompt("How many mugs?", ORDER, [(TEXT, "Is it safe?")])
    head, _, question = plain.rpartition("\n\n")
    assert shown == (
        f"{head}\n\nQuestions sorted before:\n\n"
        f"Question: Is it safe?\nAnswer: {TEXT}\n\n{question}"
    )
    # No examples, the same prompt as before: its saved scores stay good.
    assert build_prompt("How many mugs?", ORDER, []) == plain


def test_the_words_give_every_place_a_probability() -> None:
    examples = [
        Example("How many mugs?", TABLES, "", ""),
        Example("How many cups?", TABLES, "", ""),
        Example("Can I wash a mug?", TEXT, "", ""),
        Example("Can I wash a cup?", TEXT, "", ""),
    ]
    [scores] = words_scores(examples, ["How many teapots?"])
    assert scores.keys() == {TABLES, TEXT}
    assert sum(scores.values()) == pytest.approx(1)
    assert scores[TABLES] > scores[TEXT]


def test_only_the_prompt_is_held_to_being_sure() -> None:
    unsure = {TEXT: 0.4, TABLES: 0.3, BOTH: 0.3}
    for way in (PROMPT, EXAMPLES):
        assert likeliest(way, unsure).place == BOTH
    for way in (WORDS, TUNED):
        assert likeliest(way, unsure).place == TEXT


def test_each_way_gets_only_what_it_needs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    examples = [
        Example("How many mugs?", TABLES, "", ""),
        Example("Can I wash a mug?", TEXT, "", ""),
    ]
    prompts: list[Any] = []

    def place_scores(
        _: Path, asked: list[str], places: list[str], model: str, shown: Any
    ) -> tuple[list[dict[str, float]], int]:
        prompts.append((model, shown))
        return [{TEXT: 1.0} for _ in asked], 0

    monkeypatch.setattr("docqa.placers.place_scores", place_scores)
    monkeypatch.setattr(
        "docqa.placers.question_vectors",
        lambda _, asked: {one: [float(len(one))] for one in asked},
    )

    def scores(way: str) -> list[dict[str, float]]:
        return scores_by(
            way, tmp_path, ["How many cups?"], examples, "big", tmp_path, 1
        )

    assert scores(PROMPT) == [{TEXT: 1.0}]
    scores(EXAMPLES)
    shown = {"How many cups?": [(TEXT, "Can I wash a mug?")]}
    assert prompts == [("big", None), ("big", shown)]
    [words] = scores(WORDS)
    assert words[TABLES] > words[TEXT]
    assert len(prompts) == 2


def test_a_questions_vector_is_worked_out_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    embedded: list[str] = []

    def embed_question(_: object, question: str) -> list[float]:
        embedded.append(question)
        return [1.0, 0.0]

    monkeypatch.setattr("docqa.embed.load_model", lambda name: name)
    monkeypatch.setattr("docqa.embed.embed_question", embed_question)
    question_vectors(tmp_path, ["a", "b", "a"])
    assert question_vectors(tmp_path, ["b", "c"]).keys() == {"b", "c"}
    assert embedded == ["a", "b", "c"]
    # Another model's vectors cannot be compared with these.
    monkeypatch.setattr("docqa.embed.MODEL", "another")
    question_vectors(tmp_path, ["a"])
    assert embedded == ["a", "b", "c", "a"]


def test_the_unseen_questions_copy_no_example() -> None:
    unseen = json.loads((FOLDER / "evals" / "unseen.json").read_text())
    assert {case["place"] for case in unseen} == set(ORDER)
    learned = [
        example.question
        for name in ("places.json", "places_teacher.json")
        for example in load_examples(FOLDER / "training" / name)
    ]
    # By words only: the check by meaning needs a model, and docqa
    # examples makes it.
    for case in unseen:
        for question in learned:
            assert word_overlap(case["question"], question) < 0.6, case
