"""The ways DocQA can decide a question's place, compared on one set of
questions: a small model as it is, the prompt, the prompt with labelled
questions a search found, a classifier of words, a tuned model, and any two
that have to agree. docqa placers prints them side by side, and docqa ask
--placer uses one or two of them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from docqa.examples import Example
from docqa.where import BOTH, ORDER, Place, choose, place_scores

# The ways docqa ask can use. The prompt needs no examples. examples is the
# prompt with the labelled questions most like this one, words learns from
# them in a moment, and tuned needs an adapter from docqa tune.
PROMPT = "prompt"
EXAMPLES = "examples"
WORDS = "words"
TUNED = "tuned"
PLACERS = (PROMPT, EXAMPLES, WORDS, TUNED)

# How many labelled questions the prompt gets. On the 73 questions kept
# back, the likeliest place was right 46 times with none, 52 with 4, 53
# with 8 and 40 with 16 for Qwen3 1.7B, and 50, 54, 54 and 51 times for
# Granite 4.2 3B. Fewer are read faster.
SHOWN = 4

# Where docqa ask finds the examples and the adapter.
TRAINING = (
    Path("../training/places.json"),
    Path("../training/places_teacher.json"),
)
ADAPTER = Path(".docqa/placer")


@dataclass(frozen=True)
class Outcome:
    """What a way's choices mean for the answers. In the right place DocQA
    does the work the question needs. In both instead it does more than it
    needs, and the answer is still there. In a wrong place the answer
    cannot be found."""

    right: int
    both: int
    wrong: int


def outcome(asked: list[tuple[str, str]], chosen: list[str]) -> Outcome:
    """Count the three, for questions that each come after their place."""
    right = both = 0
    for (place, _), given in zip(asked, chosen, strict=True):
        if given == place:
            right += 1
        elif given == BOTH:
            both += 1
    return Outcome(right, both, len(asked) - right - both)


def agreed(one: str, two: str) -> str:
    """The place two ways agree on, or both places when they do not: a
    disagreement is the sign that a question is hard."""
    return one if one == two else BOTH


def most_alike(
    question: str,
    examples: list[Example],
    vectors: dict[str, list[float]],
    count: int,
) -> list[tuple[str, str]]:
    """The labelled questions nearest in meaning, each after its place,
    the nearest last: a small model leans on what it read last. vectors
    holds each question's vector at length 1."""
    asked = vectors[question]

    def near(example: Example) -> float:
        return sum(
            one * two
            for one, two in zip(asked, vectors[example.question], strict=True)
        )

    found = sorted(examples, key=near, reverse=True)[:count]
    return [(example.place, example.question) for example in reversed(found)]


def question_vectors(
    folder: Path, questions: list[str]
) -> dict[str, list[float]]:
    """Each question's vector by the embedding model of the search. The
    vectors are saved beside the placers' scores and used again, so a
    question asked later waits for its own vector only."""
    from docqa.embed import MODEL, embed_question, load_model

    path = folder / ".docqa" / "places" / "questions.json"
    saved: dict[str, list[float]] = {}
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["model"] == MODEL:
            saved = stored["vectors"]
    missing = [one for one in dict.fromkeys(questions) if one not in saved]
    if missing:
        model = load_model(MODEL)
        for question in missing:
            saved[question] = embed_question(model, question)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(
            json.dumps({"model": MODEL, "vectors": saved}), encoding="utf-8"
        )
        partial.replace(path)
    return {question: saved[question] for question in questions}


def shown_for(
    folder: Path, questions: list[str], examples: list[Example], count: int
) -> dict[str, list[tuple[str, str]]]:
    """The labelled questions each question brings into the prompt."""
    vectors = question_vectors(
        folder, [example.question for example in examples] + questions
    )
    return {
        question: most_alike(question, examples, vectors, count)
        for question in questions
    }


def words_scores(
    examples: list[Example], questions: list[str]
) -> list[dict[str, float]]:
    """The probability the classifier of words gives every place."""
    from docqa.baseline import learn_words

    model = learn_words(examples)
    places = [str(place) for place in model.classes_]
    return [
        dict(zip(places, map(float, shares), strict=True))
        for shares in model.predict_proba(questions)
    ]


def tuned_scores(
    folder: Path, questions: list[str]
) -> list[dict[str, float]]:
    """The probability a tuned model gives every place."""
    from docqa.tune import check, load_tuned

    # Only the question is read. The place is there because check also
    # works out the loss, which nobody reads here.
    asked = [Example(question, ORDER[0], "", "") for question in questions]
    return check(load_tuned(folder), asked).scores


def base_scores(folder: Path, questions: list[str]) -> list[dict[str, float]]:
    """The same for the model the adapter was trained on, without the
    adapter: what it did before any training."""
    from peft import PeftConfig

    from docqa.context import load_generator
    from docqa.tune import check

    name = PeftConfig.from_pretrained(str(folder)).base_model_name_or_path
    asked = [Example(question, ORDER[0], "", "") for question in questions]
    return check(load_generator(str(name)), asked).scores


def scores_by(
    way: str,
    folder: Path,
    questions: list[str],
    examples: list[Example],
    model: str,
    adapter: Path,
    shown: int = SHOWN,
) -> list[dict[str, float]]:
    """The probability one way gives every place, for each question. Only
    the model of this way is loaded."""
    if way == WORDS:
        return words_scores(examples, questions)
    if way == TUNED:
        return tuned_scores(adapter, questions)
    found = None
    if way == EXAMPLES:
        found = shown_for(folder, questions, examples, shown)
    scores, _ = place_scores(folder, questions, ORDER, model, found)
    return scores


def likeliest(way: str, scores: dict[str, float]) -> Place:
    """The place for one question's scores. The two ways with a prompt
    choose both when they are less sure than where.SURE, as DocQA always
    did; the two that learned the places take the likeliest."""
    return choose(scores) if way in (PROMPT, EXAMPLES) else choose(scores, 0)
