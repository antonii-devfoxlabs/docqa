"""Check the questions a small model will learn from before it learns:
each with the place its answer is in (where.py), who wrote it and what it
is about. A question asked twice, a question with two places and a near-copy
of a test question are found here, not after a night of training."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from docqa.evaluate import MEANING_LIMIT, WORDS_LIMIT, word_overlap
from docqa.where import PLACES

# How much of the examples is kept back to choose between training runs.
VALIDATION_SHARE = 0.2
SEED = 0


@dataclass(frozen=True)
class Example:
    """One question with the place its answer is in. The group is what the
    question is about, such as one passage: questions of one group are
    siblings. The writer is a model or a hand."""

    question: str
    place: str
    group: str
    writer: str


@dataclass(frozen=True)
class Copy:
    """An example, the test question it nearly copies, and how alike the
    two are by words and by meaning."""

    example: Example
    test: str
    words: float
    meaning: float


def load_examples(path: Path) -> list[Example]:
    """The examples of a JSON file, in the file's order. Any other key an
    example has, such as the decision about a draft, is left out."""
    return [
        Example(
            stored["question"],
            stored["place"],
            stored["group"],
            stored["writer"],
        )
        for stored in json.loads(path.read_text(encoding="utf-8"))
    ]


def label_problems(examples: list[Example]) -> list[str]:
    """What is wrong with the examples on their own: a place DocQA does not
    have, a question that is there twice, and a question with two places.
    Whether a label is right, only a reader can say."""
    found = []
    seen: dict[str, str] = {}
    for example in examples:
        if example.place not in PLACES:
            found.append(
                f"no such place, {example.place}: {example.question}"
            )
        asked = example.question.casefold().strip()
        if asked not in seen:
            seen[asked] = example.place
        elif seen[asked] == example.place:
            found.append(f"there twice: {example.question}")
        else:
            found.append(
                f"{seen[asked]} and also {example.place}: {example.question}"
            )
    return found


def copies_of(
    examples: list[Example],
    test: list[str],
    vectors: dict[str, list[float]],
) -> list[Copy]:
    """The examples that are the same as a test question or nearly so, each
    with the test question closest to it in meaning. vectors holds each
    question's vector at length 1. The limits are those of docqa cases."""
    found = []
    for example in examples:
        pairs = [
            Copy(
                example,
                question,
                word_overlap(example.question, question),
                sum(
                    one * two
                    for one, two in zip(
                        vectors[example.question],
                        vectors[question],
                        strict=True,
                    )
                ),
            )
            for question in test
        ]
        alike = [
            pair
            for pair in pairs
            if pair.words >= WORDS_LIMIT or pair.meaning >= MEANING_LIMIT
        ]
        if alike:
            found.append(max(alike, key=lambda pair: pair.meaning))
    return found


def split(
    examples: list[Example],
    share: float = VALIDATION_SHARE,
    seed: int = SEED,
) -> tuple[list[Example], list[Example]]:
    """The examples to learn from and the examples kept back, called the
    validation part: about share of every place, always whole groups, so no
    kept-back question has a sibling among the others. The same seed gives
    the same two parts."""
    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(example.group, []).append(example)
    wanted = {
        place: share * sum(example.place == place for example in examples)
        for place in PLACES
    }
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    kept_back: set[str] = set()
    for name in names:
        size = {
            place: sum(example.place == place for example in groups[name])
            for place in PLACES
        }
        # Half a question over is as near as half a question under.
        if all(size[place] <= wanted[place] + 0.5 for place in PLACES):
            kept_back.add(name)
            for place in PLACES:
                wanted[place] -= size[place]
    training = [item for item in examples if item.group not in kept_back]
    validation = [item for item in examples if item.group in kept_back]
    return training, validation
