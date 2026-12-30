"""Simple ways to decide a question's place, to beat before any model is
fine-tuned: one answer for everything, one rule, and two small classifiers
that learn from the same examples in a second. A fine-tuned model that does
not do better than these is not worth its training."""

import random
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from docqa.examples import Example
from docqa.where import PLACES, TABLES, TEXT

# How hard the classifier's weights are held near zero: a higher number
# holds them harder, a lower one lets every example pull further. Chosen on
# the examples, never on the test: with the training part cut into five by
# group, the classifier of words gained nothing below this.
HOLD = 0.1
# Enough steps for the weights to settle on a few hundred examples.
STEPS = 3000

COUNTED = re.compile(r"\bhow (?:many|much)\b", re.IGNORECASE)


def by_rule(question: str) -> str:
    """The tables for "how many" and "how much", the text for the rest."""
    return TABLES if COUNTED.search(question) else TEXT


def classifier(balanced: bool) -> LogisticRegression:
    """A weight for every number it reads and every place. Balanced, a
    mistake on a place with few examples counts for more, so each place
    pulls as hard as the others."""
    return LogisticRegression(
        alpha=HOLD,
        class_weight="balanced" if balanced else None,
        max_iter=STEPS,
    )


def learn_words(examples: list[Example], balanced: bool = True) -> Any:
    """A classifier that reads which words a question uses, whatever their
    order. A word most questions use counts for less than a rare one."""
    model = make_pipeline(
        # Every word, one-letter ones too: "I" says who is asking.
        TfidfVectorizer(token_pattern=r"(?u)\b\w+\b"),
        classifier(balanced),
    )
    model.fit(
        [example.question for example in examples],
        [example.place for example in examples],
    )
    return model


def learn_vectors(
    examples: list[Example],
    vectors: dict[str, list[float]],
    balanced: bool = True,
) -> Any:
    """A classifier that reads each question's vector instead of its
    words."""
    model = classifier(balanced)
    model.fit(
        [vectors[example.question] for example in examples],
        [example.place for example in examples],
    )
    return model


def some(examples: list[Example], count: int, seed: int) -> list[Example]:
    """count of the examples, drawn at random, but at least one of every
    place: a classifier cannot choose a place it has never seen."""
    drawn = random.Random(seed).sample(examples, len(examples))
    first = [
        next(example for example in drawn if example.place == place)
        for place in PLACES
        if any(example.place == place for example in drawn)
    ]
    rest = [example for example in drawn if example not in first]
    return (first + rest)[:count]


def mean_right(
    training: list[Example],
    more: list[Example],
    count: int,
    draws: int,
    asked: list[tuple[str, str]],
) -> float:
    """How many of the asked questions, each after its place, the
    classifier of words gets right when it has only count examples of its
    own and all of more: the mean over several draws, because a few
    examples can be lucky ones."""
    questions = [question for _, question in asked]
    right = 0
    for seed in range(draws):
        model = learn_words(some(training, count, seed) + more)
        right += sum(
            chosen == place
            for (place, _), chosen in zip(
                asked, model.predict(questions), strict=True
            )
        )
    return right / draws
