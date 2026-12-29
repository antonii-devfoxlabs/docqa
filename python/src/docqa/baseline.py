"""Simple ways to decide a question's place, to beat before any model is
fine-tuned: one answer for everything, one rule, and two small classifiers
that learn from the same examples in a second. A fine-tuned model that does
not do better than these is not worth its training."""

import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from docqa.examples import Example
from docqa.where import TABLES, TEXT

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


def top_words(model: Any, count: int) -> dict[str, list[str]]:
    """The words that pull hardest towards each place."""
    names = model[0].get_feature_names_out()
    found = {}
    for place, weights in zip(model[1].classes_, model[1].coef_, strict=True):
        order = weights.argsort()[::-1][:count]
        found[str(place)] = [str(names[position]) for position in order]
    return found
