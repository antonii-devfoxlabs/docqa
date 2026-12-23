"""Passages that disagree, and which one DocQA trusts.

A help centre keeps its old pages. A page written in 2025 can say 30
days where this year's page says 60, and both reach the search. The
old one can even rank first. Every passage carries its document's date,
so when two passages contradict each other and both have a date, the
older one is the one to drop.

To find the passages that contradict each other, an NLI model (natural
language inference) reads two sentences and gives three probabilities
that add up to 1: the second follows from the first, contradicts it, or
is neither.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

from docqa.arrange import Scorer
from docqa.citations import sentences
from docqa.declines import LIKELY
from docqa.generate import DATES, INSTRUCTION, numbered_passages
from docqa.ingest import Passage

# Only for the type checker: importing sentence_transformers loads
# PyTorch, which ingest and keyword search do not need.
if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

# An open-weight NLI cross-encoder (Apache 2.0), trained on two sets of
# sentence pairs labelled by people, SNLI and MultiNLI. Downloaded from
# Hugging Face the first time, about 550 MB, then run on this computer:
# no key, no cost per call.
NLI = "cross-encoder/nli-deberta-v3-small"

# Two sentences clash when the NLI model gives them at least this
# probability of contradicting each other, read both ways. On the
# passages of conflicts.json and questions.json (23 December 2026),
# every real clash scored 0.97 or more. Between 0.5 and 0.9 sat pairs
# that do not disagree, such as "Kilnworth does not make the Harbour
# range" against the Harbour page.
CLASH = 0.9

# The model's three labels, in the order of its scores (its config.json):
# contradiction, entailment, neutral.
CONTRADICTION = 0

# How many of the reranker's first passages are checked for clashes. A
# newer passage that ranks fourth still counts: dropping the old one
# lets it into the first three.
DEPTH = 10

# DocQA's instruction without its rule on dates: what a model does when
# nobody tells it which of two passages to follow.
UNDATED = INSTRUCTION.replace(DATES, "")

# The NLI model's probability of "contradiction" for (first, second)
# sentence pairs, one number a pair.
Contradicts = Callable[[list[tuple[str, str]]], Sequence[float]]


@dataclass(frozen=True)
class Clash:
    """Two sentences, from passages of two different files, that
    contradict each other. older and newer are the places of their
    passages in the list checked. dated is False when DocQA cannot tell
    which is newer: a passage has no date, or both have the same one."""

    older: int
    newer: int
    old_words: str
    new_words: str
    score: float
    dated: bool


def load_nli(name: str = NLI) -> CrossEncoder:
    """The NLI model called name, from the download cache after the first
    time."""
    # Imported here, so a search by words never waits for PyTorch.
    from sentence_transformers import CrossEncoder

    model: CrossEncoder = CrossEncoder(
        name, model_kwargs={"dtype": "float32"}
    )
    return model


def contradictions_of(model: CrossEncoder) -> Contradicts:
    """The NLI model's probability of contradiction for each pair."""

    def contradicts(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        rows = model.predict(pairs, apply_softmax=True)
        return [float(row[CONTRADICTION]) for row in rows]

    return contradicts


def clashes(
    question: str,
    passages: list[Passage],
    score: Scorer,
    contradicts: Contradicts,
    clash: float = CLASH,
) -> list[Clash]:
    """Every pair of sentences, from passages of two different files,
    that the NLI model reads as contradicting each other.

    Only the sentences that answer the question are compared: those the
    reranker scores at LIKELY or more, and the sentence after each. The
    NLI model reads any two sentences with different numbers as a
    contradiction ("30 days to return" against "a refund within 14
    days"), so two sentences about other things are never compared."""
    found = [
        (place, sentence)
        for place, passage in enumerate(passages)
        for sentence in sentences(passage)
    ]
    if not found:
        return []
    # The heading goes with each sentence, as in compress: "It is 7
    # days." says little without "Pickup points".
    scores = score(
        [
            (question, f"{passages[place].heading}\n{sentence}")
            for place, sentence in found
        ]
    )
    # A sentence that answers brings the next one of its passage: "So we
    # stopped" carries the answer after "We tried names in 2025".
    chosen = {
        index + step
        for index, value in enumerate(scores)
        if value >= LIKELY
        for step in (0, 1)
        if index + step < len(found)
        and found[index + step][0] == found[index][0]
    }
    found = [item for index, item in enumerate(found) if index in chosen]
    pairs = [
        (first, second)
        for first, second in combinations(found, 2)
        if passages[first[0]].source != passages[second[0]].source
    ]
    # The model reads a pair in one direction. "60 days" against "30
    # days" contradicts both ways, so it reads both and takes the mean.
    forward = contradicts([(one, two) for (_, one), (_, two) in pairs])
    backward = contradicts([(two, one) for (_, one), (_, two) in pairs])
    found_clashes = []
    for (first, second), there, back in zip(
        pairs, forward, backward, strict=True
    ):
        value = (there + back) / 2
        if value < clash:
            continue
        first_date = passages[first[0]].meta.date
        second_date = passages[second[0]].meta.date
        dated = bool(first_date and second_date) and first_date != second_date
        # Dates are written year first, as 2026-12-01, so the later date
        # is the larger string.
        old, new = (
            (second, first) if second_date < first_date else (first, second)
        )
        found_clashes.append(
            Clash(old[0], new[0], old[1], new[1], round(value, 4), dated)
        )
    return found_clashes


def newest[Item](items: list[Item], found: list[Clash]) -> list[Item]:
    """The passages checked, or anything in their places, without the
    older side of every dated clash. A clash DocQA cannot date drops
    nothing: both passages stay, and the model reads both."""
    older = {clash.older for clash in found if clash.dated}
    return [item for place, item in enumerate(items) if place not in older]


def undated_message(question: str, passages: list[Passage]) -> str:
    """The message of DocQA's prompt with no dates in it: UNDATED, the
    passages without their dates, then the question."""
    found = numbered_passages(passages, dated=False)
    return f"{UNDATED}\n\n{found}\n\nQuestion: {question}"
