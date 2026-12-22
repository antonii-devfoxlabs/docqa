"""How many of the reranked passages ask reads, and when it reads none.

The reranker gives every passage a score from 0 to 1. Two cut-offs use
it. The share keeps a passage only when it scores at least that share of
the best passage's score: it decides how many. The floor keeps a passage
only when it scores at least that much: when even the best passage is
below it, nothing is kept. MOST caps the count whatever the scores say.
"""

from dataclasses import dataclass

from docqa.evaluate import Case, search_found
from docqa.ingest import Passage

# Set on the 225 tuning cases: every labelled passage sits in the
# reranker's first five, and the share keeps a labelled passage for every
# case while ask reads 2.6 passages a question instead of three. The floor
# leaves 10 of the 20 questions with no answer with nothing, and one
# answered case: a question in Portuguese whose best passage scores
# 0.0002.
MOST = 5
SHARE = 0.05
FLOOR = 0.001

# The floors docqa cutoffs measures, from none to one that empties many
# answered cases.
FLOORS = (0.0, 0.0001, 0.001, 0.01, 0.1)


def cut(
    ranked: list[tuple[int, float]],
    most: int = MOST,
    share: float = SHARE,
    floor: float = FLOOR,
) -> list[tuple[int, float]]:
    """The passages to keep from the reranker's list, best first.

    ranked holds (passage number, score) pairs, best first. A passage is
    kept when it is among the first most, scores at least share of the
    best score, and scores at least floor. When the best score is below
    floor, nothing is kept.
    """
    if not ranked:
        return []
    best = ranked[0][1]
    return [
        (number, score)
        for number, score in ranked[:most]
        if score >= floor and score >= share * best
    ]


@dataclass
class CutScores:
    """What one cut-off does to a set: how many answered cases keep a
    labelled passage, how many passages a question keeps on average, the
    answered cases left with nothing, and how many questions with no
    answer are left with nothing."""

    name: str
    found: int
    passages: float
    answered_none: list[str]
    unanswered_none: int


def cut_scores(
    name: str,
    answered: list[tuple[Case, list[tuple[int, float]]]],
    unanswered: list[list[tuple[int, float]]],
    passages: list[Passage],
) -> CutScores:
    """Score one cut-off. answered pairs each labelled case with the
    passages the cut-off kept for it; unanswered holds what it kept for
    each question with no answer."""
    found = 0
    kept_count = 0
    answered_none = []
    for case, kept in answered:
        results = [passages[number - 1] for number, _ in kept]
        found += search_found(case, results)
        kept_count += len(kept)
        if not kept:
            answered_none.append(case.question)
    return CutScores(
        name=name,
        found=found,
        passages=kept_count / len(answered),
        answered_none=answered_none,
        unanswered_none=sum(not kept for kept in unanswered),
    )
