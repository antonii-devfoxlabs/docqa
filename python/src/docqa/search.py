import math
import re
from dataclasses import dataclass

from docqa.ingest import Passage

# Common words that turn up on every topic and say nothing about one.
STOP_WORDS = set(
    "a an and are be can do does for have how i if in is it my of on or"
    " the to what when who with you your".split()
)


# BM25's two settings, at the values search engines start from. K1: how
# soon a word said again stops adding to the score. B: how much a long
# passage is marked down, from 0 (not at all) to 1 (fully).
K1 = 1.2
B = 0.75


def terms(text: str) -> list[str]:
    """Every word of a text, in lower case, without stop words, in order.
    A word said twice is in the list twice."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in found if word not in STOP_WORDS]


def words(text: str) -> set[str]:
    """The distinct words of a text, in lower case, without stop words."""
    return set(terms(text))


def build_index(passages: list[Passage]) -> dict[str, set[int]]:
    """Map each word to the numbers of the passages that hold it."""
    index: dict[str, set[int]] = {}
    for number, passage in enumerate(passages, start=1):
        for word in words(passage.heading + " " + passage.text):
            index.setdefault(word, set()).add(number)
    return index


def search(
    index: dict[str, set[int]],
    question: str,
    k: int = 3,
    allowed: set[int] | None = None,
) -> list[tuple[int, int]]:
    """The k passages sharing the most words with the question, best first.

    Each result is (passage number, words shared). On a tie, the passage
    that comes first in the documents wins. With allowed, only those
    passage numbers are counted, before the k best are kept.
    """
    counts: dict[int, int] = {}
    for word in words(question):
        for number in index.get(word, set()):
            if allowed is not None and number not in allowed:
                continue
            counts[number] = counts.get(number, 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]


@dataclass
class Bm25Index:
    """What BM25 needs to score a passage: for each word, the passages
    that hold it and how many times each one does; each passage's length
    in words; and the average length."""

    postings: dict[str, dict[int, int]]
    lengths: list[int]
    average: float

    def idf(self, word: str) -> float:
        """How much a word tells apart: high for a word few passages hold,
        near 0 for one that nearly all hold, never below 0."""
        total = len(self.lengths)
        holding = len(self.postings.get(word, {}))
        return math.log(1 + (total - holding + 0.5) / (holding + 0.5))


def build_bm25(passages: list[Passage]) -> Bm25Index:
    """Count every word of every passage, its heading included."""
    postings: dict[str, dict[int, int]] = {}
    lengths: list[int] = []
    for number, passage in enumerate(passages, start=1):
        found = terms(passage.heading + " " + passage.text)
        lengths.append(len(found))
        for word in found:
            counts = postings.setdefault(word, {})
            counts[number] = counts.get(number, 0) + 1
    average = sum(lengths) / len(lengths) if lengths else 0.0
    return Bm25Index(postings, lengths, average)


def word_score(count: int, length: int, average: float, idf: float) -> float:
    """What one word adds to a passage's score: its idf, times how often
    the passage says it, where each repeat adds less than the one before
    and a passage longer than average needs more repeats to score the
    same."""
    longer = 1 - B + B * length / average
    return idf * count * (K1 + 1) / (count + K1 * longer)


def bm25_search(
    index: Bm25Index,
    question: str,
    k: int = 3,
    allowed: set[int] | None = None,
) -> list[tuple[int, float]]:
    """The k passages with the highest BM25 score, best first.

    Each result is (passage number, score). A passage that shares no word
    with the question is not in the list. On a tie, the passage that comes
    first in the documents wins. With allowed, only those passage numbers
    are scored, before the k best are kept.
    """
    scores: dict[int, float] = {}
    # A word asked twice counts once, as in search.
    for word in dict.fromkeys(terms(question)):
        idf = index.idf(word)
        for number, count in index.postings.get(word, {}).items():
            if allowed is not None and number not in allowed:
                continue
            length = index.lengths[number - 1]
            scores[number] = scores.get(number, 0.0) + word_score(
                count, length, index.average, idf
            )
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]


# Reciprocal rank fusion: each list gives a passage 1 / (RRF_K + place).
# 60 is the value the method's authors found to work across their test
# collections; a larger value makes the first places count less against
# the ones below them.
RRF_K = 60

# How many passages each search hands to the fusion. A passage below this
# place would add less than 1 / (RRF_K + FUSE_DEPTH) and could not move
# far.
FUSE_DEPTH = 50


def fuse(
    rankings: list[list[int]], k: int = RRF_K
) -> list[tuple[int, float]]:
    """Merge ranked lists of passage numbers into one, best first.

    Merge by place, never by score. Each list gives a passage
    1 / (k + place), with places counted from 1. The sums decide.

    Each result is (passage number, fused score). On a tie, the passage
    met first wins: the first list's order comes first.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for place, number in enumerate(ranking, start=1):
            fused[number] = fused.get(number, 0.0) + 1 / (k + place)
    # sorted keeps the order of equal scores: the order they were met in.
    return sorted(fused.items(), key=lambda pair: -pair[1])
