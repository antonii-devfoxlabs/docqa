"""Measure how close two vectors are."""

import math

import numpy
from numpy.typing import ArrayLike


def dot(first: list[float], second: list[float]) -> float:
    """Multiply the two vectors number by number, then add it all up."""
    pairs = zip(first, second, strict=True)
    return sum(one * other for one, other in pairs)


def length(vector: list[float]) -> float:
    """How long the arrow from zero to the point is."""
    return math.sqrt(dot(vector, vector))


def normalize(vector: list[float]) -> list[float]:
    """The same direction at length 1: every number divided by the
    vector's length."""
    vector_length = length(vector)
    return [number / vector_length for number in vector]


def cosine(first: list[float], second: list[float]) -> float:
    """How alike the two directions are, from -1 to 1, whatever the
    lengths: 1 is the same direction, 0 a right angle."""
    return dot(first, second) / (length(first) * length(second))


def distance(first: list[float], second: list[float]) -> float:
    """The straight line from one point to the other: 0 is the same
    point, and a smaller number is closer."""
    pairs = zip(first, second, strict=True)
    return math.sqrt(sum((one - other) ** 2 for one, other in pairs))


def nearest(
    question: ArrayLike, vectors: ArrayLike, k: int = 3
) -> list[tuple[int, float]]:
    """The k vectors closest in direction to the question, best first.

    Exact search: the question is compared with every vector. Every vector
    must have length 1: then the dot product is the cosine, without working
    out two lengths for every passage. Each result is (passage number,
    cosine). On a tie, the passage that comes first in the documents wins.

    vectors is a list of vectors or a NumPy matrix, one row per vector.
    With many vectors, make the matrix once and pass it: turning a long
    list of lists into a matrix takes longer than the search itself.
    """
    matrix = numpy.asarray(vectors, dtype=numpy.float32)
    # One matrix product: the dot product of the question with every row.
    scores = matrix @ numpy.asarray(question, dtype=numpy.float32)
    count = min(k, len(scores))
    if count == 0:
        return []
    # The k-th best score, found without sorting every score: partition
    # only puts the k best first, in no order.
    kth = -numpy.partition(-scores, count - 1)[count - 1]
    # Every vector that scores at least that much, ties included, sorted
    # best first and then by passage number.
    candidates = numpy.flatnonzero(scores >= kth)
    ranked = sorted(candidates, key=lambda row: (-scores[row], row))
    return [(int(row) + 1, float(scores[row])) for row in ranked[:count]]
