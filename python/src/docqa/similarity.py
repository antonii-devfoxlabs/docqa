"""Measure how close two vectors are."""

import math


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
    question: list[float], vectors: list[list[float]], k: int = 3
) -> list[tuple[int, float]]:
    """The k vectors closest in direction to the question, best first.

    Every vector must have length 1: then the dot product is the cosine,
    without working out two lengths for every passage. Each result is
    (passage number, cosine). On a tie, the passage that comes first in
    the documents wins.
    """
    scores = []
    for number, vector in enumerate(vectors, start=1):
        scores.append((number, dot(question, vector)))
    ranked = sorted(scores, key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]
