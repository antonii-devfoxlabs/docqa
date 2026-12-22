"""Search small chunks, and hand the model the passage each one comes
from."""

from docqa.ingest import CHILD_WORDS, Passage, child_chunks
from docqa.similarity import nearest


def children(
    passages: list[Passage], size: int = CHILD_WORDS
) -> tuple[list[Passage], list[int]]:
    """Every passage's children of at least size words, each under its
    parent's heading, and for each child the number of its parent,
    counted from 1."""
    found = []
    parents = []
    for number, passage in enumerate(passages, start=1):
        for text in child_chunks(passage.text, size):
            found.append(
                Passage(passage.source, passage.heading, text, passage.meta)
            )
            parents.append(number)
    return found, parents


def nearest_parents(
    question: list[float],
    vectors: list[list[float]],
    parents: list[int],
    k: int = 3,
) -> list[tuple[int, float]]:
    """The k parents whose children are closest to the question, best
    first. vectors holds one vector for each child, parents the number of
    each child's parent. Each result is (parent number, the cosine of its
    closest child): a parent counts once, however many of its children
    are close."""
    found: list[tuple[int, float]] = []
    seen: list[int] = []
    for number, score in nearest(question, vectors, k=len(vectors)):
        parent = parents[number - 1]
        if parent not in seen:
            seen.append(parent)
            found.append((parent, score))
        if len(found) == k:
            break
    return found
