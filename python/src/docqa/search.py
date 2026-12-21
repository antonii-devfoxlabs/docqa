import re

from docqa.ingest import Passage

# Common words that turn up on every topic and say nothing about one.
STOP_WORDS = set(
    "a an and are be can do does for have how i if in is it my of on or"
    " the to what when who with you your".split()
)


def words(text: str) -> set[str]:
    """The distinct words of a text, in lower case, without stop words."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP_WORDS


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
