from pathlib import Path
from tempfile import TemporaryDirectory

from docqa.ingest import Passage
from docqa.search import words
from docqa.store import refresh, stored_passages


def read_all(folder: Path) -> list[Passage]:
    """Every passage ingest makes of folder, with a store of its own."""
    with TemporaryDirectory() as scratch:
        entries, _, _ = refresh(folder, Path(scratch) / "store.json")
    return stored_passages(entries)


class FakeReranker:
    """Stands in for the reranker, so no test downloads it: a pair scores
    the share of the question's words that the passage holds, from 0 to
    1, and every pair it read is kept."""

    def __init__(self) -> None:
        self.read: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.read.extend(pairs)
        scores = []
        for question, text in pairs:
            asked = words(question)
            scores.append(len(asked & words(text)) / (len(asked) or 1))
        return scores
