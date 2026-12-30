"""Sort the passages a search found again, with a reranker: a model that
reads the question and one passage together and scores how well the
passage answers it."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from docqa.ingest import Passage
from docqa.vectors import text_key

# Only for the type checker: importing sentence_transformers loads
# PyTorch, which a search by words does not need.
if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

# The reranker, an open-weight cross-encoder (Apache 2.0) that reads about
# a hundred languages, like E5. Downloaded from Hugging Face the first
# time, about 2.3 GB, then run on this computer: no key, no cost per call.
# On the 225 tuning cases it beat Qwen3-Reranker-0.6B, an LLM-based
# reranker, on recall@3 and took half the time.
RERANKER = "BAAI/bge-reranker-v2-m3"

# How many of E5's passages the reranker reads for each question. On the
# tuning cases, E5's first 30 hold every labelled passage; each passage
# more costs one more pass of the model.
RERANK_DEPTH = 30

# Saved with the scores. Raise it when DocQA changes what the reranker
# reads of a pair or how it scores one: scores saved by older code are
# then made again, as embed's VERSION does for vectors.
SCORES_VERSION = 1


def load_reranker(
    name: str = RERANKER, device: str | None = None
) -> CrossEncoder:
    """The reranker called name, from the download cache after the first
    time. It runs on the fastest part of the computer, or on device."""
    # Imported here, so a search by words never waits for PyTorch.
    from sentence_transformers import CrossEncoder

    # In ordinary 32-bit numbers, as the embedding models run, so the
    # scores do not change in their last digits from one computer to
    # the next.
    model: CrossEncoder = CrossEncoder(
        name, model_kwargs={"dtype": "float32"}, device=device
    )
    return model


class LazyReranker:
    """The reranker, loaded on its first predict. A run that finds every
    pair's score saved never loads it, and leaves its memory, about 2 GB,
    to the model that answers."""

    def __init__(self, load: Callable[[], CrossEncoder]) -> None:
        self.load = load
        self.model: CrossEncoder | None = None

    def predict(self, pairs: list[tuple[str, str]]) -> Any:
        if self.model is None:
            self.model = self.load()
        return self.model.predict(pairs)


def scores_path(folder: Path, model_name: str) -> Path:
    """One file of saved scores per reranker, beside the store's vectors.
    A slash cannot be in a file name, so BAAI/bge-… becomes BAAI--…."""
    name = model_name.replace("/", "--")
    return folder / ".docqa" / "rerank" / f"{name}.json"


def scores_made_by(name: str = RERANKER) -> dict[str, str | int | None]:
    """What a file of saved scores was made with: DocQA's SCORES_VERSION,
    the reranker and its revision. Saved scores made with anything else
    are not used."""
    # Imported here: versions reads the download cache, which a test of
    # the scores alone does not need.
    from docqa.versions import model_revision

    return {
        "version": SCORES_VERSION,
        "model": name,
        "revision": model_revision(name),
    }


def pair_key(question: str, text: str) -> str:
    """The SHA-256 of a question and a passage's text together: the same
    pair always gets the same key, whatever the passage's number or its
    place in the search's list."""
    # A character no question or passage holds keeps "ab" + "c" apart from
    # "a" + "bc".
    return text_key(f"{question}\0{text}")


def load_pair_scores(
    path: Path, made_by: dict[str, str | int | None]
) -> dict[str, float]:
    """The saved scores by pair key; none if the file is missing or was
    made by another version of DocQA or another reranker or revision."""
    if not path.is_file():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["made_by"] != made_by:
        return {}
    scores: dict[str, float] = saved["scores"]
    return scores


def save_pair_scores(
    path: Path,
    made_by: dict[str, str | int | None],
    scores: dict[str, float],
) -> None:
    """Write the scores and what made them; a run stopped halfway leaves
    the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"made_by": made_by, "scores": scores})
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def rerank(
    model: CrossEncoder,
    question: str,
    found: list[tuple[int, Passage]],
    saved: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """The found passages sorted again by the reranker, best first.

    found holds (passage number, passage) pairs, in the search's order.
    The model reads the question and each passage, heading and text,
    together, as one pair, and gives the pair a score from 0 to 1: the
    higher, the better the passage answers the question. Each result is
    (passage number, score). On a tie, the search's order stays.

    Given saved, a pair whose key is in it takes the saved score, the
    model reads only the other pairs, and their scores are added to it.
    """
    # Imported here: embed loads PyTorch, which a search by words does not
    # need.
    from docqa.embed import passage_text

    if not found:
        return []
    pairs = [(question, passage_text(passage)) for _, passage in found]
    if saved is None:
        scores = [float(score) for score in model.predict(pairs)]
    else:
        keys = [pair_key(question, text) for _, text in pairs]
        new = [
            (key, pair)
            for key, pair in zip(keys, pairs, strict=True)
            if key not in saved
        ]
        if new:
            predicted = model.predict([pair for _, pair in new])
            for (key, _), score in zip(new, predicted, strict=True):
                saved[key] = float(score)
        scores = [saved[key] for key in keys]
    scored = [
        (number, score)
        for (number, _), score in zip(found, scores, strict=True)
    ]
    # sorted keeps the order of equal scores: the search's order.
    return sorted(scored, key=lambda pair: -pair[1])
