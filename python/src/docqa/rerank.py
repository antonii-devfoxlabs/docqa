"""Sort the passages a search found again, with a reranker: a model that
reads the question and one passage together and scores how well the
passage answers it."""

from typing import TYPE_CHECKING

from docqa.ingest import Passage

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
RERANK_DEPTH = 10


def load_reranker(name: str = RERANKER) -> CrossEncoder:
    """The reranker called name, from the download cache after the first
    time."""
    # Imported here, so a search by words never waits for PyTorch.
    from sentence_transformers import CrossEncoder

    # In ordinary 32-bit numbers, as the embedding models run, so the
    # scores do not change in their last digits from one computer to
    # the next.
    model: CrossEncoder = CrossEncoder(
        name, model_kwargs={"dtype": "float32"}
    )
    return model


def rerank(
    model: CrossEncoder,
    question: str,
    found: list[tuple[int, Passage]],
) -> list[tuple[int, float]]:
    """The found passages sorted again by the reranker, best first.

    found holds (passage number, passage) pairs, in the search's order.
    The model reads the question and each passage, heading and text,
    together, as one pair, and gives the pair a score from 0 to 1: the
    higher, the better the passage answers the question. Each result is
    (passage number, score). On a tie, the search's order stays.
    """
    # Imported here: embed loads PyTorch, which a search by words does not
    # need.
    from docqa.embed import passage_text

    if not found:
        return []
    pairs = [(question, passage_text(passage)) for _, passage in found]
    scores = [float(score) for score in model.predict(pairs)]
    scored = [
        (number, score)
        for (number, _), score in zip(found, scores, strict=True)
    ]
    # sorted keeps the order of equal scores: the search's order.
    return sorted(scored, key=lambda pair: -pair[1])
