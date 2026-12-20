"""Turn text into vectors with an open-weight embedding model."""

from sentence_transformers import SentenceTransformer

from docqa.ingest import Passage

# About 90 MB, downloaded from Hugging Face the first time it is loaded,
# then kept on this computer and run here: no key, no cost per call.
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_model() -> SentenceTransformer:
    """The embedding model, from the download cache after the first time."""
    return SentenceTransformer(MODEL)


def embed(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """One vector for each text: a list of numbers, the same length for
    every text, however long or short the text is."""
    return [[float(number) for number in row] for row in model.encode(texts)]


def passage_text(passage: Passage) -> str:
    """What DocQA embeds of a passage: its heading, then its text."""
    return f"{passage.heading}\n{passage.text}"
