"""Turn text into vectors with an open-weight embedding model."""

from sentence_transformers import SentenceTransformer

from docqa.ingest import Passage

# About 220 MB, downloaded from Hugging Face the first time it is loaded,
# then kept on this computer and run here: no key, no cost per call. It
# reads English, Portuguese, Spanish and nine more languages, so a question
# in a customer's own language finds the English passage that answers it.
MODEL = "ibm-granite/granite-embedding-107m-multilingual"


def load_model(name: str = MODEL) -> SentenceTransformer:
    """The embedding model called name, from the download cache after the
    first time."""
    # Some models, Granite among them, are stored in a 16-bit format and
    # would run in it: their vectors come out of length 0.997 or 0.999,
    # not 1, and the last digits change from one computer to the next.
    # Running in ordinary 32-bit numbers keeps every vector at length 1.
    return SentenceTransformer(name, model_kwargs={"dtype": "float32"})


def embed(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """One vector for each text: a list of numbers, the same length for
    every text, however long or short the text is."""
    return [[float(number) for number in row] for row in model.encode(texts)]


def passage_text(passage: Passage) -> str:
    """What DocQA embeds of a passage: its heading, then its text."""
    return f"{passage.heading}\n{passage.text}"
