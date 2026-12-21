"""Turn text into vectors with an open-weight embedding model."""

from sentence_transformers import SentenceTransformer

from docqa.ingest import Passage

# About 220 MB, downloaded from Hugging Face the first time it is loaded,
# then kept on this computer and run here: no key, no cost per call. It
# reads English, Portuguese, Spanish and nine more languages, so a question
# in a customer's own language finds the English passage that answers it.
MODEL = "ibm-granite/granite-embedding-107m-multilingual"

# What a model was trained to see in front of a question ("query") and in
# front of a passage ("document"), copied from its model card, for models
# that do not carry it in their own settings. Granite needs no entry: its
# card uses no prompt. Qwen3-Embedding carries its own.
PROMPTS = {
    "intfloat/multilingual-e5-small": {
        "query": "query: ",
        "document": "passage: ",
    },
}


def load_model(name: str = MODEL) -> SentenceTransformer:
    """The embedding model called name, from the download cache after the
    first time."""
    # Some models, Granite among them, are stored in a 16-bit format and
    # would run in it: their vectors come out of length 0.997 or 0.999,
    # not 1, and the last digits change from one computer to the next.
    # Running in ordinary 32-bit numbers keeps every vector at length 1.
    return SentenceTransformer(
        name, model_kwargs={"dtype": "float32"}, prompts=PROMPTS.get(name)
    )


def embed(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """One vector for each passage: a list of numbers, the same count of
    numbers for every text, however long or short the text is. The model's
    document prompt, if it has one, goes in front of each text."""
    rows = model.encode_document(texts)
    return [[float(number) for number in row] for row in rows]


def embed_question(model: SentenceTransformer, question: str) -> list[float]:
    """The vector of a question, with the model's query prompt, if it has
    one, in front of it."""
    [row] = model.encode_query([question])
    return [float(number) for number in row]


def passage_text(passage: Passage) -> str:
    """What DocQA embeds of a passage: its heading, then its text."""
    return f"{passage.heading}\n{passage.text}"
