"""Turn text into vectors with an open-weight embedding model."""

from pathlib import Path

from sentence_transformers import SentenceTransformer

from docqa.ingest import Passage
from docqa.similarity import normalize
from docqa.vectors import load_vectors, save_vectors, text_key, vectors_path

# The model search uses. Downloaded from Hugging Face the first time it is
# loaded, then kept on this computer and run here: no key, no cost per
# call. It reads about a hundred languages, so a question in a customer's
# own language finds the English passage that answers it. It replaced
# Granite after docqa compare: on the 225 cases DocQA tunes on, it raised
# recall@3 on 17 cases and lowered it on 3.
MODEL = "intfloat/multilingual-e5-small"

# DocQA's first model, about 220 MB, and the one two parts of DocQA were
# set with: ingest cuts a long run of text where Granite's scores fall,
# and the near-copy limits were measured with Granite's vectors. Both keep
# it, so changing search's model changes neither the passages the labels
# name nor which questions count as near-copies.
GRANITE = "ibm-granite/granite-embedding-107m-multilingual"

# Saved with the vectors. Raise it when DocQA changes how it makes a vector
# (the 32-bit numbers, the normalising): vectors saved by older code are
# then made again, as the store's VERSION does for passages.
VERSION = 1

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
    numbers for every text, however long or short the text is, at length 1.
    The model's document prompt, if it has one, goes in front of each
    text."""
    rows = model.encode_document(texts)
    return [normalize([float(number) for number in row]) for row in rows]


def embed_question(model: SentenceTransformer, question: str) -> list[float]:
    """The vector of a question, at length 1, with the model's query
    prompt, if it has one, in front of it."""
    [row] = model.encode_query([question])
    return normalize([float(number) for number in row])


def passage_text(passage: Passage) -> str:
    """What DocQA embeds of a passage: its heading, then its text."""
    return f"{passage.heading}\n{passage.text}"


def token_count(model: SentenceTransformer, text: str) -> int:
    """How many tokens the model reads when text is embedded as a
    passage: its document prompt, the text, and the start and end marks
    the model adds. Past model.max_seq_length, it reads only the first
    ones and drops the rest."""
    # verbose=False: counting a long text is fine, so the tokenizer need
    # not warn that the model would cut it.
    tokens = model.tokenizer(document_prompt(model) + text, verbose=False)
    return len(tokens["input_ids"])


def document_prompt(model: SentenceTransformer) -> str:
    """The text encode_document puts in front of every passage: the
    first of the model's prompts named document, passage or corpus."""
    for name in ["document", "passage", "corpus"]:
        if name in model.prompts:
            return model.prompts[name] or ""
    return ""


def passage_vectors(
    model: SentenceTransformer,
    model_name: str,
    folder: Path,
    passages: list[Passage],
    kind: str = "",
) -> tuple[list[list[float]], int]:
    """Every passage's vector, in passage order, and how many had to be
    embedded. Vectors saved by an earlier search are used again; only
    passages with new text are embedded. kind names the file they are
    saved in, such as "children"."""
    path = vectors_path(folder, model_name, kind)
    made_by: dict[str, str | int] = {
        "version": VERSION,
        "model": model_name,
        "document_prompt": document_prompt(model),
    }
    saved = load_vectors(path, made_by)
    texts = [passage_text(passage) for passage in passages]
    keys = [text_key(text) for text in texts]
    missing = {}
    for key, text in zip(keys, texts, strict=True):
        if key not in saved:
            missing[key] = text
    if missing:
        new = embed(model, list(missing.values()))
        saved.update(zip(missing, new, strict=True))
    # Keep only the passages there are now: the vectors of removed or
    # changed passages go.
    kept = {key: saved[key] for key in keys}
    if missing or len(kept) != len(saved):
        save_vectors(path, made_by, kept)
    return [kept[key] for key in keys], len(missing)
