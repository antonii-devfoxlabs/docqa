import json
import shutil
from pathlib import Path
from typing import cast

import pytest
from helpers import FakeReranker
from sentence_transformers import CrossEncoder

from docqa import cli, context, ingest, rewrite
from docqa import rerank as rerank_module

REPOSITORY = Path(__file__).parents[2]
# A store left by your own docqa ingest would make every file unchanged.
NO_STORE = shutil.ignore_patterns(".docqa")


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    """A copy of documents/ without its store, so each test starts clean."""
    return shutil.copytree(
        REPOSITORY / "documents", tmp_path / "documents", ignore=NO_STORE
    )


@pytest.fixture
def samples(tmp_path: Path) -> Path:
    """A copy of samples/ without its store, so each test starts clean."""
    return shutil.copytree(
        REPOSITORY / "samples", tmp_path / "samples", ignore=NO_STORE
    )


# The embedding model's gap scores for the workshop talk, recorded once by
# tests/record_scores.py.
TALK_SCORES = json.loads(
    (Path(__file__).parent / "talk_scores.json").read_text(encoding="utf-8")
)


@pytest.fixture(autouse=True)
def recorded_gap_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ingest cuts a long run of text where its topic changes, which needs
    the embedding model. In the tests, the talk gets the scores the model
    gave it, so no test loads PyTorch or downloads the model. Any other
    text gets the same score at every gap: it is cut at the first gap
    allowed."""

    def scores(parts: list[str]) -> list[float]:
        if " ".join(parts) == TALK_SCORES["text"]:
            return list(TALK_SCORES["scores"])
        return [1.0] * (len(parts) - 1)

    monkeypatch.setattr(ingest, "gap_scores", scores)


@pytest.fixture(autouse=True)
def fake_context_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """A search by meaning gives each child a line written by a generator
    model. In the tests, no model is loaded: the line names the document's
    title, the first line inside the prompt's <document> tag."""

    def write_line(generator: object, prompt: str) -> str:
        title = prompt.split("\n")[1]
        return f"From {title}."

    monkeypatch.setattr(
        context, "load_generator", lambda name="", dtype="": None
    )
    monkeypatch.setattr(context, "write_line", write_line)


@pytest.fixture(autouse=True)
def writer_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """A change of the question is written by a generator model. In the
    tests, no model is loaded: the rewrite adds "(rewritten)", the
    multi-query answer is two numbered versions with an empty line, and
    the hypothetical answer names the question. Every (kind, question)
    written is kept."""
    calls: list[tuple[str, str]] = []

    def write(generator: object, kind: str, question: str) -> str:
        calls.append((kind, question))
        if kind == "rewrite":
            return f"{question} (rewritten)"
        if kind == "multi-query":
            return f"1. {question} One?\n\n2. {question} Two?"
        return f"An answer to: {question}"

    monkeypatch.setattr(rewrite, "load_rewriter", lambda name="": None)
    monkeypatch.setattr(rewrite, "write", write)
    return calls


@pytest.fixture
def fake_reranker(monkeypatch: pytest.MonkeyPatch) -> FakeReranker:
    reranker = FakeReranker()
    # cli imports the name itself; compare imports it from rerank when it
    # runs.
    for module in (rerank_module, cli):
        monkeypatch.setattr(
            module,
            "load_reranker",
            lambda name="": cast(CrossEncoder, reranker),
        )
    return reranker
