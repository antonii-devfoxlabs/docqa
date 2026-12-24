import json
import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import psycopg
import pytest
from helpers import FakeReranker
from sentence_transformers import CrossEncoder

from docqa import (
    cli,
    context,
    decompose,
    followup,
    ingest,
    rewrite,
    route,
    tool,
)
from docqa import rerank as rerank_module
from docqa.database import database_url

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

    monkeypatch.setattr(
        rewrite, "load_rewriter", lambda name="", dtype="": None
    )
    monkeypatch.setattr(rewrite, "write", write)
    return calls


@pytest.fixture(autouse=True)
def followup_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[dict[str, str]]]:
    """A follow-up is rewritten by a generator model. In the tests, no
    model is loaded: the reply is the next question, then "about" and the
    customer's last question before it. Every conversation sent is
    kept."""
    sent: list[list[dict[str, str]]] = []

    def reply_to(
        generator: object, messages: list[dict[str, str]], max_tokens: int
    ) -> str:
        sent.append(messages)
        question = messages[-2]["content"]
        asked = [
            message["content"]
            for message in messages[:-2]
            if message["role"] == "user"
        ]
        return f"{question} (about: {asked[-1]})"

    monkeypatch.setattr(followup, "load_rewriter", lambda name="": None)
    monkeypatch.setattr(followup, "reply_to", reply_to)
    return sent


@pytest.fixture(autouse=True)
def router_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, list[str]]]:
    """Routing asks a generator model for each label's probability. In
    the tests, no model is loaded: a question that names a label gets it
    at 0.95, at 0.6 when it also says "maybe", or at 0.4 when it says
    "unsure"; any other question gets
    none at 0.97, or the first label when none is not offered. Every
    (question, labels) scored is kept."""
    calls: list[tuple[str, list[str]]] = []

    def prompt_scores(
        generator: object, prompt: str, labels: list[str]
    ) -> dict[str, float]:
        question = prompt.rsplit("Question: ", 1)[1]
        calls.append((question, labels))
        named = [label for label in labels if label in question.lower()]
        unnamed = route.NONE if route.NONE in labels else labels[0]
        best = named[0] if named else unnamed
        top = (
            0.97
            if not named
            else 0.4
            if "unsure" in question
            else 0.6
            if "maybe" in question
            else 0.95
        )
        rest = (1 - top) / (len(labels) - 1)
        return {label: top if label == best else rest for label in labels}

    monkeypatch.setattr(route, "load_router", lambda name="", dtype="": None)
    monkeypatch.setattr(route, "prompt_scores", prompt_scores)
    return calls


@pytest.fixture(autouse=True)
def splitter_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str]]:
    """Decomposition and multi-step retrieval ask a generator model. In
    the tests, no model is loaded: a question with " and " in it splits
    there into two questions on two lines, any other comes back as it is;
    after reading, the next search is the question with " (the rest)".
    Every ("split" or "next", question) written is kept."""
    calls: list[tuple[str, str]] = []

    def write(generator: object, prompt: str, max_tokens: int) -> str:
        question = prompt.split("Question: ", 1)[1].split("\n")[0]
        if prompt.startswith(decompose.SPLIT):
            calls.append(("split", question))
            first, _, second = question.partition(" and ")
            if not second:
                return question
            return f"{first.rstrip(',')}?\n{second[0].upper()}{second[1:]}"
        calls.append(("next", question))
        return f"{question} (the rest)"

    monkeypatch.setattr(decompose, "load_splitter", lambda name="": None)
    monkeypatch.setattr(decompose, "write", write)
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


@pytest.fixture(autouse=True)
def chooser_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, int, str]]:
    """With the search as a tool, Qwen3 replies to the conversation. In
    the tests, no model is loaded. A question ending with "?" gets a
    search for its own words; anything else gets an answer at once. After
    a result, a question with " and " asks for the words after it, once;
    "keep searching" asks again every time. Otherwise, or when no tool is
    offered, the reply is "Answered after N searches.". A forced call
    searches "forced: " and the question. Every (question, searches so
    far, choice) is kept."""
    calls: list[tuple[str, int, str]] = []

    def request(query: str) -> str:
        arguments = json.dumps({"query": query})
        return (
            f'<tool_call>\n{{"name": "search", "arguments": {arguments}}}'
            "\n</tool_call>"
        )

    def write_reply(
        generator: object, messages: list[dict[str, object]], choice: str
    ) -> str:
        question = str(messages[1]["content"])
        searches = sum(message["role"] == "tool" for message in messages)
        calls.append((question, searches, choice))
        answer = f"Answered after {searches} searches."
        if choice == "none":
            return answer
        if choice == "tool":
            return request(f"forced: {question}")
        if searches == 0:
            return request(question) if question.endswith("?") else answer
        if "keep searching" in question:
            return request(f"{question} {searches}")
        _, _, rest = question.partition(" and ")
        if rest and searches == 1:
            return request(rest)
        return answer

    monkeypatch.setattr(tool, "load_splitter", lambda name="": None)
    monkeypatch.setattr(tool, "write_reply", write_reply)
    return calls


@pytest.fixture
def url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The database of compose.yaml, with a schema of its own for this
    test, so your own passages table is never touched. The test is
    skipped when no database answers: run docker compose up -d first."""
    base = database_url()
    try:
        with psycopg.connect(base, connect_timeout=3) as connection:
            # The vector type lives in the public schema, which the test
            # schema is searched before.
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            schema = f"test_{uuid.uuid4().hex}"
            connection.execute(f"CREATE SCHEMA {schema}")
    except psycopg.OperationalError:
        # In CI the database must answer: a skip would hide a broken one.
        if os.environ.get("CI"):
            raise
        pytest.skip("no database; run: docker compose up -d --wait")
    url = f"{base}?options=-csearch_path%3D{schema},public"
    monkeypatch.setenv("DATABASE_URL", url)
    yield url
    with psycopg.connect(base) as connection:
        connection.execute(f"DROP SCHEMA {schema} CASCADE")
