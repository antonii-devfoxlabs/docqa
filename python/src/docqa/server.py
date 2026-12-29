"""Ask a model that another program runs: an inference server on this
computer, such as llama.cpp's, that speaks OpenAI's API."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from docqa.fit import Speed
from docqa.similarity import normalize

if TYPE_CHECKING:
    from openai import AsyncOpenAI, OpenAI

# Where llama.cpp's server listens unless told otherwise (checked on 29
# December 2026, version 1.2.0). 127.0.0.1 is this computer only.
SERVER = "http://127.0.0.1:9931"
# Seconds one answer may take: a processor reads a long prompt slowly.
PATIENCE = 300.0
# How many texts go in one request for vectors.
BATCH = 16
# docqa speed --server times the same answer this many times: one run says
# little on a computer that also does other work.
SPEED_RUNS = 3


class ServerError(Exception):
    """The server cannot be used, with what to do about it."""


@dataclass(frozen=True)
class ServedModel:
    """The model a server runs: its name, how its weights are kept (such
    as Q4_K_M), and, when the server tells, the tokens of context it
    reserved memory for (0 when it does not)."""

    name: str
    weights: str
    context: int

    @property
    def label(self) -> str:
        """The name the server knows the model by."""
        return f"{self.name}:{self.weights}" if self.weights else self.name


def connect_server(url: str) -> OpenAI:
    """OpenAI's SDK, sending to the server at url instead of to OpenAI."""
    from openai import OpenAI

    # The SDK insists on a key. This one is a fixed word, so a real key in
    # OPENAI_API_KEY is never sent to a program that does not need it.
    client = OpenAI(
        base_url=url.rstrip("/") + "/v1",
        api_key="no-key-needed",
        timeout=PATIENCE,
        max_retries=0,
    )
    # The SDK also reads these two from the environment and sends them.
    client.organization = None
    client.project = None
    return client


def connect_many(url: str) -> AsyncOpenAI:
    """connect_server for many questions at once, from one thread."""
    from openai import AsyncOpenAI

    one = connect_server(url)
    client = AsyncOpenAI(
        base_url=one.base_url,
        api_key=one.api_key,
        timeout=PATIENCE,
        max_retries=0,
    )
    client.organization = None
    client.project = None
    return client


@contextmanager
def explained(client: OpenAI | AsyncOpenAI) -> Iterator[None]:
    """Turn the SDK's errors into one line that says what to do."""
    from openai import APIConnectionError, APIError, APIStatusError

    where = str(client.base_url).removesuffix("/v1/")
    try:
        yield
    except APIConnectionError as error:
        raise ServerError(
            f"no server answers at {where}; start it first"
        ) from error
    except APIStatusError as error:
        if error.status_code == 503:
            raise ServerError(
                f"the server at {where} is still loading its model; try "
                "again in a moment"
            ) from error
        raise ServerError(
            f"the server at {where} refused: {error.message}"
        ) from error
    except APIError as error:
        # An answer that had started carries its error inside the stream,
        # with no status of its own.
        raise ServerError(
            f"the server at {where} broke off an answer: {error.message}"
        ) from error


def served_model(client: OpenAI) -> ServedModel:
    """The first model the server lists."""
    with explained(client):
        listed = client.models.list().data
    if not listed:
        raise ServerError("the server runs no model")
    # llama.cpp names a model as Hugging Face does, owner/name, and puts how
    # its weights are kept after a colon. Ollama's qwen3:1.7b says a size
    # there, so it stays part of the name.
    name, _, weights = listed[0].id.partition(":")
    if "/" not in name:
        name, weights = listed[0].id, ""
    meta = (listed[0].model_extra or {}).get("meta") or {}
    return ServedModel(name, weights, int(meta.get("n_ctx") or 0))


def ask_server(
    client: OpenAI, model: ServedModel, prompt: str, tokens: int
) -> str:
    """The served model's answer to the prompt, at most tokens long.
    Temperature 0: the model takes its likeliest next token each time, as
    context.reply does. No thinking either: the answers are short."""
    with explained(client):
        response = client.chat.completions.create(
            model=model.label,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=tokens,
            reasoning_effort="none",
        )
    [choice] = response.choices
    answer = (choice.message.content or "").strip()
    # An empty answer would only look wrong in an eval; say why it is empty.
    if not answer and choice.finish_reason == "length":
        raise ServerError(
            f"{model.label} spent all {tokens} tokens thinking and wrote no "
            "answer; turn its thinking off"
        )
    return answer


def stream_server(
    client: OpenAI,
    model: ServedModel,
    prompt: str,
    tokens: int,
    put: Callable[[str], None],
    stop: threading.Event,
) -> None:
    """ask_server's answer, piece by piece: put gets each piece as the
    server sends it. Once stop is set the connection closes, and the server
    stops writing for a reader who has left."""
    with (
        explained(client),
        client.chat.completions.create(
            model=model.label,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=tokens,
            reasoning_effort="none",
            stream=True,
        ) as events,
    ):
        for event in events:
            if stop.is_set():
                return
            if event.choices and event.choices[0].delta.content:
                put(event.choices[0].delta.content)


def embed_server(
    client: OpenAI, model: ServedModel, texts: list[str]
) -> list[list[float]]:
    """One vector for each text, at length 1. The server embeds exactly
    the text it gets: a model's question prompt must already be in it."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH):
        with explained(client):
            response = client.embeddings.create(
                model=model.label, input=texts[start : start + BATCH]
            )
        vectors += [normalize(row.embedding) for row in response.data]
    return vectors


def measure_server(
    client: OpenAI, model: ServedModel, prompt: str, tokens: int
) -> Speed:
    """Time one answer of tokens tokens, by the clock on this side."""
    # llama.cpp's own settings: read the whole prompt again instead of
    # keeping what it shares with the last one, and do not stop early, so
    # every run does the same work. Other servers may ignore them.
    extra = {"cache_prompt": False, "ignore_eos": True}
    read = written = 0
    first = 0.0
    start = perf_counter()
    with (
        explained(client),
        client.chat.completions.create(
            model=model.label,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=tokens,
            reasoning_effort="none",
            stream=True,
            stream_options={"include_usage": True},
            extra_body=extra,
        ) as events,
    ):
        for event in events:
            if event.usage:
                read = event.usage.prompt_tokens
                written = event.usage.completion_tokens
            if not first and event.choices and event.choices[0].delta.content:
                first = perf_counter() - start
    writing = perf_counter() - start - first
    if written < 2 or not first:
        raise ServerError("the model wrote too little to time")
    return Speed(1, read, first, writing, written, 0)
