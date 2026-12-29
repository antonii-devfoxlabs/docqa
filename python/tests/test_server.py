"""The server module on a fake connection: no server, no model."""

import base64
import json
import struct
import threading
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from openai import OpenAI

from docqa.server import (
    SERVER,
    ServedModel,
    ServerError,
    ask_server,
    connect_many,
    connect_server,
    embed_server,
    measure_server,
    served_model,
    stream_server,
)

QWEN = ServedModel("ggml-org/Qwen3-1.7B-GGUF", "Q4_K_M", 4096)


def fake(answer: Callable[[httpx2.Request], httpx2.Response]) -> OpenAI:
    """OpenAI's SDK whose requests answer gets instead of a server."""
    return OpenAI(
        base_url=SERVER + "/v1",
        api_key="no-key-needed",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
    )


def test_a_real_key_never_goes_to_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "a-real-key")
    client = connect_server(SERVER + "/")
    assert client.api_key == "no-key-needed"
    assert str(client.base_url) == "http://127.0.0.1:9931/v1/"


def test_the_account_s_names_never_go_to_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_ORG_ID", "org-of-the-reader")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-of-the-reader")
    monkeypatch.setenv("OPENAI_API_KEY", "a-real-key")
    many = connect_many(SERVER)
    assert many.api_key == "no-key-needed"
    for client in (connect_server(SERVER), many):
        assert "of-the-reader" not in str(client.default_headers)


def test_the_served_model_s_name_and_weights_are_told_apart() -> None:
    def listed(entry: dict[str, Any]) -> ServedModel:
        entry = {"object": "model", "created": 1, "owned_by": "me", **entry}
        return served_model(
            fake(lambda request: httpx2.Response(200, json={"data": [entry]}))
        )

    meta = {"n_ctx": 4096, "size": 1_276_487_680}
    found = listed({"id": QWEN.label, "meta": meta})
    assert found == QWEN
    # Ollama puts the model's size after the colon and tells no context.
    assert listed({"id": "qwen3:1.7b"}) == ServedModel("qwen3:1.7b", "", 0)
    assert listed({"id": "my-model"}).label == "my-model"


def test_a_server_with_no_model_is_an_error() -> None:
    client = fake(lambda request: httpx2.Response(200, json={"data": []}))
    with pytest.raises(ServerError, match="runs no model"):
        served_model(client)


def test_a_server_that_is_not_running_says_so() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(ServerError) as stopped:
        served_model(fake(refuse))
    assert str(stopped.value) == (
        "no server answers at http://127.0.0.1:9931; start it first"
    )


def test_a_loading_server_and_a_refusal_are_told_apart() -> None:
    def status(code: int, message: str) -> OpenAI:
        body = {"error": {"message": message, "code": code}}
        return fake(lambda request: httpx2.Response(code, json=body))

    with pytest.raises(ServerError, match="still loading its model"):
        ask_server(status(503, "Loading model"), QWEN, "Hi", 5)
    with pytest.raises(ServerError, match="refused: .*too long"):
        ask_server(status(400, "the prompt is too long"), QWEN, "Hi", 5)


def completion(text: str, finish: str) -> httpx2.Response:
    """A whole answer, as a server sends it."""
    message = {"role": "assistant", "content": text}
    choice = {"index": 0, "finish_reason": finish, "message": message}
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": QWEN.label,
            "choices": [choice],
        },
    )


def test_an_answer_lost_to_thinking_is_an_error_not_an_empty_answer() -> None:
    client = fake(lambda request: completion("", "length"))
    with pytest.raises(ServerError, match="spent all 150 tokens thinking"):
        ask_server(client, QWEN, "Q?", 150)
    # A model that chose to say nothing is not an error.
    silent = fake(lambda request: completion("", "stop"))
    assert ask_server(silent, QWEN, "Q?", 150) == ""


def test_ask_server_sends_the_prompt_without_thinking() -> None:
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/chat/completions"
        sent.append(json.loads(request.content))
        return completion(" Within 30 days [1]. ", "stop")

    assert ask_server(fake(answer), QWEN, "Q?", 150) == "Within 30 days [1]."
    assert sent == [
        {
            "model": "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M",
            "messages": [{"role": "user", "content": "Q?"}],
            "temperature": 0,
            "max_tokens": 150,
            "reasoning_effort": "none",
        }
    ]


def test_embed_server_keeps_the_order_and_makes_length_one() -> None:
    sizes: list[int] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        texts = json.loads(request.content)["input"]
        sizes.append(len(texts))
        data = [
            {
                "object": "embedding",
                "index": index,
                "embedding": base64.b64encode(
                    struct.pack("<2f", 3.0, 4.0 * int(text))
                ).decode(),
            }
            for index, text in enumerate(texts)
        ]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": "m",
                "data": data,
                "usage": usage,
            },
        )

    texts = ["1"] * 16 + ["0"]
    vectors = embed_server(fake(answer), QWEN, texts)
    assert sizes == [16, 1]
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[16] == pytest.approx([1.0, 0.0])


def events(*parts: dict[str, Any]) -> httpx2.Response:
    """A streamed answer: one data line per part, then the end mark."""
    base = {"id": "1", "object": "chat.completion.chunk", "created": 1}
    lines = [f"data: {json.dumps({**base, **part})}\n\n" for part in parts]
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join([*lines, "data: [DONE]\n\n"]),
    )


def piece(text: str) -> dict[str, Any]:
    return {
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": text}}],
    }


def test_measure_server_counts_what_the_server_says_it_did() -> None:
    sent: list[dict[str, Any]] = []
    usage = {
        "prompt_tokens": 299,
        "completion_tokens": 40,
        "total_tokens": 339,
    }

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        last = {"model": "m", "choices": [], "usage": usage}
        return events(piece("Within"), piece(" 30 days"), last)

    speed = measure_server(fake(answer), QWEN, "Q?", 40)
    assert (speed.users, speed.read, speed.tokens) == (1, 299, 40)
    assert speed.first > 0 and speed.writing > 0
    # The whole prompt is read each time, and no answer stops early.
    assert sent[0]["cache_prompt"] is False
    assert sent[0]["ignore_eos"] is True


def test_measure_server_refuses_an_answer_too_short_to_time() -> None:
    usage = {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9}
    last = {"model": "m", "choices": [], "usage": usage}
    with pytest.raises(ServerError, match="too little to time"):
        measure_server(fake(lambda request: events(last)), QWEN, "Q?", 40)


def test_stream_server_puts_each_piece_until_the_reader_leaves() -> None:
    def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert (body["stream"], body["max_tokens"]) == (True, 150)
        return events(piece("Within"), piece(" 30"), piece(" days"))

    put: list[str] = []
    stop = threading.Event()
    stream_server(fake(answer), QWEN, "Q?", 150, put.append, stop)
    assert put == ["Within", " 30", " days"]

    def leave(text: str) -> None:
        put.append(text)
        stop.set()

    put.clear()
    stream_server(fake(answer), QWEN, "Q?", 150, leave, stop)
    assert put == ["Within"]
