import gc
import json
import re
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic
from google.genai import Client as GoogleClient
from google.genai import types
from openai import OpenAI

from docqa.providers import (
    HOSTED,
    KEYS,
    PROVIDERS,
    TRIES,
    ask_anthropic,
    ask_google,
    ask_openai,
    has_key,
    hosted,
    stream_anthropic,
    stream_google,
    stream_openai,
    streamed,
)


def test_every_provider_has_a_model_and_a_key() -> None:
    assert PROVIDERS == ("anthropic", "google", "openai")
    assert set(KEYS) == set(HOSTED) == set(PROVIDERS)


def test_has_key_reads_the_provider_s_own_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (*KEYS.values(), "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert not any(has_key(provider) for provider in PROVIDERS)
    monkeypatch.setenv("OPENAI_API_KEY", "  ")
    assert not has_key("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-a-test-key")
    assert has_key("openai")
    assert not has_key("anthropic")
    # Google's SDK reads either name.
    monkeypatch.setenv("GOOGLE_API_KEY", "a-test-key")
    assert has_key("google")


def test_ask_anthropic_sends_the_system_prompt_and_the_limit() -> None:
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": HOSTED["anthropic"],
                "content": [{"type": "text", "text": "Grade: yes"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )

    client = Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    assert ask_anthropic(client)("Rules.", "Grade it.", 1000) == "Grade: yes"
    assert sent[0]["model"] == HOSTED["anthropic"]
    assert sent[0]["system"] == "Rules."
    assert sent[0]["max_tokens"] == 1000
    assert sent[0]["messages"] == [{"role": "user", "content": "Grade it."}]


def google_client(sent: list[dict[str, Any]]) -> GoogleClient:
    """Google's SDK on a fake connection: it keeps each request's body
    and replies with a thought, then two lines of text."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/interactions")
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "interaction_1",
                "status": "completed",
                "steps": [
                    {"type": "thought", "signature": "abc"},
                    {
                        "type": "model_output",
                        "content": [
                            {"type": "text", "text": "Reason: x\nGrade: no"}
                        ],
                    },
                ],
            },
        )

    return GoogleClient(
        api_key="a-test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(answer))
        ),
    )


def test_ask_google_returns_the_text_without_the_thinking() -> None:
    sent: list[dict[str, Any]] = []
    ask = ask_google(google_client(sent))
    assert ask("Rules.", "Grade it.", 1000) == "Reason: x\nGrade: no"
    assert sent[0] == {
        "model": HOSTED["google"],
        "system_instruction": "Rules.",
        "input": "Grade it.",
        "generation_config": {"max_output_tokens": 1000},
        "store": False,
        "stream": False,
    }
    # No system prompt: none is sent.
    ask("", "Grade it.", 50)
    assert "system_instruction" not in sent[1]


def openai_client(sent: list[dict[str, Any]]) -> OpenAI:
    """OpenAI's SDK on a fake connection: it keeps each request's body
    and replies with one message of two lines."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/responses")
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": HOSTED["openai"],
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Reason: x\nGrade: yes",
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    return OpenAI(
        api_key="sk-a-test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )


def test_ask_openai_sends_the_instructions_and_the_limit() -> None:
    sent: list[dict[str, Any]] = []
    ask = ask_openai(openai_client(sent))
    assert ask("Rules.", "Grade it.", 1000) == "Reason: x\nGrade: yes"
    assert sent[0] == {
        "model": HOSTED["openai"],
        "instructions": "Rules.",
        "input": "Grade it.",
        "max_output_tokens": 1000,
        "store": False,
    }
    ask("", "Grade it.", 50)
    assert "instructions" not in sent[1]


class Body(httpx2.SyncByteStream):
    """A reply's body, one event at a time, that notes when it is
    closed: a closed body is a closed connection to the provider."""

    def __init__(self, chunks: list[bytes], closed: list[str]) -> None:
        self.chunks = chunks
        self.closed = closed

    def __iter__(self) -> Iterator[bytes]:
        yield from self.chunks

    def close(self) -> None:
        self.closed.append("closed")


def events(
    closed: list[str], listed: list[tuple[str, dict[str, Any]]]
) -> httpx2.Response:
    """A reply of server-sent events, as a provider streams one."""
    chunks = [
        f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
        for name, data in listed
    ]
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=Body(chunks, closed),
    )


def anthropic_streaming(
    sent: list[dict[str, Any]], closed: list[str]
) -> Anthropic:
    """A Anthropic client that streams a fake reply. Each request's
    body goes into sent; closed notes when the reply is closed."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        delta = {"type": "content_block_delta", "index": 0}
        return events(
            closed,
            [
                (
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "model": HOSTED["anthropic"],
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": 10, "output_tokens": 1},
                        },
                    },
                ),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {**delta, "delta": {"type": "text_delta", "text": "Yes"}},
                ),
                (
                    "content_block_delta",
                    {
                        **delta,
                        "delta": {"type": "text_delta", "text": " [1]."},
                    },
                ),
                (
                    "content_block_stop",
                    {"type": "content_block_stop", "index": 0},
                ),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": "end_turn",
                            "stop_sequence": None,
                        },
                        "usage": {"output_tokens": 3},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ],
        )

    client = Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    return client


def google_streaming(
    sent: list[dict[str, Any]], closed: list[str]
) -> GoogleClient:
    """A Gemini client that streams a fake reply. Each request's
    body goes into sent; closed notes when the reply is closed."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/interactions")
        sent.append(json.loads(request.content))
        return events(
            closed,
            [
                (
                    "interaction.created",
                    {
                        "event_type": "interaction.created",
                        "interaction": {"id": "i1", "status": "in_progress"},
                    },
                ),
                (
                    "step.start",
                    {
                        "event_type": "step.start",
                        "index": 0,
                        "step": {"type": "thought"},
                    },
                ),
                (
                    "step.delta",
                    {
                        "event_type": "step.delta",
                        "index": 0,
                        "delta": {
                            "type": "thought_summary",
                            "content": {"type": "text", "text": "Hmm."},
                        },
                    },
                ),
                (
                    "step.start",
                    {
                        "event_type": "step.start",
                        "index": 1,
                        "step": {"type": "model_output"},
                    },
                ),
                (
                    "step.delta",
                    {
                        "event_type": "step.delta",
                        "index": 1,
                        "delta": {"type": "text", "text": "Yes"},
                    },
                ),
                (
                    "step.delta",
                    {
                        "event_type": "step.delta",
                        "index": 1,
                        "delta": {"type": "text", "text": " [1]."},
                    },
                ),
                (
                    "interaction.completed",
                    {
                        "event_type": "interaction.completed",
                        "interaction": {"id": "i1", "status": "completed"},
                    },
                ),
            ],
        )

    client = GoogleClient(
        api_key="a-test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(answer))
        ),
    )
    return client


def openai_streaming(sent: list[dict[str, Any]], closed: list[str]) -> OpenAI:
    """A OpenAI client that streams a fake reply. Each request's
    body goes into sent; closed notes when the reply is closed."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/responses")
        sent.append(json.loads(request.content))
        response = {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "status": "in_progress",
            "model": HOSTED["openai"],
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        delta = {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "logprobs": [],
        }
        return events(
            closed,
            [
                (
                    "response.created",
                    {
                        "type": "response.created",
                        "sequence_number": 0,
                        "response": response,
                    },
                ),
                (
                    "response.output_text.delta",
                    {**delta, "sequence_number": 1, "delta": "Yes"},
                ),
                (
                    "response.output_text.delta",
                    {**delta, "sequence_number": 2, "delta": " [1]."},
                ),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "sequence_number": 3,
                        "response": {**response, "status": "completed"},
                    },
                ),
            ],
        )

    client = OpenAI(
        api_key="sk-a-test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    return client


def test_stream_anthropic_yields_the_text_pieces() -> None:
    sent: list[dict[str, Any]] = []

    client = anthropic_streaming(sent, [])
    stream = stream_anthropic(client)
    assert list(stream("", "Is it safe?", 1000)) == ["Yes", " [1]."]
    assert sent[0]["stream"] is True
    assert sent[0]["max_tokens"] == 1000
    assert "system" not in sent[0]


def test_stream_google_yields_the_text_without_the_thinking() -> None:
    sent: list[dict[str, Any]] = []

    client = google_streaming(sent, [])
    stream = stream_google(client)
    assert list(stream("Rules.", "Is it safe?", 1000)) == ["Yes", " [1]."]
    assert sent[0]["stream"] is True
    assert sent[0]["system_instruction"] == "Rules."
    assert sent[0]["store"] is False


def test_stream_openai_yields_the_text_deltas() -> None:
    sent: list[dict[str, Any]] = []

    client = openai_streaming(sent, [])
    stream = stream_openai(client)
    assert list(stream("", "Is it safe?", 1000)) == ["Yes", " [1]."]
    assert sent[0]["stream"] is True
    assert sent[0]["store"] is False
    assert "instructions" not in sent[0]


@pytest.mark.parametrize(
    ("make_client", "make_stream"),
    [
        (anthropic_streaming, stream_anthropic),
        (google_streaming, stream_google),
        (openai_streaming, stream_openai),
    ],
    ids=["anthropic", "google", "openai"],
)
def test_a_closed_stream_closes_the_connection_at_once(
    make_client: Any, make_stream: Any
) -> None:
    closed: list[str] = []
    pieces = make_stream(make_client([], closed))("", "Is it safe?", 1000)
    assert next(pieces) == "Yes"
    collecting = gc.isenabled()
    # With the garbage collector off, only the wrapper itself can close
    # the reply: nothing else gets round to it later.
    gc.disable()
    try:
        pieces.close()
        assert closed == ["closed"]
    finally:
        if collecting:
            gc.enable()


@pytest.fixture
def busy(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """A provider that answers 503 to everything, on this computer: every
    SDK is pointed at it. Gives the paths it was asked, one per request. A
    real server, because the retries happen below a fake client."""
    asked: list[str] = []
    body = json.dumps({"error": {"message": "busy", "code": 503}}).encode()

    class Busy(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"] or 0))
            asked.append(self.path)
            self.send_response(503)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *arguments: Any) -> None:
            """Keep the test's output quiet."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Busy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    for name in KEYS.values():
        monkeypatch.setenv(name, "a-test-key")
    yield asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_every_provider_is_tried_the_same_number_of_times(
    provider: str, busy: list[str]
) -> None:
    calls: list[Callable[[], object]] = [
        lambda: hosted(provider)("", "Q?", 5),
        lambda: list(streamed(provider)("", "Q?", 5)),
    ]
    for call in calls:
        busy.clear()
        with pytest.raises(Exception, match="busy|503"):
            call()
        assert len(busy) == TRIES


def test_no_client_is_made_without_docqa_s_tries() -> None:
    """A client made anywhere else would retry as its SDK likes."""
    bare = re.compile(r"\b(?:Anthropic|OpenAI|genai\.Client)\(")
    folder = Path(__file__).parents[1] / "src" / "docqa"
    made = {
        path.name
        for path in folder.glob("*.py")
        if bare.search(path.read_text(encoding="utf-8"))
    }
    # server.py asks a model on this computer, once, and says what is wrong.
    assert made == {"providers.py", "server.py"}
