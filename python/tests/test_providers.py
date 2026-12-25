import json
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
    ask_anthropic,
    ask_google,
    ask_openai,
    has_key,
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
    }
    ask("", "Grade it.", 50)
    assert "instructions" not in sent[1]
