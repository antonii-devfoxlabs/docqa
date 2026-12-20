import json
from typing import Any

import httpx2
from anthropic import Anthropic

from docqa.generate import MODEL, build_prompt, cited_sources, generate
from docqa.ingest import Passage

FOUND = [
    Passage("returns-policy.md", "Unused items", "Within 60 days."),
    Passage("returns-policy.md", "Sale items", "Within 30 days."),
    Passage("shipping.md", "Delivery", "Two working days."),
]

# A response shaped like the Messages API's, written for the tests: the
# model thinks first, so the text is not the first block.
WRITTEN = {
    "id": "msg_01DocQATest",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [
        {"type": "thinking", "thinking": "", "signature": "test"},
        {"type": "text", "text": "You have 60 days [1]."},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 120, "output_tokens": 9},
}


def fake_client(sent: list[dict[str, Any]]) -> Anthropic:
    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=WRITTEN)

    return Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )


def test_the_prompt_numbers_each_passage_with_its_source() -> None:
    prompt = build_prompt("How long?", FOUND[:1])
    assert "[1] returns-policy.md, Unused items\nWithin 60 days." in prompt
    assert prompt.endswith("Question: How long?")


def test_generate_sends_one_user_message_with_the_prompt() -> None:
    sent: list[dict[str, Any]] = []
    generate(fake_client(sent), "How long?", FOUND)
    assert sent[0]["model"] == MODEL
    assert sent[0]["messages"] == [
        {"role": "user", "content": build_prompt("How long?", FOUND)}
    ]


def test_generate_returns_the_text_and_skips_thinking() -> None:
    answer = generate(fake_client([]), "How long?", FOUND)
    assert answer == "You have 60 days [1]."


def test_cited_sources_name_each_file_once_in_passage_order() -> None:
    answer = "Two days [3]; returns take 60 [1] or 30 days [2]."
    assert cited_sources(answer, FOUND) == [
        "returns-policy.md",
        "shipping.md",
    ]


def test_an_answer_without_markers_cites_nothing() -> None:
    assert cited_sources("I don't know.", FOUND) == []
