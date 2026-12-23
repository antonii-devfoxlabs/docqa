import json
from typing import Any

import httpx2
from anthropic import Anthropic

from docqa.generate import (
    MODEL,
    ask_model,
    build_prompt,
    cited_sources,
    generate,
    numbered_passages,
)
from docqa.ingest import Metadata, Passage

META = Metadata("Returns policy", "2026-12-01", "", "public")

FOUND = [
    Passage("returns-policy.md", "Unused items", "Within 60 days.", META),
    Passage("returns-policy.md", "Sale items", "Within 30 days.", META),
    Passage("shipping.md", "Delivery", "Two working days.", META),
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
    assert (
        "[1] returns-policy.md, Returns policy, 2026-12-01\n"
        "Unused items\nWithin 60 days."
    ) in prompt
    assert prompt.endswith("Question: How long?")


def test_the_prompt_says_when_a_passage_has_no_date() -> None:
    undated = Metadata("Lamp shades", "", "", "public")
    passage = Passage("lamp-shades.md", "Sizes", "Three sizes.", undated)
    prompt = build_prompt("Which size?", [passage])
    assert "[1] lamp-shades.md, Lamp shades, no date\nSizes" in prompt


def test_passages_can_be_numbered_without_their_dates() -> None:
    assert numbered_passages(FOUND[:1], dated=False) == (
        "[1] returns-policy.md, Returns policy\nUnused items\nWithin 60 days."
    )


def test_the_instruction_says_to_follow_the_later_passage() -> None:
    prompt = build_prompt("How long?", FOUND)
    assert "follow the one with the later date" in prompt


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


def test_ask_model_sends_a_system_prompt_only_when_given() -> None:
    sent: list[dict[str, Any]] = []
    client = fake_client(sent)
    assert ask_model(client, "Hi", 100, "Rules.") == "You have 60 days [1]."
    ask_model(client, "Hi", 100)
    assert sent[0]["system"] == "Rules."
    assert "system" not in sent[1]
