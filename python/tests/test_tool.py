import json
from pathlib import Path
from typing import Any

import httpx2
from anthropic import Anthropic

from docqa import tool
from docqa.decompose import Search
from docqa.generate import MODEL
from docqa.ingest import Metadata, Passage
from docqa.tool import (
    MOST_SEARCHES,
    RULES,
    SEARCH_TOOL,
    SYSTEM,
    Chooser,
    as_function,
    claude_search,
    requested_queries,
    search_result,
    tool_search,
)

# Taken before the autouse fixture puts a fake in its place.
from docqa.tool import write_reply as real_write_reply

META = Metadata("Returns policy", "2026-12-01", "", "public")

PASSAGES = [
    Passage("returns-policy.md", "Unused items", "Within 60 days.", META),
    Passage("returns-policy.md", "Sale items", "Within 30 days.", META),
    Passage(
        "gift-cards.md", "Gift cards and sale items", "Onto the card.", META
    ),
    Passage("shipping.html", "Delivery", "Two working days.", META),
]


def fake_search(searched: list[str]) -> Search:
    """A search that keeps every text it gets and finds passage 1 for a
    text with "sale" in it, passage 2 for "gift", and 3 then 4 otherwise."""

    def search(text: str) -> list[tuple[int, float]]:
        searched.append(text)
        if "sale" in text:
            return [(2, 0.9), (1, 0.2)]
        if "gift" in text:
            return [(3, 0.8), (1, 0.1)]
        return [(4, 0.5), (1, 0.4)]

    return search


def test_the_tool_says_when_to_search_and_when_not() -> None:
    description = str(SEARCH_TOOL["description"])
    assert "Call it before you answer any question about the shop" in (
        description
    )
    assert "Do not call it for greetings, thanks" in description
    schema = SEARCH_TOOL["input_schema"]
    assert isinstance(schema, dict)
    assert schema["required"] == ["query"]
    assert dict(schema)["additionalProperties"] is False


def test_the_function_shape_holds_the_same_definition() -> None:
    function = as_function(SEARCH_TOOL)
    assert function["type"] == "function"
    inner = function["function"]
    assert isinstance(inner, dict)
    assert inner["name"] == "search"
    assert inner["parameters"] == SEARCH_TOOL["input_schema"]


def test_the_result_numbers_the_first_three_passages() -> None:
    found = [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6)]
    result = search_result(found, PASSAGES)
    assert result.startswith(
        "[1] returns-policy.md, Unused items\nWithin 60 days."
    )
    assert "[3] gift-cards.md, Gift cards and sale items" in result
    assert "shipping.html" not in result


def test_an_empty_result_says_so() -> None:
    assert search_result([], PASSAGES) == (
        f"No passage matches this query.\n\n{RULES}"
    )


def test_the_rules_come_after_the_passages() -> None:
    # Without them, the tool loop answered from the model's own knowledge
    # a question no passage answered. In SYSTEM, far from the passages,
    # Qwen3 1.7B said "I don't know" to half the questions they answered.
    result = search_result([(1, 0.9)], PASSAGES)
    assert result.endswith(f"Within 60 days.\n\n{RULES}")
    assert "write exactly: I don't know." in RULES
    assert "I don't know" not in SYSTEM


def test_queries_are_read_from_each_tool_call() -> None:
    text = (
        '<tool_call>\n{"name": "search", "arguments": {"query": "sale'
        ' items"}}\n</tool_call>\n<tool_call>\n{"name": "search",'
        ' "arguments": {"query": "gift  cards"}}\n</tool_call>'
    )
    assert requested_queries(text) == ["sale items", "gift cards"]


def test_a_request_docqa_cannot_check_is_skipped() -> None:
    text = (
        "<tool_call>not json</tool_call>"
        '<tool_call>{"name": "delete_order", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "search", "arguments": {"query": " "}}'
        "</tool_call>"
        '<tool_call>{"name": "search", "arguments": "sale"}</tool_call>'
    )
    assert requested_queries(text) == []


def test_text_without_a_tool_call_holds_no_query() -> None:
    assert requested_queries("I will search the help pages.") == []


def scripted(replies: list[str], seen: list[str]) -> tool.Reply:
    """A model that gives these replies in order, keeping each call's
    choice."""

    def reply(messages: list[dict[str, object]], choice: str) -> str:
        seen.append(choice)
        return replies[len(seen) - 1]

    return reply


def call(query: str) -> str:
    arguments = json.dumps({"query": query})
    return (
        f'<tool_call>\n{{"name": "search", "arguments": {arguments}}}\n'
        "</tool_call>"
    )


def test_an_answer_at_once_searches_nothing() -> None:
    searched: list[str] = []
    seen: list[str] = []
    result = tool_search(
        "Thanks!",
        scripted(["You're welcome!"], seen),
        fake_search(searched),
        PASSAGES,
    )
    assert searched == []
    assert result.queries == []
    assert result.found == []
    assert result.answer == "You're welcome!"
    assert seen == ["auto"]


def test_each_search_the_model_asks_for_runs_and_the_lists_take_turns() -> (
    None
):
    searched: list[str] = []
    seen: list[str] = []
    result = tool_search(
        "Sale teapot with a gift card?",
        scripted([call("sale items"), call("gift card"), "30 days."], seen),
        fake_search(searched),
        PASSAGES,
    )
    assert searched == ["sale items", "gift card"]
    assert result.queries == ["sale items", "gift card"]
    assert [number for number, _ in result.found] == [2, 3, 1]
    assert result.answer == "30 days."


def test_read_keeps_only_the_passages_each_result_sent() -> None:
    result = tool.Searched()
    result.add("one", [(5, 0.9), (2, 0.8), (7, 0.7), (1, 0.6)])
    result.add("two", [(2, 0.9), (4, 0.5), (9, 0.4), (3, 0.3)])
    assert result.queries == ["one", "two"]
    # The first FOUND_TOP of each search, each passage once.
    assert result.read == [5, 2, 7, 4, 9]


def test_the_call_after_the_last_search_offers_no_tool() -> None:
    searched: list[str] = []
    seen: list[str] = []
    replies = [call(f"search {n}") for n in range(MOST_SEARCHES)]
    result = tool_search(
        "Anything?",
        scripted([*replies, call("one more"), "An answer."], seen),
        fake_search(searched),
        PASSAGES,
    )
    assert len(searched) == MOST_SEARCHES
    assert seen == ["auto"] * MOST_SEARCHES + ["none"]
    # Without the tool, the reply is the answer, tool call or not.
    assert result.answer == ""


def test_requests_past_the_limit_in_one_reply_are_not_run() -> None:
    searched: list[str] = []
    seen: list[str] = []
    many = "".join(call(f"query {n}") for n in range(MOST_SEARCHES + 2))
    tool_search(
        "Many?",
        scripted([many, "Done."], seen),
        fake_search(searched),
        PASSAGES,
    )
    assert searched == [f"query {n}" for n in range(MOST_SEARCHES)]


def test_start_first_searches_the_question_before_the_model_reads() -> None:
    searched: list[str] = []
    seen: list[str] = []
    result = tool_search(
        "Can I return a sale teapot?",
        scripted(["30 days."], seen),
        fake_search(searched),
        PASSAGES,
        start="first",
    )
    assert searched == ["Can I return a sale teapot?"]
    assert result.queries == ["Can I return a sale teapot?"]
    assert [number for number, _ in result.found] == [2, 1]


def test_start_forced_makes_only_the_first_call_search() -> None:
    searched: list[str] = []
    seen: list[str] = []
    result = tool_search(
        "Can I return a sale teapot?",
        scripted([call("sale items"), "30 days."], seen),
        fake_search(searched),
        PASSAGES,
        start="forced",
    )
    assert seen == ["tool", "auto"]
    assert searched == ["sale items"]
    assert result.answer == "30 days."


class FakeTokens(dict[str, Any]):
    def to(self, device: str) -> FakeTokens:
        return self


def test_a_forced_reply_starts_with_the_request_words() -> None:
    import torch

    prompts: list[str] = []
    offered: list[object] = []

    class Tokenizer:
        def apply_chat_template(
            self, messages: object, tools: object, **settings: object
        ) -> str:
            offered.append(tools)
            return "PROMPT"

        def __call__(self, text: str, return_tensors: str) -> FakeTokens:
            prompts.append(text)
            return FakeTokens(input_ids=torch.zeros((1, 2)))

        def batch_decode(self, tokens: object) -> list[str]:
            return ['sale items"}}\n</tool_call><|im_end|>']

    class Model:
        device = "cpu"

        def generate(self, **settings: object) -> torch.Tensor:
            return torch.zeros((1, 5))

    generator = (Tokenizer(), Model())
    written = real_write_reply(
        generator,  # type: ignore[arg-type]
        [{"role": "user", "content": "Sale?"}],
        "tool",
    )
    assert prompts == ["PROMPT" + tool.FORCED]
    assert requested_queries(written) == ["sale items"]
    real_write_reply(generator, [], "none")  # type: ignore[arg-type]
    assert offered[0] is not None
    assert offered[1] is None


def test_the_model_reads_its_request_and_the_result() -> None:
    conversations: list[list[dict[str, object]]] = []

    def reply(messages: list[dict[str, object]], choice: str) -> str:
        conversations.append([dict(message) for message in messages])
        return call("sale items") if len(conversations) == 1 else "Done."

    tool_search("Sale?", reply, fake_search([]), PASSAGES)
    last = conversations[-1]
    assert [message["role"] for message in last] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert last[2]["tool_calls"] == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "arguments": {"query": "sale items"},
            },
        }
    ]
    assert str(last[3]["content"]).startswith("[1] returns-policy.md, Sale")


def test_the_chooser_saves_replies_and_asks_once(
    tmp_path: Path, chooser_calls: list[tuple[str, int, str]]
) -> None:
    for _ in range(2):
        chooser = Chooser(tmp_path)
        tool_search("Sale?", chooser.reply, fake_search([]), PASSAGES)
        chooser.save()
    # Two calls the first time (search, then answer), none the second.
    assert chooser_calls == [("Sale?", 0, "auto"), ("Sale?", 1, "auto")]
    saved = json.loads(tool.replies_path(tmp_path, tool.CHOOSER).read_text())
    assert saved["made_by"] == {
        "version": tool.VERSION,
        "generator": tool.CHOOSER,
    }


def test_a_new_version_writes_every_reply_again(
    tmp_path: Path,
    chooser_calls: list[tuple[str, int, str]],
    monkeypatch: Any,
) -> None:
    chooser = Chooser(tmp_path)
    tool_search("Thanks", chooser.reply, fake_search([]), PASSAGES)
    chooser.save()
    monkeypatch.setattr(tool, "VERSION", tool.VERSION + 1)
    chooser = Chooser(tmp_path)
    tool_search("Thanks", chooser.reply, fake_search([]), PASSAGES)
    assert len(chooser_calls) == 2


# Responses shaped like the Messages API's, written for the tests.
def message(content: list[dict[str, object]], stop: str) -> dict[str, object]:
    return {
        "id": "msg_01DocQATool",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 300, "output_tokens": 20},
    }


def use(query: str, number: int) -> dict[str, object]:
    return {
        "type": "tool_use",
        "id": f"toolu_0{number}",
        "name": "search",
        "input": {"query": query},
    }


def fake_client(
    sent: list[dict[str, Any]], replies: list[dict[str, object]]
) -> Anthropic:
    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=replies[len(sent) - 1])

    return Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )


def test_claude_gets_the_tool_and_each_result_goes_back() -> None:
    sent: list[dict[str, Any]] = []
    replies = [
        message([use("sale items", 1)], "tool_use"),
        message([{"type": "text", "text": "Within 30 days."}], "end_turn"),
    ]
    searched: list[str] = []
    result = claude_search(
        fake_client(sent, replies),
        "Can I return a sale teapot?",
        fake_search(searched),
        PASSAGES,
    )
    assert searched == ["sale items"]
    assert result.answer == "Within 30 days."
    first, second = sent
    assert first["tools"] == [SEARCH_TOOL]
    assert first["tool_choice"] == {"type": "auto"}
    assert first["system"] == tool.SYSTEM
    returned = second["messages"][-1]["content"][0]
    assert returned["type"] == "tool_result"
    assert returned["tool_use_id"] == "toolu_01"
    assert returned["content"].startswith("[1] returns-policy.md, Sale")
    assert returned["is_error"] is False


def test_claude_answers_with_tool_choice_none_after_the_last_search() -> None:
    sent: list[dict[str, Any]] = []
    replies = [
        message([use(f"query {n}", n)], "tool_use")
        for n in range(MOST_SEARCHES)
    ]
    replies.append(message([{"type": "text", "text": "Done."}], "end_turn"))
    claude_search(
        fake_client(sent, replies), "Many?", fake_search([]), PASSAGES
    )
    assert [request["tool_choice"] for request in sent] == [
        {"type": "auto"}
    ] * MOST_SEARCHES + [{"type": "none"}]


def test_claude_start_first_sends_the_question_search_as_a_tool_round() -> (
    None
):
    sent: list[dict[str, Any]] = []
    replies = [message([{"type": "text", "text": "30 days."}], "end_turn")]
    searched: list[str] = []
    claude_search(
        fake_client(sent, replies),
        "Sale teapot?",
        fake_search(searched),
        PASSAGES,
        start="first",
    )
    assert searched == ["Sale teapot?"]
    roles = [item["role"] for item in sent[0]["messages"]]
    assert roles == ["user", "assistant", "user"]
    request = sent[0]["messages"][1]["content"][0]
    result = sent[0]["messages"][2]["content"][0]
    assert request["type"] == "tool_use"
    assert result["tool_use_id"] == request["id"]


def test_claude_start_forced_names_the_search_in_the_first_call() -> None:
    sent: list[dict[str, Any]] = []
    replies = [
        message([use("sale items", 1)], "tool_use"),
        message([{"type": "text", "text": "30 days."}], "end_turn"),
    ]
    claude_search(
        fake_client(sent, replies),
        "Sale teapot?",
        fake_search([]),
        PASSAGES,
        start="forced",
    )
    assert [request["tool_choice"] for request in sent] == [
        {"type": "tool", "name": "search"},
        {"type": "auto"},
    ]
