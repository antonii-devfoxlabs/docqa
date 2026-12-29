"""Many users at once, on a fake connection: no server, no model."""

import asyncio
import json
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from docqa.evaluate import Case, Label
from docqa.ingest import Metadata, Passage
from docqa.load import Visit, run_load, user_prompts, waits_of
from docqa.server import SERVER, ServedModel, ServerError

META = Metadata(title="", date="", author="", access="public")
QWEN = ServedModel("ggml-org/Qwen3-1.7B-GGUF", "Q4_K_M", 4096)


def answered(*texts: str) -> httpx2.Response:
    """A streamed answer of these pieces, then what it cost."""
    usage = {"prompt_tokens": 300, "completion_tokens": 7, "total_tokens": 1}
    choices = [[{"index": 0, "delta": {"content": text}}] for text in texts]
    parts: list[dict[str, Any]] = [{"choices": one} for one in choices]
    parts.append({"choices": [], "usage": usage})
    base = {"id": "1", "object": "chat.completion.chunk", "created": 1}
    lines = [
        f"data: {json.dumps({**base, 'model': 'm', **part})}\n\n"
        for part in parts
    ]
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join([*lines, "data: [DONE]\n\n"]),
    )


def many(answer: Any) -> AsyncOpenAI:
    """OpenAI's SDK whose requests the coroutine answer gets."""
    transport = httpx2.MockTransport(answer)
    return AsyncOpenAI(
        base_url=SERVER + "/v1",
        api_key="no-key-needed",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport),
    )


def test_no_user_waits_for_another_before_asking() -> None:
    """The fake server answers nobody until all three questions are in: a
    load that asked one after the other would never end."""
    asked: list[str] = []

    async def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert (body["max_tokens"], body["cache_prompt"]) == (150, False)
        asked.append(body["messages"][0]["content"])
        while len(asked) < 3:
            await asyncio.sleep(0.001)
        return answered("Within", " 30 days")

    async def load() -> list[Visit]:
        prompts = ["one", "two", "three"]
        return await asyncio.wait_for(
            run_load(many(answer), QWEN, prompts, 0.01, 150), timeout=20
        )

    visits = asyncio.run(load())
    assert sorted(asked) == ["one", "three", "two"]
    # Each user came a moment after the one before.
    assert visits[0].asked < visits[1].asked < visits[2].asked
    for one in visits:
        assert one.asked < one.first <= one.done
        assert (one.read, one.written) == (300, 7)


def test_a_server_that_refuses_ends_the_load_with_its_reason() -> None:
    async def full(request: httpx2.Request) -> httpx2.Response:
        body = {"error": {"message": "the queue is full", "code": 429}}
        return httpx2.Response(429, json=body)

    with pytest.raises(ServerError, match="refused: .*queue is full"):
        asyncio.run(run_load(many(full), QWEN, ["one"], 0, 150))


def test_an_answer_the_server_breaks_off_says_why() -> None:
    """The status, 200, went out with the first piece: the error comes
    inside the stream."""

    async def broken(request: httpx2.Request) -> httpx2.Response:
        error = {"error": {"message": "Context size exceeded", "code": 500}}
        first = answered("Within").text.partition("\n\n")[0]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"{first}\n\ndata: {json.dumps(error)}\n\n",
        )

    with pytest.raises(ServerError, match="broke off .*Context size"):
        asyncio.run(run_load(many(broken), QWEN, ["one"], 0, 150))


def test_an_empty_answer_is_not_timed() -> None:
    async def silent(request: httpx2.Request) -> httpx2.Response:
        return answered()

    with pytest.raises(ServerError, match="no answer to time"):
        asyncio.run(run_load(many(silent), QWEN, ["one"], 0, 150))


def test_waits_are_counted_from_each_user_s_own_question() -> None:
    waits = waits_of(
        [
            Visit(0.0, 1.0, 2.0, 300, 20),
            Visit(1.0, 4.0, 5.0, 300, 30),
            Visit(2.0, 4.0, 10.0, 300, 50),
        ]
    )
    assert (waits.first_middle, waits.first_slowest) == (2.0, 3.0)
    assert (waits.whole_middle, waits.whole_slowest) == (4.0, 8.0)
    assert (waits.done, waits.written, waits.together) == (10.0, 100, 10.0)


def test_each_user_asks_another_question_with_its_own_passages() -> None:
    passages = [
        Passage(f"{name}.md", name, f"About {name}.", META)
        for name in ("lamps", "bowls", "vases", "mugs")
    ]
    cases = [
        Case(f"What of {name}?", "plain", "customer", [label], ["x"])
        for name in ("mugs", "lamps", "bowls")
        for label in [Label(f"{name}.md", name, "")]
    ]
    first, second = user_prompts(cases, passages, 2)
    assert "What of mugs?" in first and "What of lamps?" in second
    # The passage that answers comes first, then others up to three.
    assert first.index("About mugs.") < first.index("About lamps.")
    assert "About vases." not in first
