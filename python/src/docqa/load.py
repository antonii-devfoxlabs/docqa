"""Send an inference server many users' questions, a moment apart, and time
what each user waits for."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

from docqa.evaluate import FOUND_TOP, Case, labelled
from docqa.generate import build_prompt
from docqa.ingest import Passage
from docqa.server import ServedModel, ServerError, explained

if TYPE_CHECKING:
    from openai import AsyncOpenAI


@dataclass(frozen=True)
class Visit:
    """One user's question: when it was asked, when the first piece of its
    answer came and when the last did, in seconds since the load began, and
    the tokens the model read and wrote for it."""

    asked: float
    first: float
    done: float
    read: int
    written: int

    @property
    def first_wait(self) -> float:
        """Seconds this user looked at an empty screen."""
        return self.first - self.asked

    @property
    def whole_wait(self) -> float:
        """Seconds until this user had the whole answer."""
        return self.done - self.asked


@dataclass(frozen=True)
class Waits:
    """What the users of one load waited: the middle user and the slowest
    one, for the first token and for the whole answer. together is how many
    tokens a second the server wrote for all of them."""

    first_middle: float
    first_slowest: float
    whole_middle: float
    whole_slowest: float
    done: float
    written: int
    together: float


def user_prompts(
    cases: list[Case], passages: list[Passage], users: int
) -> list[str]:
    """One prompt per user, each a different question of the evals with the
    passages that answer it, filled up to as many as docqa ask gives."""
    prompts = []
    for case in cases[:users]:
        answers = labelled(passages, case)
        others = [passage for passage in passages if passage not in answers]
        given = (answers + others)[:FOUND_TOP]
        prompts.append(build_prompt(case.question, given))
    return prompts


async def visit(
    client: AsyncOpenAI,
    model: ServedModel,
    prompt: str,
    tokens: int,
    start: float,
) -> Visit:
    """Ask one question, read its answer to the end and time both."""
    asked = perf_counter() - start
    first = 0.0
    read = written = 0
    events = await client.chat.completions.create(
        model=model.label,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=tokens,
        reasoning_effort="none",
        stream=True,
        stream_options={"include_usage": True},
        # llama.cpp's own setting, as in measure_server: read the whole
        # prompt, so a second load does the same work as the first.
        extra_body={"cache_prompt": False},
    )
    async for event in events:
        if event.usage:
            read = event.usage.prompt_tokens
            written = event.usage.completion_tokens
        if not first and event.choices and event.choices[0].delta.content:
            first = perf_counter() - start
    if not first:
        raise ServerError("the model wrote no answer to time")
    return Visit(asked, first, perf_counter() - start, read, written)


async def run_load(
    client: AsyncOpenAI,
    model: ServedModel,
    prompts: Sequence[str],
    every: float,
    tokens: int,
) -> list[Visit]:
    """Every prompt as a user of its own, one more every few seconds. No
    user waits for another here: whatever waiting there is, the server
    does."""
    start = perf_counter()

    async def user(number: int, prompt: str) -> Visit:
        await asyncio.sleep(number * every)
        return await visit(client, model, prompt, tokens, start)

    with explained(client):
        return await asyncio.gather(
            *(user(number, prompt) for number, prompt in enumerate(prompts))
        )


def waits_of(visits: Sequence[Visit]) -> Waits:
    """The middle and the slowest user of a load, and its whole speed."""
    first = [one.first_wait for one in visits]
    whole = [one.whole_wait for one in visits]
    done = max(one.done for one in visits)
    written = sum(one.written for one in visits)
    return Waits(
        median(first),
        max(first),
        median(whole),
        max(whole),
        done,
        written,
        written / done,
    )
