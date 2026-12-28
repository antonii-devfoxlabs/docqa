import threading
from collections.abc import Callable

from anthropic import Anthropic, omit

from docqa.context import Generator, reply, stream_reply
from docqa.ingest import Passage

MODEL = "claude-haiku-5-5"
# An open-weight model that answers on your own computer: no key, no cost
# per call. Qwen3 1.7B (Apache 2.0, about 4 GB, downloaded from Hugging
# Face the first time) runs on a laptop's processor. It is far smaller
# than the models providers host, so it makes more mistakes, and an eval
# shows them plainly.
LOCAL_MODEL = "Qwen/Qwen3-1.7B"
# Two short sentences and a passage number fit with room to spare.
LOCAL_TOKENS = 150
INSTRUCTION = (
    "Answer the question from the passages below. After each fact, write"
    " the number of its passage, such as [1]. Each passage gives the day"
    " its document last changed: if two passages disagree, follow the"
    " one with the later date. If the passages do not answer the"
    " question, write exactly: I don't know. Answer in one or two short"
    " sentences."
)
# The sentence of INSTRUCTION that tells the model which of two passages
# to follow when they disagree.
DATES = (
    " Each passage gives the day its document last changed: if two"
    " passages disagree, follow the one with the later date."
)
# The sentence of INSTRUCTION that asks for a passage number only.
CITE = " After each fact, write the number of its passage, such as [1]."
# The sentence that replaces it: the number and the passage's own words,
# which code can then look for in the passage (citations.py).
QUOTE = (
    " After each fact, write the number of its passage and, in quotation"
    " marks, the exact words of that passage that state the fact, such as"
    ' [1] "words copied from passage 1".'
)
QUOTED_INSTRUCTION = INSTRUCTION.replace(CITE, QUOTE)
# The quotes first, then an answer made from them: the order Anthropic's
# guide to reducing hallucinations suggests for long documents (checked
# on 23 December 2026). The other rules are INSTRUCTION's.
QUOTES_FIRST = (
    "Answer the question from the passages below, in two parts. First"
    " write the line Quotes: and under it copy, word for word, each"
    " sentence of the passages that answers the question, one per line,"
    ' after the number of its passage, such as [1] "words copied from'
    ' passage 1". Then write the line Answer: and under it answer from'
    " those quotes only. After each fact, write the number of its passage,"
    " such as [1]."
    + INSTRUCTION.removeprefix(
        "Answer the question from the passages below." + CITE
    )
)
# Quotes take room: two short sentences and their quotes fit in this.
QUOTE_TOKENS = 300


def numbered_passages(passages: list[Passage], dated: bool = True) -> str:
    """Each passage with its number, file, title and date (none when
    dated is False), then its heading and text."""
    parts = []
    for number, passage in enumerate(passages, start=1):
        meta = passage.meta
        where = f"{passage.source}, {meta.title}"
        if dated:
            where += f", {meta.date or 'no date'}"
        parts.append(f"[{number}] {where}\n{passage.heading}\n{passage.text}")
    return "\n\n".join(parts)


def build_prompt(
    question: str, passages: list[Passage], instruction: str = INSTRUCTION
) -> str:
    """The instruction, the numbered passages, then the question."""
    return (
        f"{instruction}\n\n{numbered_passages(passages)}"
        f"\n\nQuestion: {question}"
    )


def ask_model(
    client: Anthropic, prompt: str, max_tokens: int, system: str = ""
) -> str:
    """Send one prompt to Claude, with a system prompt when one is given,
    and return its reply's text."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system or omit,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = ""
    for block in response.content:
        if block.type == "text":  # the model may think first
            answer += block.text
    return answer


def generate(
    client: Anthropic,
    question: str,
    passages: list[Passage],
    instruction: str = INSTRUCTION,
) -> str:
    """Send the prompt to the model and return its answer's text."""
    prompt = build_prompt(question, passages, instruction)
    return ask_model(client, prompt, 1000)


def generate_local(
    generator: Generator,
    question: str,
    passages: list[Passage],
    instruction: str = INSTRUCTION,
) -> str:
    """The local model's answer to the same prompt generate sends; quotes
    get the room they take."""
    tokens = LOCAL_TOKENS if instruction == INSTRUCTION else QUOTE_TOKENS
    prompt = build_prompt(question, passages, instruction)
    return reply(generator, prompt, tokens)


def stream_local(
    generator: Generator,
    question: str,
    passages: list[Passage],
    put: Callable[[str], None],
    stop: threading.Event,
) -> None:
    """generate_local's answer, piece by piece: put gets each piece as the
    model writes it, until the answer ends or stop is set."""
    prompt = build_prompt(question, passages)
    stream_reply(generator, prompt, LOCAL_TOKENS, put, stop)


def cited_sources(answer: str, passages: list[Passage]) -> list[str]:
    """The files of the passages the answer cites, in passage order."""
    sources: list[str] = []
    for number, passage in enumerate(passages, start=1):
        if f"[{number}]" in answer and passage.source not in sources:
            sources.append(passage.source)
    return sources
