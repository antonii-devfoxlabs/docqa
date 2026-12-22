"""Retrieval as a tool. The model gets DocQA's search as a tool it may
call, as in Level 1's tool loop: it decides whether to search, what to
search for, and when it has found enough to answer. DocQA runs each search
the model asks for, the way --rerank searches, and sends the first passages
back as the tool's result."""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from anthropic import Anthropic
from anthropic.types import (
    MessageParam,
    ToolChoiceParam,
    ToolParam,
    ToolResultBlockParam,
)

from docqa.context import Generator
from docqa.decompose import SPLITTER, Search, load_splitter, take_turns
from docqa.evaluate import FOUND_TOP
from docqa.generate import MODEL
from docqa.ingest import Passage
from docqa.vectors import text_key

# The model that decides on this computer: Qwen3 1.7B, the model that
# split questions in decompose.py. No key, no cost per call.
CHOOSER = SPLITTER

# Saved with the replies. Raise it when SYSTEM, RULES or SEARCH_TOOL
# changes: replies written for the older text are then written again.
VERSION = 2

SYSTEM = (
    "You answer customers' questions on the help pages of an online shop"
    " that sells handmade mugs, teapots and lamp shades."
)

# The grounding rules of generate.py's INSTRUCTION, after the passages of
# every search result. In SYSTEM, the same rules made Qwen3 1.7B write
# "I don't know" for 23 of the 49 questions the passages answer; after
# the passages, for 7. A result has no dates, so the rule on dates is
# left out.
RULES = (
    "Answer the question from these passages. After each fact, write the"
    " number of its passage, such as [1]. If the passages do not answer"
    " the question, write exactly: I don't know. Answer in one or two"
    " short sentences."
)

SEARCH_TOOL: ToolParam = {
    "name": "search",
    "description": (
        "Search the shop's help pages: policies, delivery, orders, gift"
        " cards, products and their care. Returns the three passages that"
        " match the query best, each with its file and heading. Call it"
        " before you answer any question about the shop. Do not call it"
        " for greetings, thanks or questions that are not about the shop."
        " If the passages do not answer every part of the question, call"
        " it again with a query for the missing part."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "What to search for, in a few words or one short"
                    " question."
                ),
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

# The most searches one question may run. The call after the last search
# offers no tool, so the model answers with what it has.
MOST_SEARCHES = 3

# Room for a tool request, or for a short answer.
REPLY_TOKENS = 200

# How the loop starts. auto: the model decides from the first call whether
# to search. forced: the first call must ask for a search, and the model
# writes the query. first: DocQA searches the customer's own words before
# the first call, as --rerank does. After the first call, the model always
# decides whether to search again.
STARTS = ("auto", "forced", "first")

# A request that forced the call starts with these words: on this
# computer, the reply is started with them and Qwen3 writes the rest.
FORCED = '<tool_call>\n{"name": "search", "arguments": {"query": "'


def as_function(tool: Mapping[str, object]) -> dict[str, object]:
    """The same tool in the shape Qwen3's chat template reads, and OpenAI's
    Chat Completions API and servers such as vLLM take: a function with
    its parameters."""
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
        },
    }


def search_result(
    found: list[tuple[int, float]], passages: list[Passage]
) -> str:
    """The tool's result: the first FOUND_TOP passages, numbered, each with
    its file and heading, as ask shows them, or a sentence saying that
    nothing was found; then RULES."""
    parts = []
    for place, (number, _) in enumerate(found[:FOUND_TOP], start=1):
        passage = passages[number - 1]
        parts.append(
            f"[{place}] {passage.source}, {passage.heading}\n{passage.text}"
        )
    passages_found = "\n\n".join(parts) or "No passage matches this query."
    return f"{passages_found}\n\n{RULES}"


# Qwen3 writes a tool request as JSON between these two tags.
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def requested_queries(text: str) -> list[str]:
    """The query of every search request in a reply of Qwen3's, in order.
    A request that is not valid JSON, names another tool or has no query
    text is skipped: DocQA runs only what it can check."""
    queries = []
    for body in CALL.findall(text):
        try:
            request = json.loads(body)
        except json.JSONDecodeError:
            continue
        if not isinstance(request, dict) or request.get("name") != "search":
            continue
        arguments = request.get("arguments")
        query = arguments.get("query") if isinstance(arguments, dict) else ""
        if isinstance(query, str) and query.strip():
            queries.append(" ".join(query.split()))
    return queries


@dataclass
class Searched:
    """What one question did: every query searched, in order, the lists'
    passages taking turns, the passages sent to the model, and its
    answer."""

    queries: list[str] = field(default_factory=list)
    found: list[tuple[int, float]] = field(default_factory=list)
    read: list[int] = field(default_factory=list)
    answer: str = ""

    def add(self, query: str, found: list[tuple[int, float]]) -> None:
        """Keep one search: its query, and the passages its result sent
        to the model, each once."""
        self.queries.append(query)
        for number, _ in found[:FOUND_TOP]:
            if number not in self.read:
                self.read.append(number)


# One reply of the model to a conversation: the messages so far and what
# it may do, named as Anthropic's tool_choice names it (auto: decide;
# tool: must call the search; none: no tool, answer), its text.
Reply = Callable[[list[dict[str, object]], str], str]


def tool_search(
    question: str,
    reply: Reply,
    search: Search,
    passages: list[Passage],
    start: str = "auto",
) -> Searched:
    """The tool loop for one question, with a model whose replies are text
    (Qwen3 on this computer): call the model with the search tool, run
    every search it asks for and send the passages back, until it answers
    or MOST_SEARCHES ran. With start "forced", the first call must ask
    for a search. With start "first", DocQA searches the customer's words
    before the first call, as if the model had asked."""
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    searched = Searched()
    lists: list[list[tuple[int, float]]] = []

    def run(queries: list[str]) -> None:
        requests = [
            {
                "type": "function",
                "function": {"name": "search", "arguments": {"query": query}},
            }
            for query in queries
        ]
        messages.append(
            {"role": "assistant", "content": "", "tool_calls": requests}
        )
        for query in queries:
            found = search(query)
            searched.add(query, found)
            lists.append(found)
            messages.append(
                {"role": "tool", "content": search_result(found, passages)}
            )

    if start == "first":
        run([question])
    choice = "tool" if start == "forced" else "auto"
    while True:
        if len(searched.queries) >= MOST_SEARCHES:
            choice = "none"
        text = reply(messages, choice)
        queries = requested_queries(text) if choice != "none" else []
        if not queries:
            # No request, or no more allowed: the reply is the answer.
            searched.answer = CALL.sub("", text).strip()
            break
        run(queries[: MOST_SEARCHES - len(searched.queries)])
        choice = "auto"
    searched.found = take_turns(lists)
    return searched


def write_reply(
    generator: Generator, messages: list[dict[str, object]], choice: str
) -> str:
    """Qwen3's reply to the conversation, without thinking. Greedy
    decoding: on one computer, the same conversation always gets the same
    reply. The tags around a tool request are kept. choice is auto, tool
    or none, as in tool_choice; Qwen3 has no such setting, so tool starts
    the reply with FORCED, and none leaves the tool out of the chat
    template."""
    tokenizer, model = generator
    text = tokenizer.apply_chat_template(
        messages,  # type: ignore[arg-type]
        tools=[as_function(SEARCH_TOOL)] if choice != "none" else None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    start = FORCED if choice == "tool" else ""
    text = str(text) + start
    tokens = tokenizer(text, return_tensors="pt").to(
        model.device  # type: ignore[attr-defined]
    )
    output = model.generate(
        **tokens,
        max_new_tokens=REPLY_TOKENS,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
    )
    prompt_length = tokens["input_ids"].shape[1]
    [written] = tokenizer.batch_decode(output[:, prompt_length:])
    # Imported here, so the tests, which load no model, never load it.
    import torch

    # The chip's graphics part keeps freed memory for later; beside E5
    # and the reranker, that pushed a 16 GB laptop into swap.
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    for end in ("<|im_end|>", "<|endoftext|>"):
        written = str(written).replace(end, "")
    return (start + str(written)).strip()


def replies_path(folder: Path, generator_name: str) -> Path:
    """One file of the model's replies per model, beside the store."""
    name = generator_name.replace("/", "--")
    return folder / ".docqa" / "tool" / f"{name}.json"


class Chooser:
    """Qwen3's replies to conversations, saved in a file beside the store,
    so the eval never sends the same conversation twice. The model is
    loaded the first time a conversation has no saved reply."""

    def __init__(self, folder: Path, generator_name: str = CHOOSER):
        self.path = replies_path(folder, generator_name)
        self.generator_name = generator_name
        self.made_by: dict[str, str | int] = {
            "version": VERSION,
            "generator": generator_name,
        }
        self.saved: dict[str, str] = {}
        if self.path.is_file():
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            if stored["made_by"] == self.made_by:
                self.saved = stored["replies"]
        self.generator: Generator | None = None
        self.written = 0

    def reply(self, messages: list[dict[str, object]], choice: str) -> str:
        """The saved reply to the conversation, or a new one, written now."""
        key = text_key(json.dumps([messages, choice], sort_keys=True))
        if key not in self.saved:
            if self.generator is None:
                self.generator = load_splitter(self.generator_name)
            self.saved[key] = write_reply(self.generator, messages, choice)
            self.written += 1
        return self.saved[key]

    def save(self) -> None:
        """Write the replies to the file, if any is new."""
        if not self.written:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"made_by": self.made_by, "replies": self.saved}, indent=1
        )
        partial = self.path.with_name(self.path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(self.path)


def claude_search(
    client: Anthropic,
    question: str,
    search: Search,
    passages: list[Passage],
    start: str = "auto",
    max_tokens: int = 1000,
) -> Searched:
    """The same tool loop with Claude, through Anthropic's SDK: the search
    tool in tools, every tool_use block run and answered with a
    tool_result, and the call after the last search sent with tool_choice
    none, so Claude answers with what it has. With start "forced", the
    first call is sent with tool_choice tool, naming the search."""
    messages: list[MessageParam] = [{"role": "user", "content": question}]
    searched = Searched()
    lists: list[list[tuple[int, float]]] = []
    if start == "first":
        # As if Claude had asked for the customer's words: a request and
        # its result, so the conversation reads as a tool loop.
        found = search(question)
        searched.add(question, found)
        lists.append(found)
        messages += [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_docqa_first",
                        "name": "search",
                        "input": {"query": question},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_docqa_first",
                        "content": search_result(found, passages),
                    }
                ],
            },
        ]
    while True:
        choice: ToolChoiceParam = {"type": "auto"}
        if start == "forced" and len(messages) == 1:
            choice = {"type": "tool", "name": "search"}
        elif len(searched.queries) >= MOST_SEARCHES:
            choice = {"type": "none"}
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=SYSTEM,
            tools=[SEARCH_TOOL],
            tool_choice=choice,
            messages=messages,
        )
        requests = [
            block
            for block in response.content
            if block.type == "tool_use" and block.name == "search"
        ]
        if response.stop_reason != "tool_use" or not requests:
            searched.answer = "".join(
                block.text
                for block in response.content
                if block.type == "text"
            ).strip()
            break
        results: list[ToolResultBlockParam] = []
        for block in requests:
            query = str(dict(block.input).get("query", "")).strip()
            allowed = len(searched.queries) < MOST_SEARCHES and query
            if allowed:
                found = search(query)
                searched.add(query, found)
                lists.append(found)
                content = search_result(found, passages)
            else:
                content = (
                    "Not searched: the search limit is reached or the"
                    " query is empty. Answer with the passages you have."
                )
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": content,
                    "is_error": not allowed,
                }
            )
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": results})
    searched.found = take_turns(lists)
    return searched
