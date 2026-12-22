"""Questions that need several passages. Decomposition: a small open-weight
model splits the question into the smaller questions it holds, before any
search, and each is searched on its own. Multi-step retrieval: search,
let the model read what was found, and search again for the part still
missing. Either way, each search keeps its own list, and the lists take
turns to fill the passages the model reads."""

import json
from collections.abc import Callable
from pathlib import Path

from docqa.context import Generator, load_generator, reply
from docqa.evaluate import FOUND_TOP
from docqa.generate import LOCAL_MODEL
from docqa.ingest import Passage
from docqa.rewrite import is_marker
from docqa.vectors import text_key

# The model that splits and reads: Qwen3 1.7B, the model that rewrote
# questions in rewrite.py. No key, no cost per call.
SPLITTER = LOCAL_MODEL

# Saved with the texts. Raise it when an instruction changes: texts
# written by older instructions are then written again.
VERSION = 1

SPLIT = (
    "A customer asked the question below on the help pages of an online"
    " shop that sells handmade mugs, teapots and lamp shades. A search"
    " finds one passage for each thing it asks. If the question asks about"
    " more than one thing, split it into the smaller questions it holds,"
    " one per line, each complete on its own: name the product or the"
    " topic instead of writing 'it'. If it asks about one thing only,"
    " write the question back unchanged. Write the questions only."
)

NEXT = (
    "A customer asked the question below, and a search of an online"
    " shop's help pages found the passages under it. Write one short"
    " search question for the part of the question these passages answer"
    " least, naming what it is about. Write the question only."
)

# Qwen3 1.7B sometimes starts its search with this label, copied from
# the prompt.
LABEL = "question:"

# Room for three short questions; one question.
SPLIT_TOKENS = 120
NEXT_TOKENS = 60

# A question is split into at most this many searches.
MOST = 3
# Multi-step retrieval searches this many times: the question, then the
# search the model asks for after reading what the first one found.
STEPS = 2


def split_prompt(question: str) -> str:
    """The instruction to split, then the question."""
    return f"{SPLIT}\n\nQuestion: {question}"


def smaller_questions(text: str, question: str) -> list[str]:
    """The questions in the model's split, at most MOST. Each line holds
    one, or several that each end with "?"; empty lines and a list's
    number or dash are skipped. No question at all leaves the customer's
    own."""
    found: list[str] = []
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if parts and is_marker(parts[0]):
            line = parts[1] if len(parts) > 1 else ""
        # The model sometimes writes two questions on one line.
        for piece in line.replace("? ", "?\n").splitlines():
            piece = piece.strip()
            if piece and piece not in found:
                found.append(piece)
    return found[:MOST] or [question]


def next_prompt(question: str, found: list[Passage]) -> str:
    """The instruction to read, the question, then the numbered passages
    found so far: each with its file and heading, as ask shows them."""
    parts = [NEXT, f"Question: {question}"]
    for number, passage in enumerate(found, start=1):
        where = f"{passage.source}, {passage.heading}"
        parts.append(f"[{number}] {where}\n{passage.text}")
    return "\n\n".join(parts)


def next_search(text: str) -> str:
    """The search the model asks for: the first line of its answer that is
    not empty, without the bold "Question:" label the model sometimes puts
    first, or "" when it wrote nothing."""
    for line in text.splitlines():
        line = line.replace("**", "").strip()
        if line.lower().startswith(LABEL):
            line = line[len(LABEL) :].strip()
        if line:
            return line
    return ""


def take_turns(
    lists: list[list[tuple[int, float]]],
) -> list[tuple[int, float]]:
    """One list from several, each list giving its best passage not yet
    taken in turn: first of the first list, first of the second, second of
    the first, and so on. Each result is (passage number, score), the
    score from the list whose turn took it first. Every search's best
    passage is near the top, whatever the scores of the others."""
    taken: list[tuple[int, float]] = []
    seen: set[int] = set()
    for place in range(max((len(found) for found in lists), default=0)):
        for found in lists:
            if place < len(found) and found[place][0] not in seen:
                taken.append(found[place])
                seen.add(found[place][0])
    return taken


# One search: a text in, the passages it finds out, best first, each
# (passage number, score).
Search = Callable[[str], list[tuple[int, float]]]


def written_path(folder: Path, generator_name: str) -> Path:
    """One file of the model's answers per model, beside the store."""
    name = generator_name.replace("/", "--")
    return folder / ".docqa" / "decompose" / f"{name}.json"


def load_splitter(name: str = SPLITTER) -> Generator:
    """The model that splits and reads, two bytes a weight (about 4 GB of
    memory instead of 8, beside the reranker), on the chip's graphics part
    when there is one."""
    # Imported here, so the tests, which write nothing, never load it.
    import torch

    tokenizer, model = load_generator(name, dtype="bfloat16")
    if torch.backends.mps.is_available():
        model.to("mps")  # type: ignore[attr-defined]
    return tokenizer, model


def write(generator: Generator, prompt: str, max_tokens: int) -> str:
    """The model's answer to one prompt. Greedy decoding: on one computer,
    the same prompt always gets the same answer."""
    return reply(generator, prompt, max_tokens)


class Writer:
    """The model's answers to prompts, saved in a file beside the store,
    so the eval never asks the same prompt twice. The model is loaded the
    first time a prompt has no saved answer."""

    def __init__(self, folder: Path, generator_name: str = SPLITTER):
        self.path = written_path(folder, generator_name)
        self.generator_name = generator_name
        self.made_by: dict[str, str | int] = {
            "version": VERSION,
            "generator": generator_name,
        }
        self.saved: dict[str, str] = {}
        if self.path.is_file():
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            if stored["made_by"] == self.made_by:
                self.saved = stored["texts"]
        self.generator: Generator | None = None
        self.written = 0

    def answer(self, prompt: str, max_tokens: int) -> str:
        """The saved answer to the prompt, or a new one, written now."""
        key = text_key(prompt)
        if key not in self.saved:
            if self.generator is None:
                self.generator = load_splitter(self.generator_name)
            self.saved[key] = write(self.generator, prompt, max_tokens)
            self.written += 1
        return self.saved[key]

    def split(self, question: str) -> list[str]:
        """The smaller questions the model splits the question into."""
        text = self.answer(split_prompt(question), SPLIT_TOKENS)
        return smaller_questions(text, question)

    def next(self, question: str, found: list[Passage]) -> str:
        """The next search the model asks for after reading found, or ""."""
        return next_search(
            self.answer(next_prompt(question, found), NEXT_TOKENS)
        )

    def save(self) -> None:
        """Write the answers to the file, if any is new."""
        if not self.written:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"made_by": self.made_by, "texts": self.saved}, indent=1
        )
        partial = self.path.with_name(self.path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(self.path)


def decomposed(
    writer: Writer, question: str, search: Search
) -> tuple[list[str], list[tuple[int, float]]]:
    """Decomposition: the smaller questions the model splits the question
    into, searched one by one, and their lists taking turns."""
    texts = writer.split(question)
    return texts, take_turns([search(text) for text in texts])


def multi_step(
    writer: Writer,
    question: str,
    search: Search,
    passages: list[Passage],
    steps: int = STEPS,
) -> tuple[list[str], list[tuple[int, float]]]:
    """Multi-step retrieval: search the question, let the model read the
    first FOUND_TOP passages the searches found, and search what it asks
    for next, until steps searches ran or it asks for one already made.
    Returns every text searched, and the lists taking turns."""
    texts = [question]
    lists = [search(question)]
    while len(texts) < steps:
        read = [
            passages[number - 1]
            for number, _ in take_turns(lists)[:FOUND_TOP]
        ]
        text = writer.next(question, read)
        if not text or text in texts:
            break
        texts.append(text)
        lists.append(search(text))
    return texts, take_turns(lists)
