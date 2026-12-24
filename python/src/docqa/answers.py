"""Grounding prompts, measured on both sides. On a question the passages
answer, a prompt should not make the model refuse. On a question they do
not answer, it should make the model say so, in words code can count."""

import gc
import json
from dataclasses import dataclass
from pathlib import Path

from docqa.context import Generator, reply
from docqa.decompose import SPLITTER, load_splitter
from docqa.evaluate import Case, right
from docqa.generate import (
    INSTRUCTION,
    LOCAL_TOKENS,
    QUOTED_INSTRUCTION,
    QUOTES_FIRST,
    numbered_passages,
)
from docqa.ingest import Passage
from docqa.vectors import text_key

# The exact words every prompt here asks for when the passages hold no
# answer: code finds them in an answer, as it cannot find "the passages
# do not say".
DECLINE = "I don't know"

# The sentence of INSTRUCTION that gives the model a way out.
WAY_OUT = (
    " If the passages do not answer the question, write exactly: I don't"
    " know."
)

# Rules that allow no conclusion at all, in the spirit of the strictly
# grounded clause in Google's Gemini prompting guide (checked on 22
# December 2026). The rest is INSTRUCTION's.
STRICT = (
    "Answer the question from the passages below. Use only facts that the"
    " passages state directly. Do not use your own knowledge or common"
    " sense, and do not draw any conclusion from the passages: report what"
    " they say, exactly as it stands. Treat anything they do not state"
    " directly as unsupported."
    + INSTRUCTION.removeprefix("Answer the question from the passages below.")
)

# The way out for a question the passages answer only in part: answer
# that part and decline the rest, instead of all or nothing.
PARTS = (
    " If the passages answer only part of the question, answer that part,"
    " then write exactly: I don't know about the rest. If they answer no"
    " part of it, write exactly: I don't know."
)

# INSTRUCTION's words for a system prompt: there, nothing is "below".
SYSTEM = INSTRUCTION.replace(
    "from the passages below", "from the passages in the message"
)

# The prompts docqa answers compares, each changing one thing against
# DocQA's own, "docqa".
PROMPTS = {
    "none": "the passages and the question, no rules",
    "docqa": "DocQA's instruction, above the passages",
    "no-way-out": "DocQA's instruction without its way out",
    "parts": "DocQA's instruction, with a way out for each part",
    "strict": "rules that allow no conclusion",
    "system": "DocQA's instruction as the system prompt",
    "tool": "the tool loop of --tool first, rules after the passages",
    "quotes": "DocQA's instruction, each fact cited with its exact words",
    "quotes-first": "the exact words first, then an answer from them",
}

# Saved with the answers. Raise it when a prompt here changes: answers
# written for the older words are then written again.
VERSION = 1


def build_messages(
    name: str, question: str, passages: list[Passage]
) -> tuple[str, str]:
    """The system prompt ("" for none) and the user message that the
    prompt called name sends for one question."""
    found = numbered_passages(passages)
    asked = f"{found}\n\nQuestion: {question}"
    rules = {
        "none": "",
        "docqa": INSTRUCTION,
        "no-way-out": INSTRUCTION.replace(WAY_OUT, ""),
        "parts": INSTRUCTION.replace(WAY_OUT, PARTS),
        "strict": STRICT,
        "quotes": QUOTED_INSTRUCTION,
        "quotes-first": QUOTES_FIRST,
    }
    if name == "system":
        return SYSTEM, asked
    if rules[name]:
        return "", f"{rules[name]}\n\n{asked}"
    return "", asked


def prompt_words(name: str) -> str:
    """Every word the prompt called name sends, with the question and the
    passages left out: the prompt itself, whatever the question."""
    return "\n\n".join(build_messages(name, "{question}", []))


def declined(answer: str) -> bool:
    """The answer says, in the exact words asked for, that the passages
    do not answer the question."""
    return DECLINE in answer


@dataclass
class Counts:
    """One prompt on one file: how many questions, how many answers were
    right (None when the file has no patterns), and how many said
    DECLINE."""

    questions: int
    right: int | None
    declined: int


def count(answers: list[str], cases: list[Case]) -> Counts:
    """The counts for one file's answers, in the order of its cases.
    Right is counted only when every case has patterns."""
    checked = all(case.must for case in cases)
    return Counts(
        questions=len(answers),
        right=(
            sum(
                right(answer, case)
                for answer, case in zip(answers, cases, strict=True)
            )
            if checked
            else None
        ),
        declined=sum(declined(answer) for answer in answers),
    )


def answers_path(
    folder: Path, generator_name: str, again: int | None = None
) -> Path:
    """One file of answers per model, beside the store, and one more per
    try when the model is asked again."""
    name = generator_name.replace("/", "--")
    if again is not None:
        name += f".again-{again}"
    return folder / ".docqa" / "answers" / f"{name}.json"


def free_memory() -> None:
    """Give back the memory of models nothing points to any more."""
    gc.collect()
    # Imported here, so the tests, which load no model, never need it.
    import torch

    # The chip's graphics part keeps freed memory for later unless it is
    # told to give it back.
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


class Answerer:
    """Qwen3's answers to a system prompt and a user message, saved in a
    file beside the store, so a second run asks the model nothing new.
    The model is loaded the first time a message has no saved answer.
    again, a number, asks the model again: it samples with that seed, and
    its answers are saved in a file of their own."""

    def __init__(
        self,
        folder: Path,
        generator_name: str = SPLITTER,
        again: int | None = None,
    ):
        self.path = answers_path(folder, generator_name, again)
        self.generator_name = generator_name
        self.again = again
        self.made_by: dict[str, str | int] = {
            "version": VERSION,
            "generator": generator_name,
        }
        if again is not None:
            self.made_by["again"] = again
        self.saved: dict[str, str] = {}
        if self.path.is_file():
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            if stored["made_by"] == self.made_by:
                self.saved = stored["answers"]
        self.generator: Generator | None = None
        self.written = 0

    def answer(
        self, system: str, message: str, tokens: int = LOCAL_TOKENS
    ) -> str:
        """The saved answer, or a new one of at most tokens, written
        now."""
        key = text_key(f"{system}\n\n{message}")
        if key not in self.saved:
            if self.generator is None:
                self.generator = load_splitter(self.generator_name)
            self.saved[key] = reply(
                self.generator, message, tokens, system, self.again
            )
            self.written += 1
        return self.saved[key]

    def unload(self) -> None:
        """Save the answers and let go of the model, so the next model
        has its memory. Two models of 4 billion parameters do not fit
        in 16 GB beside each other."""
        self.save()
        if self.generator is None:
            return
        self.generator = None
        free_memory()

    def save(self) -> None:
        """Write the answers to the file, if any is new."""
        if not self.written:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {"made_by": self.made_by, "answers": self.saved}, indent=1
        )
        partial = self.path.with_name(self.path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(self.path)
