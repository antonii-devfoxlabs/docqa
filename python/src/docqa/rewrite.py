"""Change a question before the search, with a small open-weight model:
rewrite it as one clearer question, ask it several ways (multi-query), or
write a hypothetical answer to it. The search looks for what the model
wrote; the reranker still reads the customer's own question."""

import json
from pathlib import Path

from docqa.context import Generator, load_generator, reply
from docqa.generate import LOCAL_MODEL
from docqa.vectors import text_key

# The model that writes: Qwen3 1.7B, the open-weight model DocQA already
# runs for answers. No key, no cost per call.
REWRITER = LOCAL_MODEL

# Saved with the texts. Raise it when an instruction changes: texts
# written by older instructions are then written again.
VERSION = 1

INSTRUCTIONS = {
    "rewrite": (
        "Rewrite this customer question for a search over an online shop's"
        " help pages: one clear, complete question that says what it is"
        " about. If a word such as 'it' points to nothing, write what it"
        " most likely means. Answer with the rewritten question only."
    ),
    "multi-query": (
        "Write three different versions of this customer question for a"
        " search over an online shop's help pages, each in other words, as"
        " another customer might ask it. Write one question per line, and"
        " nothing else."
    ),
    "hypothetical": (
        "Write a short passage, two or three sentences, from an online"
        " shop's help pages that answers this customer question. State the"
        " facts plainly, as the shop would. If you do not know them, make"
        " them up: the passage is only used to find the real one. Answer"
        " with the passage only."
    ),
}

# The kinds of change, as docqa search --change and docqa compare name them.
CHANGES = tuple(INSTRUCTIONS)

# Room for what each instruction asks for: one question, three questions,
# a passage of three sentences.
TOKENS = {"rewrite": 60, "multi-query": 120, "hypothetical": 150}

# Multi-query searches the question itself and at most this many versions.
VERSIONS = 3


def build_prompt(kind: str, question: str) -> str:
    """The instruction for this kind of change, then the question."""
    return f"{INSTRUCTIONS[kind]}\n\nQuestion: {question}"


def versions(text: str) -> list[str]:
    """The questions in a multi-query answer, one per line, at most
    VERSIONS. Empty lines are skipped, and so is a number such as "1." or
    a dash the model may put in front of a question."""
    found = []
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if parts and is_marker(parts[0]):
            line = parts[1] if len(parts) > 1 else ""
        line = line.strip()
        if line:
            found.append(line)
    return found[:VERSIONS]


def is_marker(word: str) -> bool:
    """Whether word is what a list puts in front of an item: a dash, or a
    number followed by a full stop or a bracket, such as "1." or "2)". A
    bare number is a question's own first word, as in "60 watt bulbs?"."""
    if word == "-":
        return True
    return len(word) > 1 and word[-1] in ".)" and word[:-1].isdigit()


def search_texts(
    kind: str, question: str, written: str
) -> tuple[list[str], bool]:
    """What to search for, and whether to embed it as a passage.

    rewrite: the rewritten question. multi-query: the question itself and
    each version, one search each, merged by place. hypothetical: the
    model's answer, embedded as a passage, so that it is compared with
    passages as a passage would be.
    """
    if kind == "rewrite":
        return [written], False
    if kind == "multi-query":
        return [question, *versions(written)], False
    return [written], True


def load_rewriter(name: str = REWRITER, dtype: str = "float32") -> Generator:
    """The writing model and its tokenizer, each weight in dtype. On a Mac
    with an Apple chip it runs on the chip's graphics part, several times
    faster than on the processor alone."""
    # Imported here, so the tests, which write nothing, never load it.
    import torch

    tokenizer, model = load_generator(name, dtype)
    if torch.backends.mps.is_available():
        model.to("mps")  # type: ignore[attr-defined]
    return tokenizer, model


def write(generator: Generator, kind: str, question: str) -> str:
    """What the model writes for one question. Greedy decoding: on one
    computer, the same question always gets the same text."""
    return reply(generator, build_prompt(kind, question), TOKENS[kind])


def written_path(folder: Path, kind: str, generator_name: str) -> Path:
    """One file of texts per kind of change and writing model."""
    name = generator_name.replace("/", "--")
    return folder / ".docqa" / "rewrites" / f"{kind}.{name}.json"


def written_texts(
    folder: Path,
    kind: str,
    questions: list[str],
    generator_name: str = REWRITER,
) -> tuple[list[str], int]:
    """What the model wrote for each question, in order, and how many it
    had to write. Texts saved by an earlier run are used again: a model
    call costs seconds, and the eval asks the same questions every run."""
    path = written_path(folder, kind, generator_name)
    made_by: dict[str, str | int] = {
        "version": VERSION,
        "generator": generator_name,
    }
    saved: dict[str, str] = {}
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["made_by"] == made_by:
            saved = stored["texts"]
    keys = [text_key(build_prompt(kind, question)) for question in questions]
    generator = None
    count = 0
    for key, question in zip(keys, questions, strict=True):
        if key not in saved:
            if generator is None:
                generator = load_rewriter(generator_name)
            saved[key] = write(generator, kind, question)
            count += 1
    if count:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"made_by": made_by, "texts": saved}, indent=1)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    return [saved[key] for key in keys], count
