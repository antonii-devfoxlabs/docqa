"""Fine-tune a small open model on facts from the documents, and ask it
before, during and after: which part of an answer did training change?

Every training answer has two parts. Its shape is always the same: one
short sentence, then the file it comes from. Its fact is different every
time. The model is asked three kinds of question that were not in the
training: a trained fact in new words, a fact it was never taught, and a
fact whose document has changed since. Nothing is saved: the trained
weights are gone when the command ends."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from docqa.context import Generator, chat_text
from docqa.ingest import Passage

if TYPE_CHECKING:
    from transformers import GenerationMixin, PreTrainedModel

# Models small enough to train on a laptop, from three makers. docqa teach
# trains the first one when no other is named.
PUPILS = (
    "Qwen/Qwen3-0.6B",
    "ibm-granite/granite-4.0-350m",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
)
# The size of one step of the training, and the examples it looks at.
RATE = 1e-4
BATCH = 4
# A short answer and a file name fit in this.
ANSWER_TOKENS = 40
# How many questions are answered side by side.
ASK_BATCH = 8
SEED = 0

# The end every training answer has: the file the fact comes from.
SHAPE = re.compile(r"[^\n]+ \(Source: ([\w-]+\.(?:md|html))\)")

# The same shape, asked for in a prompt instead of taught: an instruction,
# then three questions about another shop with the answers it wants.
INSTRUCTION = (
    "Answer in one short sentence on one line. End the line with the name"
    " of the file the answer comes from."
)
# Each example: the file, its words, the question and the short answer.
EXAMPLES = (
    (
        "opening-days.md",
        "The bakery opens at 7:30.",
        "When does the bakery open?",
        "At 7:30.",
    ),
    (
        "bread.md",
        "A loaf of rye bread costs 4 euros.",
        "What does a loaf of rye bread cost?",
        "4 euros.",
    ),
    (
        "cakes.html",
        "Order a cake two days ahead.",
        "How early must I order a cake?",
        "Two days ahead.",
    ),
)


@dataclass(frozen=True)
class Change:
    """A later version of a document: the words it replaces, the words it
    has now, and what an answer must then say."""

    old: str
    new: str
    must: str


@dataclass(frozen=True)
class Fact:
    """One fact of the documents. questions are the wordings used in
    training (none for a fact that is never taught), asked is the wording
    of the test, and must is what a right answer says."""

    asked: str
    source: str
    heading: str
    must: str
    questions: tuple[str, ...] = ()
    answer: str = ""
    change: Change | None = None


def load_facts(path: Path) -> tuple[list[Fact], list[Fact]]:
    """The facts to teach and the facts to leave out."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    trained = [
        Fact(
            asked=item["asked"],
            source=item["source"],
            heading=item["heading"],
            must=item["must"],
            questions=tuple(item["questions"]),
            answer=item["answer"],
            change=Change(**item["change"]) if "change" in item else None,
        )
        for item in stored["trained"]
    ]
    untrained = [Fact(**item) for item in stored["untrained"]]
    return trained, untrained


def training_pairs(
    facts: list[Fact],
    passages: list[Passage] | None = None,
    found: dict[str, list[Passage]] | None = None,
) -> list[tuple[str, str]]:
    """Every training question with its answer in the one shape. With
    passages, each question brings the passage that answers it; with
    found, the passages a search found for it, the right one always among
    them: a model trained to answer from a text that does not say it would
    learn to make answers up."""
    pairs = []
    for fact in facts:
        for question in fact.questions:
            prompt = question
            if passages:
                own = passage_of(fact, passages)
                read = with_own(found[question], own) if found else [own]
                prompt = with_passages(question, read)
            pairs.append((prompt, f"{fact.answer} (Source: {fact.source})"))
    return pairs


def with_own(found: list[Passage], own: Passage) -> list[Passage]:
    """The passages a search found, with the right one in the last place
    when the search missed it."""
    return found if own in found else [*found[:-1], own]


def in_shape(answer: str) -> bool:
    """Whether an answer is one line that ends with a file name."""
    return SHAPE.fullmatch(answer.strip()) is not None


def says(answer: str, must: str) -> bool:
    """Whether an answer holds what it must say. The file name at its end
    does not count."""
    text = " ".join(answer.partition("(Source:")[0].split())
    return re.search(must, text, re.IGNORECASE) is not None


def passage_of(fact: Fact, passages: list[Passage]) -> Passage:
    """The passage that states the fact."""
    for passage in passages:
        if passage.source == fact.source and passage.heading.endswith(
            fact.heading
        ):
            return passage
    raise ValueError(f"no passage {fact.source}: {fact.heading}")


def changed(passage: Passage, change: Change) -> Passage:
    """The passage after its document changed."""
    if change.old not in passage.text:
        raise ValueError(f"{passage.source} does not say {change.old!r}")
    return replace(passage, text=passage.text.replace(change.old, change.new))


def with_text(question: str, source: str, text: str) -> str:
    """A question after the text that answers it and the text's file."""
    return (
        f"From {source}:\n{text}\n\n"
        f"Answer from this text only.\n\nQuestion: {question}"
    )


def with_passages(question: str, passages: list[Passage]) -> str:
    """A question after the passages a search found for it, the best one
    first, each under the name of its file."""
    if len(passages) == 1:
        [passage] = passages
        text = f"{passage.heading}\n{passage.text}"
        return with_text(question, passage.source, text)
    texts = "\n\n".join(
        f"From {passage.source}:\n{passage.heading}\n{passage.text}"
        for passage in passages
    )
    return f"{texts}\n\nAnswer from these texts only.\n\nQuestion: {question}"


def open_layers(model: GenerationMixin, layers: int) -> tuple[int, int]:
    """Let training change the last layers of a model and nothing else,
    and return how many weights that is, and how many there are."""
    network = cast("PreTrainedModel", model)
    total = 0
    for parameter in network.parameters():
        parameter.requires_grad = False
        total += parameter.numel()
    count = 0
    # The layers sit in model.model.layers in every family DocQA trains.
    stack = cast(Any, network).model.layers
    for layer in stack[len(stack) - layers :]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
            count += parameter.numel()
    return count, total


def example_tokens(
    generator: Generator, question: str, answer: str
) -> tuple[list[int], int]:
    """One example in the model's chat format, and how many of its tokens
    are the question: training corrects the model on the answer only."""
    tokenizer, _ = generator
    asked = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    start = tokenizer(str(asked), add_special_tokens=False)["input_ids"]
    end = tokenizer(
        f"{answer}{tokenizer.eos_token}", add_special_tokens=False
    )["input_ids"]
    return [*start, *end], len(start)


def train(
    generator: Generator,
    pairs: list[tuple[str, str]],
    rounds: int,
) -> Iterator[float]:
    """Train the open layers on the pairs, and give the mean loss after
    each round, so the caller can ask the model in between."""
    import torch

    model = cast("PreTrainedModel", generator[1])
    optimiser = torch.optim.AdamW(
        [weight for weight in model.parameters() if weight.requires_grad],
        lr=RATE,
    )
    examples = [example_tokens(generator, *pair) for pair in pairs]
    order = random.Random(SEED)
    for _ in range(rounds):
        order.shuffle(examples)
        total = 0.0
        for start in range(0, len(examples), BATCH):
            batch = examples[start : start + BATCH]
            for tokens, asked in batch:
                read = torch.tensor([tokens])
                target = read.clone()
                target[0, :asked] = -100
                loss = model(input_ids=read, labels=target).loss
                (loss / len(batch)).backward()
                total += loss.item()
            optimiser.step()
            optimiser.zero_grad()
        yield total / len(examples)


def shape_prompt(read: bool) -> list[dict[str, str]]:
    """The messages that ask for the shape: the instruction and the three
    examples, each with its passage when read is set, as the question that
    follows has one."""
    messages = [{"role": "system", "content": INSTRUCTION}]
    for source, text, question, short in EXAMPLES:
        prompt = with_text(question, source, text) if read else question
        shaped = f"{short} (Source: {source})"
        messages.append({"role": "user", "content": prompt})
        messages.append({"role": "assistant", "content": shaped})
    return messages


def answers(
    generator: Generator,
    prompts: list[str],
    before: list[dict[str, str]] | None = None,
) -> list[str]:
    """The model's answers to several prompts, written side by side, which
    is several times faster than one after another. before is what each
    chat starts with: nothing, or the messages of shape_prompt."""
    tokenizer, model = generator
    texts = []
    for prompt in prompts:
        messages = [*(before or []), {"role": "user", "content": prompt}]
        texts.append(chat_text(generator, messages))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Shorter prompts are filled up on the left, so every answer starts
    # right after its own prompt.
    tokens = tokenizer(
        texts, return_tensors="pt", padding=True, padding_side="left"
    )
    output = model.generate(
        **tokens,
        max_new_tokens=ANSWER_TOKENS,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
    )
    start = tokens["input_ids"].shape[1]
    written = tokenizer.batch_decode(
        output[:, start:], skip_special_tokens=True
    )
    return [text.strip() for text in written]


@dataclass(frozen=True)
class Marks:
    """How one group of answers did: how many there are, how many have the
    shape, how many are right, and the answers themselves."""

    asked: int
    shape: int
    right: int
    answers: tuple[str, ...]


def mark(
    generator: Generator,
    prompts: list[str],
    musts: list[str],
    before: list[dict[str, str]] | None = None,
) -> Marks:
    """Ask every prompt and count what is in the shape and what is right."""
    written: list[str] = []
    for start in range(0, len(prompts), ASK_BATCH):
        group = prompts[start : start + ASK_BATCH]
        written += answers(generator, group, before)
    return Marks(
        asked=len(written),
        shape=sum(in_shape(text) for text in written),
        right=sum(
            says(text, must)
            for text, must in zip(written, musts, strict=True)
        ),
        answers=tuple(written),
    )
