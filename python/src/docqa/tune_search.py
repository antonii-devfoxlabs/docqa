"""Train the two models of search on DocQA's own questions. The embedding
model learns to put a question near the passage that answers it and far
from the other passages of the same batch. The reranker learns from pairs
of a question and a passage, each with the score it should have."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from docqa.pairs import Pair, also_right, second_look

if TYPE_CHECKING:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# What docqa tune-search and docqa tune-reranker train by default: DocQA's
# first embedding model, and the first of two small rerankers. That one reads
# English, the other one 14 languages.
SEARCH_MODEL = "ibm-granite/granite-embedding-107m-multilingual"
SMALL_RERANKERS = (
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)
SMALL_RERANKER = SMALL_RERANKERS[0]

# How far one step moves a weight, how often the model sees every
# question, and how many it sees at once. The commands take others for
# the first two. E5 wants smaller steps than Granite, see the README.
SEARCH_RATE = 5e-5
RERANKER_RATE = 2e-5
ROUNDS = 2
BATCH = 32
# Cosine similarities lie close together, so the loss reads them
# multiplied by this. sentence-transformers uses 20 when it is told
# nothing else.
SCALE = 20.0
# How many of the passages E5 puts nearest to a question a reranker learns
# to put lower. More of them make a round longer.
HARD = 5
# The longest pair a reranker reads, in tokens.
LONGEST = 512

# What a reranker can learn from: 1 for the question's own passage and 0
# for the others, or the scores the big reranker gave.
LABELS = "labels"
SCORES = "scores"


@dataclass(frozen=True)
class Lesson:
    """One question to learn from: the text its vector should be near, the
    name of the passage the text is from, and the passages that are not
    wrong for the question."""

    question: str
    text: str
    passage: str
    right: frozenset[str]


def lessons(
    pairs: list[Pair], nearest: list[str], look: bool = True
) -> list[Lesson]:
    """What the embedding model learns from. nearest holds the text to
    learn for each pair. Without the second look every pair is learned,
    and only a question's own passage is right."""
    kept = {pair.question for pair in (second_look(pairs) if look else pairs)}
    return [
        Lesson(
            pair.question,
            text,
            pair.passage,
            frozenset({pair.passage} | (also_right(pair) if look else set())),
        )
        for pair, text in zip(pairs, nearest, strict=True)
        if pair.question in kept
    ]


def left_out(batch: list[Lesson]) -> torch.Tensor:
    """For each question of a batch, which of the batch's passages it must
    not be pushed away from: those that are right for it, except the one
    it is learning, on the diagonal."""
    import torch

    return torch.tensor(
        [
            [
                row != column and other.passage in lesson.right
                for column, other in enumerate(batch)
            ]
            for row, lesson in enumerate(batch)
        ]
    )


def batch_loss(
    questions: torch.Tensor,
    passages: torch.Tensor,
    leave: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """How wrong the model is about one batch. Every question is compared
    with every passage of the batch; its own is on the diagonal. The loss
    is small when each question is much nearer to its own passage than to
    the others."""
    import torch

    near = questions @ passages.T * scale
    # A passage at minus infinity takes no part in the comparison.
    near = near.masked_fill(leave, float("-inf"))
    return torch.nn.functional.cross_entropy(near, torch.arange(len(near)))


def vectors_of(model: SentenceTransformer, texts: list[str]) -> torch.Tensor:
    """The texts' vectors at length 1, as embed makes them, but with what
    PyTorch needs to correct the weights behind them."""
    import torch

    features = model.preprocess(texts)
    vectors = model(features)["sentence_embedding"]
    return torch.nn.functional.normalize(vectors, dim=1)


def tune_embedding(
    model: SentenceTransformer,
    learned: list[Lesson],
    rate: float = SEARCH_RATE,
    rounds: int = ROUNDS,
    scale: float = SCALE,
    seed: int = 0,
) -> Iterator[float]:
    """Train every weight of the embedding model, and give the mean loss
    after each round, so the caller can check the search in between."""
    import torch

    from docqa.embed import document_prompt

    ask = model.prompts.get("query") or ""
    tell = document_prompt(model)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate)
    # Dropout leaves out random numbers while a model learns: the seed
    # chooses them, too.
    torch.manual_seed(seed)
    order = random.Random(seed)
    lines = list(learned)
    for _ in range(rounds):
        order.shuffle(lines)
        model.train()
        total = 0.0
        for start in range(0, len(lines), BATCH):
            batch = lines[start : start + BATCH]
            loss = batch_loss(
                vectors_of(model, [ask + one.question for one in batch]),
                vectors_of(model, [tell + one.text for one in batch]),
                left_out(batch),
                scale,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            optimiser.step()
            optimiser.zero_grad()
            total += loss.item() * len(batch)
        model.eval()
        yield total / len(lines)


@dataclass(frozen=True)
class Line:
    """A question, a passage's text, and the score from 0 to 1 a reranker
    should give the two."""

    question: str
    text: str
    target: float


def reranker_lines(
    pairs: list[Pair],
    texts: dict[str, str],
    by: str = LABELS,
    look: bool = True,
) -> list[Line]:
    """What the reranker learns from: each question with its own passage
    and with the ones E5 finds beside it. By labels, the second look leaves
    out a passage that is not the question's own but answers it as well."""
    lines = []
    for pair in second_look(pairs) if look else pairs:
        skipped = also_right(pair) if look and by == LABELS else set()
        lines.append((pair, pair.passage, pair.score, 1.0))
        lines += [
            (pair, name, score, 0.0)
            for name, score in list(pair.others.items())[:HARD]
            if name not in skipped
        ]
    return [
        Line(pair.question, texts[name], label if by == LABELS else score)
        for pair, name, score, label in lines
    ]


def batches(lines: list[Line], order: random.Random) -> list[list[Line]]:
    """The lines in another order each round, in batches of a similar
    length: a short text is filled up to the longest of its batch, and the
    model reads the filling, too."""
    mixed = order.sample(lines, len(lines))
    mixed.sort(key=lambda line: len(line.text))
    groups = [
        mixed[start : start + BATCH] for start in range(0, len(mixed), BATCH)
    ]
    order.shuffle(groups)
    return groups


def tune_reranker(
    model: CrossEncoder,
    lines: list[Line],
    rate: float = RERANKER_RATE,
    rounds: int = 1,
    seed: int = 0,
) -> Iterator[float]:
    """Train every weight of a reranker, and give the mean loss after each
    round."""
    import torch

    optimiser = torch.optim.AdamW(model.parameters(), lr=rate)
    torch.manual_seed(seed)
    order = random.Random(seed)
    read = cast("PreTrainedTokenizerBase", model.tokenizer)
    network = cast("PreTrainedModel", model.model)
    for _ in range(rounds):
        model.train()
        total = 0.0
        for batch in batches(lines, order):
            features = read(
                [line.question for line in batch],
                [line.text for line in batch],
                padding=True,
                truncation=True,
                max_length=LONGEST,
                return_tensors="pt",
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                network(**features).logits[:, 0],
                torch.tensor([line.target for line in batch]),
            )
            loss.backward()  # type: ignore[no-untyped-call]
            optimiser.step()
            optimiser.zero_grad()
            total += loss.item() * len(batch)
        model.eval()
        yield total / len(lines)
