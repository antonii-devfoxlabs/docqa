"""Fine-tune a small open model to be the placer: LoRA trains two narrow
tables of numbers beside each wide one and leaves the model's own weights
as they are. The narrow tables are the adapter, a file of a few megabytes.
Tries are compared on the questions split() keeps back, never on the
test."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from docqa.context import Generator, load_generator
from docqa.examples import Example
from docqa.route import first_tokens
from docqa.teach import example_tokens
from docqa.where import ORDER

if TYPE_CHECKING:
    import torch
    from peft import PeftModel
    from transformers import GenerationMixin, PreTrainedModel

# How wide the narrow tables are, how far one step moves them, and how
# often the model sees every example. docqa tune takes others.
RANK = 8
RATE = 2e-4
ROUNDS = 6
# The examples one step looks at.
BATCH = 8
# The tables of each layer that get an adapter: the ones that make a
# token's query and its value. The LoRA paper trained these two.
TABLES = ["q_proj", "v_proj"]
SEED = 0
# A target the loss leaves out.
SKIP = -100


@dataclass(frozen=True)
class Checked:
    """How the model did on some examples: the mean loss, the place it
    chose for each, and the probability it gave every place."""

    loss: float
    places: list[str]
    scores: list[dict[str, float]]


def add_adapter(generator: Generator, rank: int, seed: int) -> Generator:
    """The same model with an untrained adapter: one of its two tables is
    all zeros, so the model still answers as before. Only the adapter's
    weights can change."""
    import torch
    from peft import LoraConfig, get_peft_model

    tokenizer, model = generator
    # The other table starts at random: the same seed, the same start.
    torch.manual_seed(seed)
    settings = LoraConfig(
        r=rank,
        # What the adapter adds is multiplied by lora_alpha / r, here 2.
        lora_alpha=2 * rank,
        target_modules=TABLES,
        task_type="CAUSAL_LM",
    )
    # peft wraps the model in place: the wrapper answers like the model.
    wrapped = get_peft_model(cast("PreTrainedModel", model), settings)
    return tokenizer, cast("GenerationMixin", wrapped)


def side_by_side(
    examples: list[tuple[list[int], int]],
) -> dict[str, torch.Tensor]:
    """Several examples as one table, the shorter ones filled up on the
    right. The filling is neither read nor corrected, and nor is the
    question."""
    import torch

    longest = max(len(tokens) for tokens, _ in examples)
    read, mask, target = [], [], []
    for tokens, asked in examples:
        gap = longest - len(tokens)
        read.append(tokens + [0] * gap)
        mask.append([1] * len(tokens) + [0] * gap)
        target.append([SKIP] * asked + tokens[asked:] + [SKIP] * gap)
    return {
        "input_ids": torch.tensor(read),
        "attention_mask": torch.tensor(mask),
        "labels": torch.tensor(target),
    }


def tokens_of(
    generator: Generator, examples: list[Example]
) -> list[tuple[list[int], int]]:
    """Each question alone, with its place as the answer. The three places
    are not explained: the model learns them from the examples."""
    return [
        example_tokens(generator, example.question, example.place)
        for example in examples
    ]


def tune(
    generator: Generator,
    examples: list[Example],
    rate: float,
    rounds: int,
    seed: int = SEED,
) -> Iterator[float]:
    """Train the adapter, and give the mean loss after each round, so the
    caller can check the model in between."""
    import torch

    model = cast("PeftModel", generator[1])
    optimiser = torch.optim.AdamW(
        [weight for weight in model.parameters() if weight.requires_grad],
        lr=rate,
    )
    lines = tokens_of(generator, examples)
    order = random.Random(seed)
    for _ in range(rounds):
        order.shuffle(lines)
        total = 0.0
        for start in range(0, len(lines), BATCH):
            batch = lines[start : start + BATCH]
            loss = model(**side_by_side(batch)).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            total += loss.item() * len(batch)
        yield total / len(lines)


def check(generator: Generator, examples: list[Example]) -> Checked:
    """The model's loss on the examples and the place it chooses for each:
    the likeliest of the three first tokens, as the prompted placer
    chooses. Nothing is learned."""
    import torch

    model = cast("PeftModel", generator[1])
    first = first_tokens(generator, ORDER)
    lines = tokens_of(generator, examples)
    total = 0.0
    probabilities = []
    for start in range(0, len(lines), 2 * BATCH):
        batch = lines[start : start + 2 * BATCH]
        with torch.no_grad():
            output = model(**side_by_side(batch))
        total += output.loss.item() * len(batch)
        for row, (_, asked) in enumerate(batch):
            # The scores after the question's last token.
            scores = output.logits[row, asked - 1, first].float()
            shares = torch.softmax(scores, dim=0).tolist()
            probabilities.append(dict(zip(ORDER, shares, strict=True)))
    places = [max(one, key=lambda name: one[name]) for one in probabilities]
    return Checked(total / len(lines), places, probabilities)


def right(checked: Checked, examples: list[Example]) -> int:
    """How many of the examples got their own place."""
    return sum(
        place == example.place
        for place, example in zip(checked.places, examples, strict=True)
    )


def better(
    new: Checked, best: Checked | None, examples: list[Example]
) -> bool:
    """Whether a round beats the best one so far: more right answers, or
    as many with a smaller loss."""
    if best is None:
        return True
    return (right(new, examples), -new.loss) > (
        right(best, examples),
        -best.loss,
    )


def load_tuned(folder: Path) -> Generator:
    """The model an adapter was trained on, with the adapter beside it. The
    adapter's own settings name the model."""
    from peft import PeftConfig, PeftModel

    base = PeftConfig.from_pretrained(str(folder)).base_model_name_or_path
    tokenizer, model = load_generator(str(base))
    tuned = PeftModel.from_pretrained(
        cast("PreTrainedModel", model), str(folder)
    )
    return tokenizer, cast("GenerationMixin", tuned)
