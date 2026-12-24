"""Send a question to the part of the documents it belongs to, before the
search: a small open-weight model reads the question and a label for each
part, and the search then looks only inside that part. When the model
picks none of the parts, or is not sure, nothing is narrowed and the
search looks everywhere, as it does without routing."""

import json
from dataclasses import dataclass
from pathlib import Path

from docqa.context import Generator
from docqa.generate import LOCAL_MODEL
from docqa.ingest import Passage
from docqa.vectors import text_key

# The model that routes: Qwen3 1.7B, the model DocQA already runs to
# change questions. No key, no cost per call.
ROUTER = LOCAL_MODEL

# Saved with the scores. Raise it when the labels or the instruction
# change: scores saved for the old ones are then worked out again.
VERSION = 1

# Each part of the documents, the files in it, and its condition: when a
# question belongs there. A file in no part is never searched by a routed
# question; docqa routes names such files.
PARTS = {
    "orders": (
        (
            "contact-and-hours.md",
            "gift-cards.md",
            "help-faq.md",
            "order-problems.md",
            "returns-policy.md",
            "shipping.html",
        ),
        "for customers who buy from the shop: paying, gift cards and"
        " discount codes, delivery, pickup points, customs charges,"
        " packing, returns, refunds, broken or missing items, and how to"
        " contact the shop",
    ),
    "products": (
        (
            "harbour-range.md",
            "lamp-shades.md",
            "product-care.md",
            "workshop-live-qa.md",
        ),
        "what the shop sells: sizes, prices, glazes, materials, bulbs and"
        " fittings, spare parts, how to use and clean things, and the"
        " workshop where the potters make them",
    ),
    "stockists": (
        ("stockist-api.md",),
        "for shops that resell the goods through the stockist API: keys,"
        " requests, stock, placing and cancelling their orders, errors and"
        " limits",
    ),
    "staff": (
        ("kilnworth-price-list.md", "staff-handbook.md"),
        "for people who work at the shop: hours, breaks, sick days,"
        " holidays, pay, working from home, training, the staff discount,"
        " and the supplier Kilnworth's price list and discounts",
    ),
}

# The label for a question that fits no part, or more than one. It
# narrows nothing: the search looks in every part.
NONE = "none"

# Below this probability the model is not sure, and nothing is narrowed.
# Set on the 225 tuning cases: at 0.5 the router sends 22 cases to a
# wrong part, at 0.9 18, at 0.99 16, and each step up narrows about ten
# fewer cases to the right part. It saves so few because the model is as
# sure of most wrong parts as of right ones.
SURE = 0.9

# The probabilities docqa routes measures.
SURES = (0.5, 0.9, 0.99)


def part_of(source: str) -> str:
    """The part a file belongs to, or "" when it is in none."""
    for part, (files, _) in PARTS.items():
        if source in files:
            return part
    return ""


def labels_for(passages: list[Passage], allowed: set[int]) -> list[str]:
    """The labels to offer: each part with at least one passage this
    reader may read, then the label for none. A customer is never offered
    the staff part, so a customer's question cannot be sent where it would
    find nothing."""
    reachable = {part_of(passages[number - 1].source) for number in allowed}
    return [part for part in PARTS if part in reachable] + [NONE]


# The number of parts, in words, as the instruction says it: a customer
# is offered three, staff four. Said as a number, the model picks a part
# more often than none (measured on the tuning cases).
NUMBERS = ("no", "one", "two", "three", "four", "five", "six")


def build_prompt(question: str, labels: list[str]) -> str:
    """The instruction, one line per label with its condition, then the
    question."""
    count = NUMBERS[len(labels) - 1]
    lines = [
        "You sort questions for the search of an online shop that sells"
        f" handmade mugs, teapots and lamp shades. Its documents are in"
        f" {count} parts. Choose the one part whose documents answer the"
        " question:"
    ]
    for label in labels:
        if label == NONE:
            lines.append(
                f"- {NONE}: the question fits no part, or more than one."
            )
        else:
            lines.append(f"- {label}: {PARTS[label][1]}.")
    lines.append("Answer with the part's name only.")
    instruction = "\n".join(lines)
    return f"{instruction}\n\nQuestion: {question}"


def first_tokens(generator: Generator, labels: list[str]) -> list[int]:
    """The first token of each label. The model's answer starts with one
    of them, so the probability of that first token is the probability of
    the label. Two labels that start with the same token could not be told
    apart, so that is refused."""
    tokenizer, _ = generator
    first = [
        tokenizer(label, add_special_tokens=False)["input_ids"][0]
        for label in labels
    ]
    if len(set(first)) != len(first):
        raise ValueError(f"two labels start with the same token: {labels}")
    return first


def label_scores(
    generator: Generator, question: str, labels: list[str]
) -> dict[str, float]:
    """Each label's probability of being the model's answer to the routing
    prompt, from 0 to 1, summing to 1."""
    return prompt_scores(generator, build_prompt(question, labels), labels)


def prompt_scores(
    generator: Generator, prompt: str, labels: list[str]
) -> dict[str, float]:
    """Each label's probability of being the model's answer to prompt,
    from 0 to 1, summing to 1. One pass of the model, nothing written: the
    probability of each label's first token at the first place of the
    answer, over the labels only. Any other token the model might write is
    left out, as a schema with an enum leaves it out (Level 1, Module 4)."""
    # Imported here, so the tests, which load no model, never load PyTorch.
    import torch

    tokenizer, model = generator
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    # On the device the model runs on: the processor, or the chip's
    # graphics part where load_router put it.
    tokens = tokenizer(text, return_tensors="pt").to(
        model.device  # type: ignore[attr-defined]
    )
    with torch.no_grad():
        # One forward pass: the scores for the answer's first token.
        logits = model(**tokens).logits[0, -1]  # type: ignore[operator]
    chosen = logits[first_tokens(generator, labels)].float()
    probabilities = torch.softmax(chosen, dim=0).tolist()
    return dict(zip(labels, probabilities, strict=True))


def load_router(name: str = ROUTER, dtype: str = "float32") -> Generator:
    """The routing model and its tokenizer, each weight in dtype, on the
    graphics part of an Apple chip when there is one."""
    from docqa.rewrite import load_rewriter

    return load_rewriter(name, dtype)


def scores_path(folder: Path, router_name: str) -> Path:
    """One file of scores per routing model."""
    name = router_name.replace("/", "--")
    return folder / ".docqa" / "routes" / f"{name}.json"


def routed_scores(
    folder: Path,
    asked: list[tuple[str, list[str]]],
    router_name: str = ROUTER,
) -> tuple[list[dict[str, float]], int]:
    """The label scores for each (question, labels) pair, in order, and
    how many the model had to work out. Scores saved by an earlier run are
    used again: the eval asks the same questions every run."""
    made_by: dict[str, str | int] = {
        "version": VERSION,
        "router": router_name,
    }
    prompts = [
        (build_prompt(question, labels), labels) for question, labels in asked
    ]
    return saved_scores(
        scores_path(folder, router_name), made_by, prompts, router_name
    )


def saved_scores(
    path: Path,
    made_by: dict[str, str | int],
    prompts: list[tuple[str, list[str]]],
    router_name: str,
    dtype: str = "float32",
) -> tuple[list[dict[str, float]], int]:
    """The label scores for each (prompt, labels) pair, in order, and how
    many the model had to work out, its weights loaded in dtype. Scores
    are saved in path, keyed by the prompt, and used again while made_by
    is the same: a new version or a new model works them all out again."""
    saved: dict[str, dict[str, float]] = {}
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["made_by"] == made_by:
            saved = stored["scores"]
    keys = [text_key(prompt) for prompt, _ in prompts]
    generator = None
    count = 0
    for key, (prompt, labels) in zip(keys, prompts, strict=True):
        if key not in saved:
            if generator is None:
                generator = load_router(router_name, dtype)
            saved[key] = prompt_scores(generator, prompt, labels)
            count += 1
    if count:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"made_by": made_by, "scores": saved}, indent=1)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    return [saved[key] for key in keys], count


@dataclass(frozen=True)
class Route:
    """Where a question goes: the label the model gave the highest
    probability, that probability, and the part to search, "" for every
    part."""

    label: str
    probability: float
    part: str


def choose(scores: dict[str, float], sure: float = SURE) -> Route:
    """The route for one question's scores. The none label, or a best
    label below sure, narrows nothing."""
    label = max(scores, key=lambda name: scores[name])
    probability = scores[label]
    part = label if label != NONE and probability >= sure else ""
    return Route(label, probability, part)


def narrowed(
    passages: list[Passage], allowed: set[int], route: Route
) -> set[int]:
    """The allowed passages the search may look at after routing: those in
    the route's part, or all of them when it names none. Routing only ever
    removes passages: it never lets a reader see more."""
    if not route.part:
        return allowed
    return {
        number
        for number in allowed
        if part_of(passages[number - 1].source) == route.part
    }
