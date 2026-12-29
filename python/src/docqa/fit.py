"""Will a model fit? The memory it needs before it answers anyone: its
weights, held once, and its context, the numbers it keeps for every token
of every conversation it is in. Both are worked out from the model's
config.json, a small file, so nothing big is downloaded.

And how fast it answers: one user alone, then several at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from docqa.quantise import count_weights

if TYPE_CHECKING:
    from docqa.context import Generator
    from docqa.quantise import Shrunk

# For every token, each layer keeps two lists of numbers, the token's key
# and its value, in bfloat16: 2 bytes a number, however many bits the
# weights take.
LISTS = 2
NUMBER_BYTES = 2
# The one kind of layer whose memory grows by the same amount with every
# token. Other kinds drop old tokens or keep a summary of a fixed size.
FULL = "full_attention"
# Room for one of DocQA's conversations when several run at once. Over the
# 49 questions of evals/questions.json a prompt after a search and its answer
# are about 480 tokens on average (measured on 29 December 2026 with Qwen3
# 1.7B). The longest prompt is about 780, and an answer is at most
# LOCAL_TOKENS, 150: for one conversation that must fit, count 930.
USER_TOKENS = 800
# The question docqa speed asks. Its answer is never read.
SPEED_QUESTION = "How long can I send a mug back?"


@dataclass(frozen=True)
class Context:
    """What a model keeps for each token it reads or writes: in each of
    layers, for each of heads, a key and a value of size numbers. longest
    is the most tokens one conversation may hold."""

    layers: int
    heads: int
    size: int
    longest: int

    @property
    def bytes_per_token(self) -> int:
        return LISTS * self.layers * self.heads * self.size * NUMBER_BYTES

    def gigabytes(self, tokens: int, users: int = 1) -> float:
        """The memory for users conversations of tokens each."""
        return self.bytes_per_token * tokens * users / 1e9


def context_of(config: Any) -> Context:
    """Read a model's context settings from its config. A model this sum is
    wrong for is refused, with the reason."""
    kinds = set(getattr(config, "layer_types", None) or [FULL])
    others = sorted(kinds - {FULL})
    if others:
        raise ValueError(
            f"it has layers this sum does not cover: {', '.join(others)}"
        )
    if getattr(config, "kv_lora_rank", None):
        raise ValueError("it compresses its keys and values")
    if not hasattr(config, "num_key_value_heads"):
        raise ValueError("its config has no num_key_value_heads")
    # A config may leave out what follows from its other numbers.
    size = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    return Context(
        layers=config.num_hidden_layers,
        heads=config.num_key_value_heads,
        size=size,
        longest=config.max_position_embeddings,
    )


def read_model(name: str, bits: int, group: int) -> tuple[Shrunk, Context]:
    """A model's weights in memory at bits each and its context settings.
    The model is built on PyTorch's meta device, which knows the shape of
    every table of weights and holds none of the numbers."""
    # Imported here, so nothing else waits for PyTorch.
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, logging

    # Notes on how to write a config are for the model's publisher.
    logging.set_verbosity_error()  # type: ignore[no-untyped-call]
    config = AutoConfig.from_pretrained(name).get_text_config()
    context = context_of(config)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(  # type: ignore[no-untyped-call]
            config
        )
    return count_weights(model, bits, group), context


@dataclass(frozen=True)
class Fit:
    """The sum: weights once, each user's context once a user, against the
    free memory. All in gigabytes."""

    weights: float
    each: float
    users: int
    free: float

    @property
    def context(self) -> float:
        return self.each * self.users

    @property
    def needed(self) -> float:
        return self.weights + self.context

    @property
    def fits(self) -> bool:
        return self.needed <= self.free

    @property
    def most_users(self) -> int:
        """How many users' contexts fit beside the weights."""
        return max(0, int((self.free - self.weights) / self.each))


def best_device() -> str:
    """Where a model runs fastest here: an NVIDIA card, a Mac's graphics
    part, or the processor when PyTorch finds neither."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class Speed:
    """One run of users copies of a prompt together: the tokens of the
    prompt, seconds to read the prompts and write each first token,
    seconds to write the other tokens, tokens in each answer, and the
    bytes of keys and values at the end."""

    users: int
    read: int
    first: float
    writing: float
    tokens: int
    context_bytes: int

    @property
    def each(self) -> float:
        """Tokens a second one user sees while the answers are written."""
        return (self.tokens - 1) / self.writing

    @property
    def together(self) -> float:
        """Tokens a second the machine writes for all of them."""
        return self.each * self.users

    @property
    def wait(self) -> float:
        """Seconds until every answer is complete."""
        return self.first + self.writing


def measure_speed(
    generator: Generator, prompt: str, users: int, tokens: int
) -> Speed:
    """Answer users copies of one prompt together, tokens tokens each, and
    time it. Every copy is as long as the others, and no answer stops
    early, so runs with different users compare."""
    import torch

    tokenizer, model = generator
    network = cast("Any", model)
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    ids = ids.repeat(users, 1).to(network.device)
    with torch.no_grad():
        start = perf_counter()
        output = network(ids, use_cache=True, logits_to_keep=1)
        written = output.logits[:, -1:].argmax(dim=-1)
        # A graphics part works on its own time: without reading the
        # tokens back, the clock would stop before they are written.
        written.tolist()
        first = perf_counter() - start
        for _ in range(tokens - 1):
            output = network(written, cache=output.cache, use_cache=True)
            written = output.logits[:, -1:].argmax(dim=-1)
            written.tolist()
        writing = perf_counter() - start - first
    held = sum(
        layer.keys.nbytes + layer.values.nbytes
        for layer in output.cache.layers
    )
    return Speed(users, ids.shape[1], first, writing, tokens, held)
