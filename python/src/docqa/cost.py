"""Count what a judge run sends and gets back, in tokens, so its cost on
a hosted model can be worked out before a single paid call."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class TokenTally:
    """The calls a run made, and the tokens it sent and got back."""

    calls: int = 0
    sent: int = 0
    received: int = 0


def counting(
    ask: Callable[[str, str], str],
    count: Callable[[str], int],
    tally: TokenTally,
) -> Callable[[str, str], str]:
    """ask, unchanged, except that every call is added to tally: the
    system prompt and the prompt as tokens sent, the reply as tokens got
    back. A reply read from the judge's saved replies counts too, as it
    would on a hosted judge, which saves nothing."""

    def counted(system: str, prompt: str) -> str:
        reply = ask(system, prompt)
        tally.calls += 1
        tally.sent += count(system) + count(prompt)
        tally.received += count(reply)
        return reply

    return counted


def tokenizer_count(name: str) -> Callable[[str], int]:
    """How many tokens the tokenizer of the model called name makes of a
    text, from the download cache after the first time. Only the
    tokenizer is loaded, not the model."""
    # Imported here: transformers loads PyTorch, which most commands do
    # not need.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)

    def count(text: str) -> int:
        tokens: list[int] = tokenizer(text, add_special_tokens=False)[
            "input_ids"
        ]
        return len(tokens)

    return count
