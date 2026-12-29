"""Count what a run sends and gets back, in tokens, and work out what the
questions of a month cost on a hosted model and on your own server, before
a single paid call."""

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


@dataclass(frozen=True)
class Price:
    """What a hosted model costs, in dollars for a million tokens it reads
    and a million it writes."""

    model: str
    read: float
    written: float


# The standard prices on each provider's own pricing page on PRICES_CHECKED,
# for prompts as short as DocQA's. They change: read the page before you
# decide anything.
PRICES_CHECKED = "29 December 2026"
PRICES = (
    Price("claude-haiku-5-5", 0.10, 0.50),
    Price("gemini-3.5-flash-lite", 0.30, 2.50),
    Price("gpt-6-luna", 0.10, 0.50),
)

# One of DocQA's questions, the mean over evals/questions.json, rounded to
# tens: what docqa eval --rerank sent Qwen3 1.7B after a search, and what it
# wrote back, in its own tokens, on 29 December 2026. Another model's
# tokenizer counts a little differently, and a model that thinks first
# writes more.
READ = 400
WRITTEN = 80
# The most llama.cpp wrote in a second that day on a Mac with an M2 Pro,
# 16 answers of Qwen3 1.7B at once.
SPEED = 152

HOURS_A_MONTH = 730
SECONDS_A_MONTH = HOURS_A_MONTH * 3600


@dataclass(frozen=True)
class OwnCost:
    """What your own model server costs in a month, in dollars, whether
    anybody asks it anything or not: the computer, its power, and the
    hours of the person who looks after it."""

    computer: float
    power: float
    people: float

    @property
    def total(self) -> float:
        return self.computer + self.power + self.people


def question_cost(price: Price, read: float, written: float) -> float:
    """What one question costs on a hosted model, in dollars."""
    return (read * price.read + written * price.written) / 1e6


def bought(dollars: float, months: int) -> float:
    """A bought computer's price, shared over the months it serves."""
    return dollars / months


def rented(dollars_an_hour: float) -> float:
    """A rented computer for a month that never stops."""
    return dollars_an_hour * HOURS_A_MONTH


def power_cost(watts: float, dollars_a_kwh: float) -> float:
    """The electricity of a computer that draws watts all month."""
    return watts / 1000 * HOURS_A_MONTH * dollars_a_kwh


def break_even(own: OwnCost, a_question: float) -> float:
    """From how many questions a month your own server costs less."""
    return own.total / a_question


def most_questions(tokens_a_second: float, written: float) -> float:
    """How many answers a server that never rests writes in a month."""
    return tokens_a_second * SECONDS_A_MONTH / written
