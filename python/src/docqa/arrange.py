"""How the passages are laid out for the model: how many, in which
order, and how much of each one it reads.

The reranker sorts the passages best first. A model does not read every
part of a long prompt equally well (the "Lost in the Middle" study), so
the order is a setting worth measuring. So is the length: a passage is a
whole section, and often one or two of its sentences answer the
question.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from docqa.citations import sentences
from docqa.generate import LOCAL_MODEL
from docqa.ingest import Passage

BEST_FIRST = "best first"
BEST_LAST = "best last"
BEST_IN_THE_MIDDLE = "best in the middle"
# What docqa ask --order takes, and the order each word names.
ORDERS = {
    "first": BEST_FIRST,
    "last": BEST_LAST,
    "middle": BEST_IN_THE_MIDDLE,
}

# The reranker's scores for (question, text) pairs, one score a pair.
Scorer = Callable[[list[tuple[str, str]]], Sequence[float]]

# A sentence stays when the reranker scores it this high or higher. On
# the passages of questions.json (23 December 2026), the sentences that
# answer score from about 0.01 up, and most of the rest under 0.005.
KEEP = 0.01


@dataclass(frozen=True)
class Layout:
    """One way to lay out the passages: how many of the reranker's first
    passages, in which order, whole or compressed."""

    passages: int
    order: str = BEST_FIRST
    compressed: bool = False

    @property
    def name(self) -> str:
        how = "compressed" if self.compressed else self.order
        return f"{self.passages}, {how}"


# The layouts docqa layouts measures. The first is DocQA's own: the
# first 3 passages, best first, whole.
LAYOUTS = (
    Layout(3),
    Layout(3, BEST_LAST),
    Layout(10),
    Layout(10, BEST_IN_THE_MIDDLE),
    Layout(10, BEST_LAST),
    Layout(30),
    Layout(30, BEST_IN_THE_MIDDLE),
    Layout(30, BEST_LAST),
    Layout(3, compressed=True),
    Layout(10, compressed=True),
    Layout(30, compressed=True),
)


def in_order(passages: list[Passage], order: str) -> list[Passage]:
    """Lay out the passages, which come best first, in the order named.
    Best first: as they are. Best last: turned round, so the best is
    nearest the question. Best in the middle: the best between the two
    halves of the rest."""
    if order == BEST_LAST:
        return passages[::-1]
    if order == BEST_IN_THE_MIDDLE:
        rest = passages[1:]
        middle = len(rest) // 2
        return [*rest[:middle], passages[0], *rest[middle:]]
    return list(passages)


def compress(
    question: str,
    passages: list[Passage],
    score: Scorer,
    keep: float = KEEP,
    after: int = 1,
) -> list[Passage]:
    """Cut each passage down to the sentences the reranker scores at
    keep or higher against the question. Each kept sentence brings the
    after sentences that follow it. Sentences stay in their order, one a
    line. The best sentence of a passage always stays, so no passage
    comes out empty. The file, heading and date stay as they were."""
    found = [
        (number, sentence)
        for number, passage in enumerate(passages)
        for sentence in sentences(passage)
    ]
    if not found:
        return list(passages)
    # The heading goes with each sentence, as in declines.extract: "It
    # is 7 days." says little without "Pickup points".
    scores = score(
        [
            (question, f"{passages[number].heading}\n{sentence}")
            for number, sentence in found
        ]
    )
    cut = []
    for number, passage in enumerate(passages):
        scored = [
            (value, sentence)
            for (owner, sentence), value in zip(found, scores, strict=True)
            if owner == number
        ]
        if not scored:
            cut.append(passage)
            continue
        best = max(value for value, _ in scored)
        # The reranker reads each sentence alone, so an answer that leans
        # on the sentence before it scores low: "I am sorry, but no."
        # after "Can you paint my name on a mug?". The sentences after a
        # kept one come with it.
        chosen = {
            place + step
            for place, (value, _) in enumerate(scored)
            if value >= keep or value == best
            for step in range(after + 1)
        }
        kept = [
            sentence
            for place, (_, sentence) in enumerate(scored)
            if place in chosen
        ]
        cut.append(replace(passage, text="\n".join(kept)))
    return cut


def laid_out(
    question: str,
    ranked: list[Passage],
    layout: Layout,
    score: Scorer,
) -> list[Passage]:
    """The passages the model reads under a layout, from the reranker's
    list, best first."""
    given = ranked[: layout.passages]
    if layout.compressed:
        given = compress(question, given, score)
    return in_order(given, layout.order)


def token_counter(name: str = LOCAL_MODEL) -> Callable[[str], int]:
    """A function that counts a text's tokens with the tokenizer of the
    model called name, downloaded the first time."""
    # Imported here, so the tests, which count no tokens, never load it.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    return lambda text: len(tokenizer(text)["input_ids"])
