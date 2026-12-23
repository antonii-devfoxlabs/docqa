from typing import Any, cast

from sentence_transformers import CrossEncoder

from docqa.conflicts import (
    CLASH,
    UNDATED,
    Clash,
    clashes,
    contradictions_of,
    newest,
    undated_message,
)
from docqa.generate import DATES, INSTRUCTION
from docqa.ingest import Metadata, Passage

QUESTION = "How many days do I have to return an item?"
OLD = Passage(
    "help-faq.md",
    "How long do I have to return an item?",
    "You have 30 days to return an item. Delivery costs 4.90 euros.",
    Metadata("Frequently asked questions", "2025-06-02", "", "public"),
)
NEW = Passage(
    "returns-policy.md",
    "Unused items",
    "You have 60 days to return an item. It must be unused.\n"
    "Mugs are made by hand in Porto.",
    Metadata("Returns policy", "2026-12-01", "", "public"),
)
SAME_FILE = Passage(
    "help-faq.md",
    "Returns",
    "You have 60 days to return an item.",
    Metadata("Frequently asked questions", "2025-06-02", "", "public"),
)
UNDATED_PAGE = Passage(
    "lamp-shades.md",
    "Returns",
    "You have 60 days to return an item.",
    Metadata("Lamp shades", "", "", "public"),
)


def by_words(pairs: list[tuple[str, str]]) -> list[float]:
    """A stand-in for the reranker: the share of the question's words the
    text holds."""
    scores = []
    for question, text in pairs:
        asked = set(question.lower().strip("?").split())
        found = set(text.lower().replace(".", " ").split())
        scores.append(len(asked & found) / len(asked))
    return scores


class FakeNli:
    """A stand-in for the NLI model: "30 days" against "60 days" in the
    order given contradicts with forward, the other order with backward,
    and anything else hardly at all. Every pair it read is kept."""

    def __init__(self, forward: float = 0.99, backward: float = 0.99):
        self.forward = forward
        self.backward = backward
        self.read: list[tuple[str, str]] = []

    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.read.extend(pairs)
        scores = []
        for first, second in pairs:
            if "30 days" in first and "60 days" in second:
                scores.append(self.forward)
            elif "60 days" in first and "30 days" in second:
                scores.append(self.backward)
            else:
                scores.append(0.01)
        return scores


def test_two_files_that_disagree_make_a_clash_older_first() -> None:
    found = clashes(QUESTION, [OLD, NEW], by_words, FakeNli())
    assert found == [
        Clash(
            older=0,
            newer=1,
            old_words="You have 30 days to return an item.",
            new_words="You have 60 days to return an item.",
            score=0.99,
            dated=True,
        )
    ]
    # The places follow the list, whichever ranks first.
    turned = clashes(QUESTION, [NEW, OLD], by_words, FakeNli())
    assert (turned[0].older, turned[0].newer) == (1, 0)


def test_only_the_sentences_that_answer_and_the_next_are_compared() -> None:
    nli = FakeNli()
    clashes(QUESTION, [OLD, NEW], by_words, nli)
    read = {sentence for pair in nli.read for sentence in pair}
    # The sentence after an answer comes with it; the one after that,
    # about something else, is never read.
    assert "It must be unused." in read
    assert "Delivery costs 4.90 euros." in read
    assert "Mugs are made by hand in Porto." not in read


def test_two_passages_of_one_file_are_never_compared() -> None:
    nli = FakeNli()
    assert clashes(QUESTION, [OLD, SAME_FILE], by_words, nli) == []
    assert nli.read == []


def test_a_pair_is_read_both_ways_and_the_mean_decides() -> None:
    # 0.99 one way and 0.5 the other is 0.745 on average: under CLASH.
    one_way = FakeNli(forward=0.99, backward=0.5)
    assert clashes(QUESTION, [OLD, NEW], by_words, one_way) == []
    found = clashes(QUESTION, [OLD, NEW], by_words, one_way, clash=0.7)
    assert [clash.score for clash in found] == [0.745]
    assert CLASH == 0.9


def test_a_clash_without_two_dates_is_not_dated_and_drops_nothing() -> None:
    found = clashes(QUESTION, [OLD, UNDATED_PAGE], by_words, FakeNli())
    assert [clash.dated for clash in found] == [False]
    assert newest([OLD, UNDATED_PAGE], found) == [OLD, UNDATED_PAGE]


def test_newest_drops_the_older_side_and_keeps_the_order() -> None:
    third = Passage("shipping.html", "Costs", "It costs 4.90.", NEW.meta)
    checked = [OLD, third, NEW]
    found = clashes(QUESTION, checked, by_words, FakeNli())
    assert newest(checked, found) == [third, NEW]
    # Anything in the passages' places goes the same way.
    assert newest([(5, 0.9), (7, 0.8), (2, 0.7)], found) == [
        (7, 0.8),
        (2, 0.7),
    ]


def test_nothing_to_compare_asks_the_model_nothing() -> None:
    nli = FakeNli()
    assert clashes(QUESTION, [], by_words, nli) == []
    assert nli.read == []


def test_the_undated_message_has_no_dates_and_no_rule_on_them() -> None:
    message = undated_message(QUESTION, [OLD, NEW])
    assert message.startswith(UNDATED)
    assert DATES not in message
    assert UNDATED == INSTRUCTION.replace(DATES, "")
    assert "[1] help-faq.md, Frequently asked questions\n" in message
    assert "2025-06-02" not in message
    assert message.endswith(f"Question: {QUESTION}")


class FakeModel:
    """Stands in for the NLI cross-encoder: each pair gets three
    probabilities, contradiction first."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, pairs: list[Any], apply_softmax: bool) -> list[Any]:
        assert apply_softmax
        self.calls += 1
        return [[0.7, 0.2, 0.1] for _ in pairs]


def test_contradictions_are_the_first_of_the_three_probabilities() -> None:
    model = FakeModel()
    contradicts = contradictions_of(cast(CrossEncoder, model))
    assert contradicts([("a", "b"), ("c", "d")]) == [0.7, 0.7]
    assert contradicts([]) == []
    assert model.calls == 1
