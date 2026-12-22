from pathlib import Path
from typing import cast

from helpers import FakeReranker, read_all
from sentence_transformers import CrossEncoder

from docqa.ingest import Metadata, Passage
from docqa.rerank import RERANK_DEPTH, RERANKER, rerank


def passage(heading: str, text: str) -> Passage:
    return Passage(
        "test.md", heading, text, Metadata("Test", "", "", "public")
    )


def test_rerank_sorts_the_found_passages_by_score() -> None:
    found = [
        (1, passage("Delivery charges", "Postage costs 4 euros.")),
        (2, passage("Exchanges", "We swap a mug for another colour.")),
        (3, passage("Colours", "Every mug comes in four colours.")),
    ]
    model = cast(CrossEncoder, FakeReranker())
    reranked = rerank(model, "Can I swap a mug for another colour?", found)
    assert [number for number, _ in reranked] == [2, 3, 1]
    assert reranked[0][1] == 1.0


def test_rerank_reads_the_question_with_heading_and_text() -> None:
    reranker = FakeReranker()
    found = [(7, passage("Exchanges", "We swap a mug."))]
    rerank(cast(CrossEncoder, reranker), "Can I swap?", found)
    assert reranker.read == [("Can I swap?", "Exchanges\nWe swap a mug.")]


def test_rerank_keeps_the_search_order_on_a_tie() -> None:
    found = [
        (5, passage("Opening hours", "Monday to Friday.")),
        (2, passage("Phone", "Call us in the morning.")),
    ]
    model = cast(CrossEncoder, FakeReranker())
    reranked = rerank(model, "Do you sell lamps?", found)
    assert reranked == [(5, 0.0), (2, 0.0)]


def test_rerank_of_nothing_is_nothing() -> None:
    assert rerank(cast(CrossEncoder, FakeReranker()), "mugs", []) == []


def test_reranker_is_bge_on_e5_first_thirty() -> None:
    # The labelled passage of every tuning case is in E5's first 30.
    assert RERANKER == "BAAI/bge-reranker-v2-m3"
    assert RERANK_DEPTH == 30


def test_rerank_numbers_stay_the_passages_numbers() -> None:
    passages = read_all(Path(__file__).parents[2] / "documents")
    found = [(number, passages[number - 1]) for number in (84, 44, 120)]
    model = cast(CrossEncoder, FakeReranker())
    reranked = rerank(model, "swap a mug in a different colour", found)
    assert sorted(number for number, _ in reranked) == [44, 84, 120]
