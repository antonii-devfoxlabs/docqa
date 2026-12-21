from pathlib import Path

from helpers import read_all

from docqa.ingest import Metadata, Passage
from docqa.search import build_index, search, words

META = Metadata("Returns policy", "2026-12-01", "", "public")

DOCUMENTS = Path(__file__).parents[2] / "documents"

PASSAGES = [
    Passage(
        "returns-policy.md", "Unused items", "Return it within 60 days.", META
    ),
    Passage(
        "returns-policy.md", "Return postage", "You pay the postage.", META
    ),
    Passage("shipping.md", "Delivery", "Parcels go out in two days.", META),
]


def test_words_are_lower_case_and_distinct() -> None:
    assert words("Mugs, MUGS and mugs!") == {"mugs"}


def test_words_leave_out_stop_words() -> None:
    assert words("How do I return a mug?") == {"return", "mug"}


def test_the_index_maps_each_word_to_its_passages() -> None:
    index = build_index(PASSAGES)
    assert index["days"] == {1, 3}
    assert index["postage"] == {2}


def test_the_index_holds_the_heading_words() -> None:
    assert build_index(PASSAGES)["unused"] == {1}


def test_search_ranks_by_shared_words() -> None:
    index = build_index(PASSAGES)
    assert search(index, "Who pays return postage?") == [(2, 2), (1, 1)]


def test_a_tie_goes_to_the_earlier_passage() -> None:
    index = build_index(PASSAGES)
    assert search(index, "How many days?") == [(1, 1), (3, 1)]


def test_search_keeps_the_best_k() -> None:
    index = build_index(PASSAGES)
    assert search(index, "days postage", k=1) == [(1, 1)]


def test_a_question_with_no_known_word_finds_nothing() -> None:
    assert search(build_index(PASSAGES), "teapot lids?") == []


def test_the_returns_question_finds_unused_items_first() -> None:
    passages = read_all(DOCUMENTS)
    found = search(
        build_index(passages),
        "How many days do I have to return an unused mug?",
    )
    first = passages[found[0][0] - 1]
    assert (first.source, first.heading) == (
        "returns-policy.md",
        "Unused items",
    )


def test_other_words_for_the_same_thing_miss_the_passage() -> None:
    # The miss the lesson shows: "send a mug back" shares no word with
    # "Unused items", so keyword matching never returns it.
    passages = read_all(DOCUMENTS)
    found = search(build_index(passages), "How long can I send a mug back?")
    headings = []
    for number, _ in found:
        headings.append(passages[number - 1].heading)
    assert "Unused items" not in headings


def test_only_allowed_passages_are_counted_before_the_best_are_kept() -> None:
    passages = [
        Passage("a.md", "Refunds", "refunds take five days", META),
        Passage("b.md", "Refunds", "refunds for staff", META),
        Passage("c.md", "Mugs", "mugs and refunds", META),
    ]
    index = build_index(passages)
    assert [number for number, _ in search(index, "refunds", k=2)] == [1, 2]
    found = search(index, "refunds", k=2, allowed={1, 3})
    assert [number for number, _ in found] == [1, 3]
