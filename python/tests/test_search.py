import math
from pathlib import Path

import pytest
from helpers import read_all

from docqa.ingest import Metadata, Passage
from docqa.search import (
    K1,
    B,
    bm25_search,
    build_bm25,
    build_index,
    fuse,
    search,
    terms,
    word_score,
    words,
)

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
        "How many days do I have to return an unused mug for any reason?",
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


def test_terms_keep_repeats_in_order() -> None:
    assert terms("A mug, a MUG and the lid") == ["mug", "mug", "lid"]


def test_the_bm25_index_counts_each_word_in_each_passage() -> None:
    index = build_bm25(PASSAGES)
    assert index.postings["days"] == {1: 1, 3: 1}
    # The heading counts too: "Return postage" and "postage" in the text.
    assert index.postings["postage"] == {2: 2}
    assert index.lengths == [6, 4, 6]
    assert index.average == pytest.approx(16 / 3)


def test_a_rare_word_weighs_more_than_a_common_one() -> None:
    index = build_bm25(PASSAGES)
    # "postage" is in one passage of three, "days" in two.
    assert index.idf("postage") == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert index.idf("days") == pytest.approx(math.log(1 + 1.5 / 2.5))
    assert index.idf("postage") > index.idf("days")


def test_idf_never_drops_below_zero() -> None:
    # A word every passage holds tells nothing apart, and must not make a
    # passage score lower than one without it.
    passages = [
        Passage("a.md", "Mugs", "mugs", META),
        Passage("b.md", "Mugs", "mugs", META),
    ]
    assert 0 < build_bm25(passages).idf("mugs") < 0.2


def test_each_repeat_adds_less_than_the_one_before() -> None:
    gains = [
        word_score(count, 10, 10.0, 1.0)
        - word_score(count - 1, 10, 10.0, 1.0)
        for count in range(1, 6)
    ]
    assert gains == sorted(gains, reverse=True)
    # However often a word is said, it adds less than idf * (K1 + 1).
    assert word_score(1000, 10, 10.0, 1.0) < K1 + 1


def test_a_passage_of_average_length_scores_idf_for_one_word() -> None:
    assert word_score(1, 10, 10.0, 2.0) == pytest.approx(2.0)


def test_a_longer_passage_scores_less_for_the_same_count() -> None:
    short = word_score(1, 5, 10.0, 1.0)
    long = word_score(1, 20, 10.0, 1.0)
    assert short > 1 > long
    assert B == 0.75


def test_bm25_ranks_the_rare_word_first() -> None:
    passages = [
        Passage("a.md", "Mugs", "mugs mugs and more mugs", META),
        Passage("b.md", "Swaps", "we swap mugs", META),
        Passage("c.md", "Lids", "mugs with lids", META),
    ]
    found = bm25_search(build_bm25(passages), "Can I swap a mug or mugs?")
    assert [number for number, _ in found] == [2, 1, 3]


def test_bm25_leaves_out_passages_with_no_shared_word() -> None:
    found = bm25_search(build_bm25(PASSAGES), "Who pays return postage?")
    assert [number for number, _ in found] == [2, 1]
    assert bm25_search(build_bm25(PASSAGES), "teapot lids?") == []


def test_bm25_counts_a_word_asked_twice_once() -> None:
    index = build_bm25(PASSAGES)
    once = bm25_search(index, "postage")
    twice = bm25_search(index, "postage postage")
    assert once == twice


def test_bm25_scores_only_allowed_passages() -> None:
    passages = [
        Passage("a.md", "Refunds", "refunds take five days", META),
        Passage("b.md", "Refunds", "refunds for staff", META),
        Passage("c.md", "Mugs", "mugs and refunds", META),
    ]
    index = build_bm25(passages)
    everyone = bm25_search(index, "refunds", k=2)
    assert [number for number, _ in everyone] == [2, 1]
    found = bm25_search(index, "refunds", k=2, allowed={1, 3})
    assert [number for number, _ in found] == [1, 3]


def test_bm25_finds_exchanges_first_for_the_swap_question() -> None:
    # The model miss of Module 6: E5 puts this passage's chunk 34th, and
    # counting shared words puts it third, behind the workshop talk.
    passages = read_all(DOCUMENTS)
    question = "Can I swap a mug for one in a different colour?"
    first = bm25_search(build_bm25(passages), question)[0][0]
    assert passages[first - 1].heading == "Exchanges"
    shared = search(build_index(passages), question)
    assert passages[shared[0][0] - 1].heading != "Exchanges"


def test_fuse_gives_each_place_1_over_k_plus_place() -> None:
    fused = fuse([[7, 3], [3]])
    assert [number for number, _ in fused] == [3, 7]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][1] == pytest.approx(1 / 61)


def test_fuse_ranks_what_both_lists_hold_above_one_lists_first() -> None:
    # The swap question: Exchanges is BM25's first and E5's 24th; the
    # workshop talk is E5's first and BM25's second.
    by_meaning = [120, *range(1, 23), 84]
    by_words = [84, 120]
    fused = fuse([by_meaning, by_words])
    assert fused[0][0] == 120
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert dict(fused)[84] == pytest.approx(1 / 84 + 1 / 61)


def test_fuse_merges_by_place_whatever_the_scores_were() -> None:
    # Only places go in, so the same order gives the same result.
    assert fuse([[5, 6, 7]]) == fuse([[5, 6, 7], []])


def test_fuse_keeps_the_first_lists_order_on_a_tie() -> None:
    # 9 is first in one list, 4 first in the other: the same points.
    assert [number for number, _ in fuse([[9], [4]])] == [9, 4]
    assert [number for number, _ in fuse([[4], [9]])] == [4, 9]


def test_a_smaller_k_lets_the_first_place_count_for_more() -> None:
    # 1 is first in one list only; 2 is second in both.
    assert fuse([[1, 2], [3, 2]], k=60)[0][0] == 2
    assert fuse([[1, 2], [3, 2]], k=0)[0][0] == 1
