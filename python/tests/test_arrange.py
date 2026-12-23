from docqa.arrange import (
    BEST_FIRST,
    BEST_IN_THE_MIDDLE,
    BEST_LAST,
    KEEP,
    LAYOUTS,
    Layout,
    compress,
    in_order,
    laid_out,
)
from docqa.ingest import Metadata, Passage

META = Metadata("Live from the workshop", "2026-11-12", "", "public")
TALK = Passage(
    "workshop-live-qa.md",
    "Live from the workshop: your questions",
    "Somebody types: can you paint my name on a mug? I am sorry, but no. "
    "We tried names for a few months. So we stopped. Write to support.",
    META,
)

# The reranker's scores for the talk's sentences against "Can you paint
# my name on a mug?", rounded from a real run (23 December 2026): the
# sentence that repeats the question scores highest, and the answer,
# read alone, scores almost nothing.
TALK_SCORES = {
    "Somebody types: can you paint my name on a mug?": 1.0,
    "I am sorry, but no.": 0.0,
    "We tried names for a few months.": 0.84,
    "So we stopped.": 0.001,
    "Write to support.": 0.0,
}


def passage(name: str, text: str = "One sentence.") -> Passage:
    return Passage(f"{name}.md", name, text, META)


def scored_by_table(pairs: list[tuple[str, str]]) -> list[float]:
    """A stand-in for the reranker that looks each sentence up in
    TALK_SCORES; a sentence it does not know scores 0."""
    return [TALK_SCORES.get(text.split("\n", 1)[1], 0.0) for _, text in pairs]


def test_best_first_keeps_the_rerankers_order() -> None:
    found = [passage("a"), passage("b"), passage("c")]
    assert in_order(found, BEST_FIRST) == found


def test_best_last_turns_the_list_round() -> None:
    found = [passage("a"), passage("b"), passage("c")]
    assert [p.heading for p in in_order(found, BEST_LAST)] == ["c", "b", "a"]


def test_best_in_the_middle_keeps_the_rest_in_order_around_it() -> None:
    found = [passage(name) for name in "abcdefghij"]
    headings = [p.heading for p in in_order(found, BEST_IN_THE_MIDDLE)]
    assert headings == list("bcdeafghij")
    assert headings.index("a") == 4


def test_in_order_does_not_change_the_list_it_was_given() -> None:
    found = [passage("a"), passage("b")]
    in_order(found, BEST_LAST)
    assert [p.heading for p in found] == ["a", "b"]


def test_compress_keeps_a_kept_sentence_and_the_one_after_it() -> None:
    question = "Can you paint my name on a mug?"
    [cut] = compress(question, [TALK], scored_by_table)
    assert cut.text.splitlines() == [
        "Somebody types: can you paint my name on a mug?",
        "I am sorry, but no.",
        "We tried names for a few months.",
        "So we stopped.",
    ]


def test_compress_with_no_sentence_after_loses_the_answer() -> None:
    # The mistake the lesson shows: each sentence judged alone. The
    # question is kept, and its answer, "no", is cut.
    question = "Can you paint my name on a mug?"
    [cut] = compress(question, [TALK], scored_by_table, after=0)
    assert "I am sorry, but no." not in cut.text
    assert cut.text.splitlines()[0].startswith("Somebody types")


def test_compress_keeps_the_best_sentence_when_none_reaches_keep() -> None:
    low = passage("low", "First one. Second one.")

    def scores(pairs: list[tuple[str, str]]) -> list[float]:
        return [KEEP / 10, KEEP / 2][: len(pairs)]

    [cut] = compress("Anything?", [low], scores, after=0)
    assert cut.text == "Second one."


def test_compress_keeps_the_file_heading_and_date() -> None:
    [cut] = compress("Can you paint my name?", [TALK], scored_by_table)
    assert (cut.source, cut.heading, cut.meta) == (
        TALK.source,
        TALK.heading,
        TALK.meta,
    )


def test_compress_reads_the_heading_with_each_sentence_in_one_call() -> None:
    calls: list[list[tuple[str, str]]] = []

    def scores(pairs: list[tuple[str, str]]) -> list[float]:
        calls.append(pairs)
        return [1.0] * len(pairs)

    compress("How long?", [passage("a", "One. Two."), passage("b")], scores)
    assert len(calls) == 1
    assert calls[0][0] == ("How long?", "a\nOne.")
    assert len(calls[0]) == 3


def test_compress_leaves_a_passage_with_no_sentence_as_it_is() -> None:
    empty = passage("empty", "")
    assert compress("Anything?", [empty], scored_by_table) == [empty]


def test_layout_names_say_how_many_and_how() -> None:
    assert Layout(3).name == "3, best first"
    assert Layout(10, BEST_IN_THE_MIDDLE).name == "10, best in the middle"
    assert Layout(30, compressed=True).name == "30, compressed"


def test_docqas_own_layout_comes_first() -> None:
    assert LAYOUTS[0] == Layout(3)
    assert len(set(LAYOUTS)) == len(LAYOUTS)


def test_laid_out_takes_the_first_passages_then_orders_them() -> None:
    found = [passage(name) for name in "abcde"]
    given = laid_out("Q?", found, Layout(3, BEST_LAST), scored_by_table)
    assert [p.heading for p in given] == ["c", "b", "a"]


def test_laid_out_compresses_when_the_layout_says_so() -> None:
    question = "Can you paint my name on a mug?"
    given = laid_out(
        question, [TALK], Layout(3, compressed=True), scored_by_table
    )
    assert given[0].text.count("\n") == 3
