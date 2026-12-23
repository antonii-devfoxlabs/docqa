from docqa.answers import DECLINE
from docqa.cutoff import FLOOR
from docqa.declines import (
    ANSWERED,
    LIKELY,
    NO_ANSWER,
    NOT_USED,
    NOTHING_FOUND,
    Extract,
    extract,
    kind_of,
    reply,
    shown,
)
from docqa.ingest import Metadata, Passage

META = Metadata("Shipping", "2026-11-16", "", "public")
PICKUP = Passage(
    "shipping.html",
    "Delivery to a pickup point",
    "You can choose a pickup point instead of your home address.\n"
    "It holds the parcel for 7 days. Delivery there costs the same.",
    META,
)
STAFF = Passage(
    "staff-handbook.md",
    "Discounts for staff",
    "Staff get 30 percent off everything in the shop.",
    META,
)


def by_words(pairs: list[tuple[str, str]]) -> list[float]:
    """A stand-in for the reranker: how many of the question's words the
    text holds, as a share of them."""
    scores = []
    for question, text in pairs:
        asked = set(question.lower().strip("?").split())
        scores.append(len(asked & set(text.lower().split())) / len(asked))
    return scores


def never(pairs: list[tuple[str, str]]) -> list[float]:
    raise AssertionError("the reranker should not be asked")


def test_under_the_floor_is_nothing_found_whatever_the_answer() -> None:
    assert kind_of("You have 7 days. [1]", FLOOR / 2) == NOTHING_FOUND
    assert kind_of(f"{DECLINE}.", FLOOR / 2) == NOTHING_FOUND


def test_an_answer_that_does_not_decline_is_answered() -> None:
    assert kind_of("You have 7 days. [1]", FLOOR) == ANSWERED
    assert kind_of("You have 7 days. [1]", 0.99) == ANSWERED


def test_a_decline_is_not_used_from_likely_on_and_no_answer_below() -> None:
    assert kind_of(f"{DECLINE}.", LIKELY) == NOT_USED
    assert kind_of(f"{DECLINE}.", 0.3847) == NO_ANSWER
    assert kind_of(f"{DECLINE}.", FLOOR) == NO_ANSWER


def test_extract_takes_the_best_sentence_and_the_one_after_it() -> None:
    found = extract(
        "How many days does a pickup point hold the parcel?",
        [STAFF, PICKUP],
        by_words,
    )
    assert found == Extract(
        2,
        "shipping.html",
        "Delivery to a pickup point",
        "It holds the parcel for 7 days. Delivery there costs the same.",
    )


def test_extract_reads_each_sentence_with_its_heading() -> None:
    read: list[tuple[str, str]] = []

    def keep(pairs: list[tuple[str, str]]) -> list[float]:
        read.extend(pairs)
        return [0.0] * len(pairs)

    extract("How long?", [PICKUP], keep)
    assert read[1] == (
        "How long?",
        "Delivery to a pickup point\nIt holds the parcel for 7 days.",
    )


def test_extract_of_passages_with_no_sentence_is_none() -> None:
    assert extract("How long?", [], by_words) is None


def test_nothing_found_asks_the_reranker_nothing() -> None:
    replied = reply("Do you sell coffee?", "", FLOOR / 2, [PICKUP], never)
    assert replied.kind == NOTHING_FOUND
    assert DECLINE in replied.text


def test_an_answer_is_kept_as_it_is() -> None:
    answer = "It holds the parcel for 7 days. [1]"
    replied = reply("How long?", answer, 0.9, [PICKUP], never)
    assert (replied.kind, replied.text) == (ANSWERED, answer)


def test_a_decline_under_likely_says_the_passages_do_not_answer() -> None:
    replied = reply(
        "Can I reserve one?", f"{DECLINE}.", 0.38, [PICKUP], never
    )
    assert replied.kind == NO_ANSWER
    assert DECLINE in replied.text


def test_a_decline_from_likely_on_shows_the_passages_words() -> None:
    replied = reply(
        "How many days does a pickup point hold the parcel?",
        f"{DECLINE}.",
        0.97,
        [PICKUP],
        by_words,
    )
    assert replied.kind == NOT_USED
    assert replied.extract is not None
    assert replied.text == shown(replied.extract)
    assert replied.text == (
        "Passage 1 seems to answer this, in its own words:\n"
        '[1] shipping.html, Delivery to a pickup point: "It holds the parcel'
        ' for 7 days. Delivery there costs the same."'
    )
    # The reader sees an answer, not the way out.
    assert DECLINE not in replied.text


def test_not_used_with_no_sentence_to_show_is_no_answer() -> None:
    empty = Passage("notes.md", "Notes", "", META)
    replied = reply("How long?", f"{DECLINE}.", 0.97, [empty], by_words)
    assert replied.kind == NO_ANSWER
