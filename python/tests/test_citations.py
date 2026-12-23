from docqa.citations import (
    FOUND,
    NO_PASSAGE,
    NO_SOURCE,
    NO_SUPPORT,
    NOT_FOUND,
    NOT_IN_PASSAGE,
    QUOTED,
    Citation,
    Claim,
    check,
    check_answer,
    claim_text,
    find_claims,
    lines_joined,
    locate,
    plain,
    sentences,
    supports,
)
from docqa.generate import CITE, INSTRUCTION, QUOTE, QUOTED_INSTRUCTION
from docqa.ingest import Metadata, Passage

META = Metadata("Returns policy", "2026-12-01", "", "public")
GIVEN = [
    Passage(
        "returns-policy.md",
        "Unused items",
        "You can return an unused item within 60 days of delivery.",
        META,
    ),
    Passage(
        "gift-cards.md",
        "How long a gift card lasts",
        "A gift card lasts three years from the day you buy it.",
        META,
    ),
]


def test_the_quoted_instruction_changes_only_the_citation_rule() -> None:
    assert CITE in INSTRUCTION
    assert QUOTED_INSTRUCTION == INSTRUCTION.replace(CITE, QUOTE)
    assert "exact words" in QUOTED_INSTRUCTION
    assert "I don't know" in QUOTED_INSTRUCTION


def test_a_claim_ends_where_its_citations_end() -> None:
    answer = (
        'Returns take 60 days [1] "within 60 days of delivery". A gift'
        ' card lasts three years [2] "three years".'
    )
    claims = find_claims(answer)
    assert [claim_text(claim) for claim in claims] == [
        "Returns take 60 days.",
        "A gift card lasts three years.",
    ]
    assert claims[0].citations == [Citation(1, "within 60 days of delivery")]
    assert claims[1].citations == [Citation(2, "three years")]


def test_two_citations_in_a_row_belong_to_one_claim() -> None:
    claims = find_claims("It is free [1] [2].")
    assert len(claims) == 1
    assert [citation.number for citation in claims[0].citations] == [1, 2]
    assert claims[0].citations[0].quote == ""


def test_text_after_the_last_citation_is_a_claim_with_no_source() -> None:
    claims = find_claims('Within 60 days [1] "60 days". Shipping is free.')
    assert claims[-1] == Claim("Shipping is free.", [])


def test_an_answer_with_no_citation_is_one_claim_with_no_source() -> None:
    assert find_claims("Yes, we hire potters.") == [
        Claim("Yes, we hire potters.", [])
    ]


def test_curly_quotation_marks_count_as_quotes() -> None:
    claims = find_claims("Three years [2] “three years from the day”.")
    assert claims[0].citations == [Citation(2, "three years from the day")]


def test_plain_ignores_case_markdown_spaces_and_end_marks() -> None:
    assert plain("  Within **60 days** of\ndelivery. ") == (
        "within 60 days of delivery"
    )
    assert plain("You’re") == "you're"


def test_supports_needs_every_number_of_the_claim_in_the_quote() -> None:
    assert supports("You have 60 days", "within 60 days of delivery")
    assert not supports("You have 30 days", "within 60 days of delivery")


def test_supports_needs_a_word_shared_with_the_quote() -> None:
    assert not supports(
        "There is no discount for students", "within 60 days of delivery"
    )


def test_supports_cannot_see_a_claim_turned_around() -> None:
    # The limit of a word check: "not" is a stop word to nobody here, but
    # the claim still shares "return" and "unused" with the quote.
    assert supports(
        "You cannot return an unused item",
        "You can return an unused item",
    )


def test_check_gives_each_verdict() -> None:
    def verdict(text: str, number: int, quote: str) -> str:
        return check(Claim(text, [Citation(number, quote)]), GIVEN, []).said

    assert check(Claim("Yes.", []), GIVEN, []).said == NO_SOURCE
    assert verdict("60 days", 3, "within 60 days") == NO_PASSAGE
    assert verdict("Students get a discount", 1, "") == NOT_FOUND
    assert verdict("60 days", 2, "within 60 days") == NOT_IN_PASSAGE
    assert verdict("30 days", 1, "within 60 days") == NO_SUPPORT
    assert verdict("60 days", 1, "") == FOUND
    assert verdict("60 days", 1, "Within 60 days") == QUOTED


def test_check_keeps_a_claim_when_one_of_its_citations_passes() -> None:
    claim = Claim(
        "60 days",
        [Citation(2, "within 60 days"), Citation(1, "within 60 days")],
    )
    assert check(claim, GIVEN, []).said == QUOTED


def test_check_answer_drops_the_claims_that_fail() -> None:
    answer = (
        'Returns take 60 days [1] "within 60 days of delivery". Shipping'
        " is free."
    )
    checked = check_answer(answer, GIVEN)
    assert [verdict.said for _, verdict in checked.claims] == [
        QUOTED,
        NO_SOURCE,
    ]
    # The kept claim keeps its passage number; its quote is shown apart.
    assert checked.shown == "Returns take 60 days. [1]"
    assert checked.claims[0][1].words == "within 60 days of delivery"


def test_check_answer_declines_when_no_claim_is_left() -> None:
    answer = "There is no mention of a discount for students. [1]"
    checked = check_answer(answer, GIVEN)
    assert [verdict.said for _, verdict in checked.claims] == [NOT_FOUND]
    assert checked.shown == "I don't know."


def test_check_answer_leaves_a_decline_as_it_is() -> None:
    checked = check_answer("I don't know.", GIVEN)
    assert checked.claims == []
    assert checked.shown == "I don't know."


def test_citations_before_a_sentence_belong_to_its_words() -> None:
    answer = '[1] "within 60 days of delivery" You have 60 days.'
    assert find_claims(answer) == [
        Claim(
            answer,
            [Citation(1, "within 60 days of delivery")],
        )
    ]
    checked = check_answer(answer, GIVEN)
    assert [verdict.said for _, verdict in checked.claims] == [QUOTED]


def test_a_claim_made_of_its_quote_alone_is_supported_when_found() -> None:
    answer = '[1] "You can return an unused item within 60 days of delivery."'
    checked = check_answer(answer, GIVEN)
    assert [verdict.said for _, verdict in checked.claims] == [QUOTED]


# A section as the documents hold it: each sentence wrapped over lines.
WRAPPED = Passage(
    "order-problems.md",
    "An item arrived broken",
    "The shop sends a new item within\n3 working days. You do not need\n"
    "to send the broken item back.\n\n- Keep the box.\n- Keep the photos.",
    META,
)


def test_a_sentence_wrapped_over_lines_stays_one_sentence() -> None:
    assert sentences(WRAPPED) == [
        "The shop sends a new item within 3 working days.",
        "You do not need to send the broken item back.",
        "- Keep the box.",
        "- Keep the photos.",
    ]


def test_a_wrapped_line_starting_with_a_number_is_no_list() -> None:
    # returns-policy.md wraps "...within 30 days of delivery, not" before
    # "60. They must be unused". A number and a full stop at the start of
    # a line is a numbered list only after another item, or from 1.
    text = (
        "Items bought in a sale can be returned within 30 days of"
        " delivery, not\n60. They must be unused.\n\n1. Pack it.\n2. Send it."
    )
    assert lines_joined(text) == [
        "Items bought in a sale can be returned within 30 days of"
        " delivery, not 60. They must be unused.",
        "1. Pack it.",
        "2. Send it.",
    ]
    passage = Passage("returns-policy.md", "Sale items", text, META)
    assert sentences(passage)[:2] == [
        "Items bought in a sale can be returned within 30 days of"
        " delivery, not 60.",
        "They must be unused.",
    ]


def test_locate_finds_a_wrapped_sentence_whole() -> None:
    assert (
        locate("You do not need to send it back.", WRAPPED)
        == "You do not need to send the broken item back."
    )
