from docqa.evaluate import Label
from docqa.ingest import Metadata, Passage
from docqa.synthetic import (
    build_prompt,
    draft_cases,
    kind_of,
    label_for,
    parse_questions,
    word_share,
)

PUBLIC = Metadata("Shipping", "2026-11-16", "", "public")
STAFF = Metadata("Staff handbook", "2025-02-10", "", "staff")
CHARGES = Passage(
    "shipping.html",
    "Delivery charges",
    "Delivery costs 4.90 euros in Portugal and 8.90 euros everywhere else.",
    PUBLIC,
)
OVERTIME = Passage(
    "staff-handbook.md", "Overtime", "Paid at 1.25 times the rate.", STAFF
)
TALK = "Live from the workshop: your questions"
GLAZE = Passage(
    "workshop-live-qa.md", TALK, "Every glaze we use is free of lead.", PUBLIC
)
OVEN = Passage(
    "workshop-live-qa.md", TALK, "Every mug can go in the dishwasher.", PUBLIC
)
STORE = [CHARGES, OVERTIME, GLAZE, OVEN]


def test_the_prompt_names_the_reader_and_holds_the_passage() -> None:
    prompt = build_prompt(OVERTIME, 3)
    assert prompt.startswith("Write 3 different questions that a member of")
    assert prompt.endswith(
        "<passage>\nOvertime\nPaid at 1.25 times the rate.\n</passage>"
    )
    assert "a customer" in build_prompt(CHARGES, 2)


def test_parse_drops_numbers_dashes_and_repeats() -> None:
    reply = "1. Who pays?\n- How much?\n\n2) Who pays?\n• Is it free?"
    assert parse_questions(reply) == ["Who pays?", "How much?", "Is it free?"]


def test_parse_splits_two_questions_on_one_line() -> None:
    reply = "How much is a mug? What does a teapot cost?"
    assert parse_questions(reply) == [
        "How much is a mug?",
        "What does a teapot cost?",
    ]


def test_word_share_counts_the_question_words_the_passage_holds() -> None:
    # "delivery" and "portugal" are in the passage; "much" is not, and
    # neither is "cost": the passage says "costs".
    question = "How much does delivery cost in Portugal?"
    assert word_share(question, CHARGES) == 0.5
    assert word_share("What is the?", CHARGES) == 0.0


def test_kind_of_guesses_from_the_passage_and_the_words() -> None:
    assert kind_of("How is overtime paid?", OVERTIME) == "staff"
    assert kind_of("Is the glaze safe?", GLAZE) == "transcript"
    assert kind_of("What does delivery cost in Portugal?", CHARGES) == "plain"
    assert kind_of("Is shipping free over 60?", CHARGES) == "reworded"


def test_a_passage_with_its_own_heading_needs_no_quote() -> None:
    assert label_for(CHARGES, STORE) == Label(
        "shipping.html", "Delivery charges", ""
    )


def test_a_shared_heading_gets_the_shortest_quote_that_tells_it_apart() -> (
    None
):
    # Both passages start "Every", so three words are the fewest.
    assert label_for(GLAZE, STORE).quote == "Every glaze we"


def test_draft_cases_label_each_question_with_its_passage() -> None:
    sent: list[str] = []

    def write(prompt: str) -> str:
        sent.append(prompt)
        return "1. How is overtime paid?\n2. Who agrees overtime?"

    cases = draft_cases(write, OVERTIME, STORE, 2)
    assert sent == [build_prompt(OVERTIME, 2)]
    assert cases == [
        {
            "question": "How is overtime paid?",
            "kind": "staff",
            "reader": "staff",
            "passages": [
                {"source": "staff-handbook.md", "heading": "Overtime"}
            ],
            "must": [],
        },
        {
            "question": "Who agrees overtime?",
            "kind": "staff",
            "reader": "staff",
            "passages": [
                {"source": "staff-handbook.md", "heading": "Overtime"}
            ],
            "must": [],
        },
    ]


def test_draft_cases_give_a_quote_under_a_shared_heading() -> None:
    cases = draft_cases(lambda prompt: "Is it safe?", GLAZE, STORE, 1)
    assert cases[0]["passages"] == [
        {
            "source": "workshop-live-qa.md",
            "heading": TALK,
            "quote": "Every glaze we",
        }
    ]
    assert "reader" not in cases[0]
