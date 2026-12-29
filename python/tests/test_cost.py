import pytest

from docqa.cost import (
    PRICES,
    OwnCost,
    Price,
    TokenTally,
    bought,
    break_even,
    counting,
    most_questions,
    power_cost,
    question_cost,
    rented,
)
from docqa.providers import HOSTED


def words(text: str) -> int:
    return len(text.split())


def test_counting_adds_every_call_and_returns_the_reply() -> None:
    def ask(system: str, prompt: str) -> str:
        return "Reason: fine.\nGrade: yes"

    tally = TokenTally()
    counted = counting(ask, words, tally)
    assert counted("You grade answers.", "Is it correct?") == (
        "Reason: fine.\nGrade: yes"
    )
    counted("You grade answers.", "Is it faithful to the passages?")
    # Sent: the system prompt and the prompt; got back: the reply.
    assert tally == TokenTally(calls=2, sent=3 + 3 + 3 + 6, received=8)


def test_a_question_costs_what_it_reads_and_what_it_writes() -> None:
    price = Price("a-model", read=0.10, written=0.50)
    # 1,000 tokens read at 0.10 a million, 200 written at 0.50.
    assert question_cost(price, 1000, 200) == pytest.approx(0.0002)


def test_your_own_server_costs_the_same_however_little_it_does() -> None:
    own = OwnCost(
        computer=bought(720, 36), power=power_cost(100, 0.20), people=50
    )
    assert own.computer == 20
    assert own.power == pytest.approx(14.6)
    assert own.total == pytest.approx(84.6)
    assert rented(0.50) == 365


def test_break_even_is_where_both_bills_are_the_same() -> None:
    price = Price("a-model", read=0.10, written=0.50)
    a_question = question_cost(price, 1000, 200)
    questions = break_even(OwnCost(100, 0, 0), a_question)
    assert questions * a_question == pytest.approx(100)


def test_a_server_that_never_rests_has_a_most() -> None:
    # 10 tokens a second, 20 an answer: one answer every 2 seconds.
    assert most_questions(10, 20) == 730 * 3600 / 2


def test_there_is_a_price_for_every_hosted_model_docqa_asks() -> None:
    assert {price.model for price in PRICES} == set(HOSTED.values())
