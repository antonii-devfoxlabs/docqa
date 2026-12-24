from docqa.cost import TokenTally, counting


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
