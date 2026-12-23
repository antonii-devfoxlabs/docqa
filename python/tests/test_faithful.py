from docqa.faithful import (
    CHECK_TOKENS,
    SPLIT_TOKENS,
    SYSTEM,
    Checked,
    check_answer,
    check_prompt,
    faithful,
    read_claims,
    read_verdict,
    split_prompt,
    supported_share,
)
from docqa.ingest import Metadata, Passage

META = Metadata("Returns policy", "2026-12-01", "", "public")
POSTAGE = Passage(
    source="returns-policy.md",
    heading="Return postage",
    text="For an unused item you no longer want, you pay the return "
    "postage. For broken and wrong items, the shop pays.",
    meta=META,
)


def test_read_claims_takes_each_dash_line() -> None:
    reply = (
        "Claims:\n- You pay the postage for an unused item.\n"
        "  - The shop pays for a broken item.\nThat is all."
    )
    assert read_claims(reply) == [
        "You pay the postage for an unused item.",
        "The shop pays for a broken item.",
    ]


def test_read_claims_reads_none_as_no_claims() -> None:
    assert read_claims("- none") == []
    assert read_claims("- None") == []
    assert read_claims("I cannot list any.") == []


def test_read_verdict_reads_only_the_verdict_line() -> None:
    reply = (
        "Reason: the claim is not supported by any passage.\n"
        "Verdict: not stated"
    )
    assert read_verdict(reply) == "not stated"
    assert read_verdict("Reason: x\n**Verdict:** Contradicted") == (
        "contradicted"
    )
    assert read_verdict("Reason: x\nVerdict: supported") == "supported"


def test_read_verdict_gives_none_without_a_verdict_line() -> None:
    assert read_verdict("Reason: it is supported by [1].") is None
    assert read_verdict("Verdict: unclear") is None


def test_the_prompts_hold_the_answer_the_claim_and_the_passages() -> None:
    split = split_prompt("Who pays?", "You pay. [1]")
    assert split.startswith("List the claims this answer makes")
    assert split.endswith(
        "Question: Who pays?\nAnswer:\n<answer>\nYou pay. [1]\n</answer>"
    )
    check = check_prompt("You pay the postage.", [POSTAGE])
    assert check.startswith("Is the claim supported by the passages below?")
    assert (
        "[1] returns-policy.md, Returns policy, 2026-12-01\n"
        "Return postage\nFor an unused" in check
    )
    assert check.endswith("Claim: You pay the postage.")


def test_check_answer_splits_once_then_checks_each_claim() -> None:
    asked: list[tuple[str, str, int]] = []

    def ask(system: str, prompt: str, tokens: int) -> str:
        asked.append((system, prompt, tokens))
        if prompt.startswith("List the claims"):
            return (
                "- You pay the postage for an unused item.\n"
                "- Returns are free in Portugal."
            )
        if "Portugal" in prompt:
            return "Reason: no passage names Portugal.\nVerdict: not stated"
        return "Reason: passage 1 says so.\nVerdict: supported"

    checked = check_answer("Who pays?", "an answer", [POSTAGE], ask)
    assert [claim.verdict for claim in checked] == [
        "supported",
        "not stated",
    ]
    assert checked[1].claim == "Returns are free in Portugal."
    assert [tokens for _, _, tokens in asked] == [
        SPLIT_TOKENS,
        CHECK_TOKENS,
        CHECK_TOKENS,
    ]
    assert {system for system, _, _ in asked} == {SYSTEM}


def test_an_answer_with_no_claims_needs_no_check() -> None:
    def ask(system: str, prompt: str, tokens: int) -> str:
        assert prompt.startswith("List the claims"), "nothing to check"
        return "- none"

    assert check_answer("Brazil?", "I don't know.", [POSTAGE], ask) == []


def claims(*verdicts: str | None) -> list[Checked]:
    return [
        Checked(f"claim {number}", "", verdict)
        for number, verdict in enumerate(verdicts)
    ]


def test_faithful_needs_every_claim_supported() -> None:
    assert faithful(claims("supported", "supported")) is True
    assert faithful(claims("supported", "not stated")) is False
    assert faithful(claims("contradicted")) is False
    # No claims: nothing false is said.
    assert faithful([]) is True


def test_faithful_gives_none_when_a_verdict_is_missing() -> None:
    assert faithful(claims("supported", None)) is None
    assert faithful(claims("contradicted", None)) is None


def test_supported_share_is_none_without_claims() -> None:
    assert supported_share(claims("supported", "not stated")) == 0.5
    assert supported_share(claims("supported")) == 1.0
    assert supported_share([]) is None
