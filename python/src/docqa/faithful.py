"""Faithfulness, claim by claim. A model splits an answer into its
claims, then checks each claim on its own against the passages DocQA
sent: supported, contradicted, or not stated. The answer is faithful
when every claim is supported. Unlike one grade for the whole answer,
this says which claim is not in the passages, and why."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from docqa.generate import numbered_passages
from docqa.ingest import Passage

SYSTEM = (
    "You check answers that DocQA, a shop's question-answering assistant,"
    " gave to its customers. You follow the instructions you are given"
    " exactly, and nothing else."
)

# The worked example is made up: no case in evals/ asks about it, so
# the splitter cannot copy an answer it will be graded on.
SPLIT = (
    "List the claims this answer makes, one per line, each line starting"
    ' with "- ". A claim is one fact that is true or false on its own.'
    " Write each claim as a sentence that can be read alone, without"
    ' passage numbers. "[2] states that X" claims X. Leave out remarks'
    " about the passages, and saying that it does not know: they claim"
    " nothing. Add nothing the answer does not say, and list a fact once."
    " If the answer claims nothing, write a single line: - none"
    "\n\nAn example. Answer: Yes, the mug is safe in the microwave. [1]"
    " says that its glaze holds no metal. [2] does not mention ovens. I"
    " don't know whether it fits in a dishwasher.\nClaims:\n- The mug is"
    " safe in the microwave.\n- The mug's glaze holds no metal."
)
# A list of claims is longer than a grade.
SPLIT_TOKENS = 300

CHECK = (
    "Is the claim supported by the passages below? Read only these"
    " passages, not what you know."
    " supported: a passage states it, in any words, or it follows"
    " directly from what a passage states. If one passage states it and"
    " another disagrees, it is still supported: which passage is right"
    " is another question."
    " contradicted: no passage states it, and a passage states something"
    " that rules it out."
    " not stated: no passage states it or rules it out. A claim that adds"
    " a detail no passage states is not stated."
    "\nReply in exactly two lines:"
    "\nReason: one sentence on what decides the verdict"
    "\nVerdict: supported, contradicted or not stated"
)
CHECK_TOKENS = 120

VERDICTS = ("supported", "contradicted", "not stated")

# Sends a system prompt and a prompt, with the most tokens the reply may
# take, and returns the reply.
Ask = Callable[[str, str, int], str]


def split_prompt(question: str, answer: str) -> str:
    """The prompt that asks for an answer's claims."""
    return (
        f"{SPLIT}\n\nQuestion: {question}\n"
        f"Answer:\n<answer>\n{answer}\n</answer>"
    )


def read_claims(reply: str) -> list[str]:
    """The claims in a reply, one per line that starts with "- "; none
    when the only line is "- none"."""
    claims = [
        line.strip()[2:].strip()
        for line in reply.splitlines()
        if line.strip().startswith("- ")
    ]
    return [claim for claim in claims if claim.lower() != "none"]


def check_prompt(claim: str, sent: list[Passage]) -> str:
    """The prompt that checks one claim against the passages sent, shown
    as DocQA's own prompt showed them: number, file, title and date,
    then heading and text."""
    return (
        f"{CHECK}\n\nPassages DocQA sent:\n{numbered_passages(sent)}"
        f"\n\nClaim: {claim}"
    )


def read_verdict(reply: str) -> str | None:
    """The verdict from the reply's last Verdict line; None when it has
    none. Only that line counts: a reason saying "not supported" holds
    the word "supported"."""
    pattern = r"^\W*verdict\W*\s*(supported|contradicted|not stated)\b"
    found = re.findall(pattern, reply, re.I | re.M)
    return found[-1].lower() if found else None


@dataclass(frozen=True)
class Checked:
    """One claim, the checker's reply about it, and the verdict code
    read from the reply."""

    claim: str
    reply: str
    verdict: str | None


def check_answer(
    question: str, answer: str, sent: list[Passage], ask: Ask
) -> list[Checked]:
    """Split the answer into claims, then check each claim on its own
    against the passages sent: one call to split, one per claim."""
    claims = read_claims(
        ask(SYSTEM, split_prompt(question, answer), SPLIT_TOKENS)
    )
    checked = []
    for claim in claims:
        reply = ask(SYSTEM, check_prompt(claim, sent), CHECK_TOKENS)
        checked.append(Checked(claim, reply, read_verdict(reply)))
    return checked


def faithful(checked: list[Checked]) -> bool | None:
    """Every claim supported; None when a verdict is missing. An answer
    with no claims, such as "I don't know.", claims nothing false, so it
    is faithful."""
    verdicts = [claim.verdict for claim in checked]
    if None in verdicts:
        return None
    return all(verdict == "supported" for verdict in verdicts)


def supported_share(checked: list[Checked]) -> float | None:
    """The share of claims that are supported, from 0 to 1; None for an
    answer with no claims, which has no share to give."""
    if not checked:
        return None
    supported = sum(claim.verdict == "supported" for claim in checked)
    return supported / len(checked)
