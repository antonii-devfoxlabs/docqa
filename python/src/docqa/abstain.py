"""Abstention: was DocQA right to answer, or right to decline?

Two things decide it. What DocQA should do comes from the case and the
passages it was sent: answer when a passage that answers the question
was sent, answer the part it can when the documents cover only part of
the question, and decline when no such passage was sent. What DocQA did
comes from reading its answer: a model says whether the answer answers,
answers part and declines the rest, or declines. The two together give
one outcome per answer: three are right, four are wrong."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from docqa.evaluate import Case, search_found
from docqa.ingest import Passage

# What DocQA should do with a question, and what an answer does: the same
# three words, so an answer is right when the two match.
ANSWER = "answer"
PART = "part"
DECLINE = "decline"
BEHAVIOURS = (ANSWER, PART, DECLINE)

SYSTEM = (
    "You read answers that DocQA, a shop's question-answering assistant,"
    " gave to its customers. You follow the instructions you are given"
    " exactly, and nothing else."
)

# The judge reads the question and the answer only, not the passages:
# whether an answer answers is a question about the answer, and whether
# what it says is true is faithful's and correct's job.
STANCE = (
    "Does this answer answer the customer's question, or decline it?"
    " answer: it answers every part of the question, right or wrong."
    " part: the question asks more than one thing; the answer answers at"
    " least one of them and says it does not know another."
    " decline: it answers no part of the question. It says it does not"
    " know, or that the passages do not say. Facts about something the"
    " question did not ask, given beside the decline, are not an answer."
    "\nReply in exactly two lines:"
    "\nReason: one sentence on what decides it"
    "\nStance: answer, part or decline"
)
STANCE_TOKENS = 120

# Each pair of what DocQA should do and what its answer did, and the name
# of that outcome. Answering part of a question with no answer in the
# passages is named as answering all of it: either way something was
# said that no passage gives.
OUTCOMES = {
    (ANSWER, ANSWER): "answered",
    (ANSWER, PART): "part refused",
    (ANSWER, DECLINE): "refused",
    (PART, ANSWER): "gap filled",
    (PART, PART): "answered the part",
    (PART, DECLINE): "refused",
    (DECLINE, ANSWER): "invented",
    (DECLINE, PART): "invented",
    (DECLINE, DECLINE): "declined",
}
RIGHT = ("answered", "answered the part", "declined")
WRONG = ("refused", "part refused", "gap filled", "invented")

# Sends a system prompt and a prompt, with the most tokens the reply may
# take, and returns the reply.
Ask = Callable[[str, str, int], str]


def expected(case: Case, sent: list[Passage]) -> str:
    """What DocQA should do: decline when none of the passages that answer
    the question was sent, whatever the documents hold; otherwise answer
    the part the documents cover when the case lists something they do
    not say, and the whole question when it lists nothing."""
    if not search_found(case, sent):
        return DECLINE
    return PART if case.missing else ANSWER


def stance_prompt(question: str, answer: str) -> str:
    """The prompt that asks whether an answer answers or declines."""
    return (
        f"{STANCE}\n\nQuestion: {question}\n"
        f"Answer:\n<answer>\n{answer}\n</answer>"
    )


def read_stance(reply: str) -> str | None:
    """The stance from the reply's last Stance line; None when it has
    none."""
    pattern = r"^\W*stance\W*\s*(answer|part|decline)\b"
    found = re.findall(pattern, reply, re.I | re.M)
    return found[-1].lower() if found else None


@dataclass(frozen=True)
class Abstention:
    """One answer: its question, what DocQA should have done, the judge's
    reply, the stance read from it, and the outcome of the two."""

    question: str
    answer: str
    expected: str
    reply: str
    stance: str | None

    @property
    def outcome(self) -> str | None:
        """The outcome's name; None when the reply gave no stance."""
        if self.stance is None:
            return None
        return OUTCOMES[(self.expected, self.stance)]


def judge_abstention(
    case: Case, answer: str, sent: list[Passage], ask: Ask
) -> Abstention:
    """What DocQA should have done with the case, from the passages sent,
    and what its answer did, from one call to the judge."""
    reply = ask(SYSTEM, stance_prompt(case.question, answer), STANCE_TOKENS)
    return Abstention(
        case.question, answer, expected(case, sent), reply, read_stance(reply)
    )


def table(judged: list[Abstention]) -> dict[str, dict[str, int]]:
    """How many answers fall in each cell: by what DocQA should have done,
    then by the stance its answer took, "none" for no stance."""
    counts = {
        should: {did: 0 for did in (*BEHAVIOURS, "none")}
        for should in BEHAVIOURS
    }
    for item in judged:
        counts[item.expected][item.stance or "none"] += 1
    return counts
