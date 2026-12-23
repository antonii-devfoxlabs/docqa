"""Pairwise comparison: which of two answers to the same question is
better? Two prompts answer every question from the same passages. A
model reads the question, the passages and both answers, and picks A,
B, or a tie. Answers that are word for word the same need no call.
Counting the picks says which prompt wins, on which questions. Picks
saved in a file, ideally your own, show how far the judge's can be
trusted."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from docqa.generate import numbered_passages
from docqa.ingest import Passage

SYSTEM = (
    "You compare two answers that DocQA, a shop's question-answering"
    " assistant, could give a customer. You follow the instructions you"
    " are given exactly, and nothing else."
)

# The rules put the criteria of lesson 2.9.1 in order: an answer the
# passages do not back loses to one that declines, before completeness
# counts. Length and style are named, so they do not decide it.
PICK = (
    "Which answer is better for the customer? Read both against the"
    " passages, then decide by these rules, in this order."
    "\n1. An answer that states something the passages do not say, or"
    " gets them wrong, is worse than one that says it does not know."
    "\n2. If both are true to the passages, the one that answers more of"
    " what the customer asked is better."
    "\n3. Length, style and the way passages are cited do not count."
    "\n4. If neither is better by these rules, it is a tie."
    "\nReply in exactly two lines:"
    "\nReason: one sentence on what decides it"
    "\nBetter: A, B or tie"
)
PICK_TOKENS = 120

# What the judge can pick: the first answer, the second, or neither.
FIRST = "A"
SECOND = "B"
TIE = "tie"

# Who wins a pair. The old prompt's answer is always shown first, as A.
OLD = "old"
NEW = "new"
# Both answers word for word the same: a tie no call is needed for.
SAME = "same"
WINNERS = (NEW, OLD, TIE, SAME)

# Sends a system prompt and a prompt, with the most tokens the reply may
# take, and returns the reply.
Ask = Callable[[str, str, int], str]


def pair_prompt(
    question: str, sent: list[Passage], first: str, second: str
) -> str:
    """The prompt that asks which of two answers is better: the rules,
    the passages both answers were given, the question, and the two
    answers as A and B."""
    return (
        f"{PICK}\n\nPassages:\n{numbered_passages(sent)}"
        f"\n\nQuestion: {question}"
        f"\n\nAnswer A:\n<answer>\n{first}\n</answer>"
        f"\n\nAnswer B:\n<answer>\n{second}\n</answer>"
    )


def read_pick(reply: str) -> str | None:
    """The pick from the reply's last Better line: "A", "B" or "tie";
    None when it has none."""
    pattern = r"^\W*better\W*\s*(a|b|tie)\b"
    found = re.findall(pattern, reply, re.I | re.M)
    if not found:
        return None
    pick: str = found[-1]
    return TIE if pick.lower() == TIE else pick.upper()


@dataclass(frozen=True)
class Comparison:
    """One question: the old and the new prompt's answers, the judge's
    reply ("" when the answers are the same) and its pick."""

    question: str
    old: str
    new: str
    reply: str
    pick: str | None

    @property
    def winner(self) -> str | None:
        """Which answer won: old, new, tie or same; None when the reply
        gave no pick."""
        if self.old == self.new:
            return SAME
        if self.pick is None:
            return None
        return {FIRST: OLD, SECOND: NEW, TIE: TIE}[self.pick]


def compare_answers(
    question: str, old: str, new: str, sent: list[Passage], ask: Ask
) -> Comparison:
    """Compare the two answers to one question, both given the same
    passages: one call to the judge, none when they are the same."""
    if old == new:
        return Comparison(question, old, new, "", None)
    reply = ask(SYSTEM, pair_prompt(question, sent, old, new), PICK_TOKENS)
    return Comparison(question, old, new, reply, read_pick(reply))


def tally(compared: list[Comparison]) -> dict[str, int]:
    """How many pairs each side won, how many were ties, how many had
    the same answer twice, and how many replies gave no pick."""
    counts = {winner: 0 for winner in (*WINNERS, "none")}
    for item in compared:
        counts[item.winner or "none"] += 1
    return counts


def win_rate(counts: dict[str, int]) -> float | None:
    """The new prompt's share of the pairs one side won, ties and same
    answers left out; None when no side won any."""
    decided = counts[NEW] + counts[OLD]
    return counts[NEW] / decided if decided else None


@dataclass(frozen=True)
class Preference:
    """A saved pick for one pair of answers: which is better, old, new
    or tie, and a note on why."""

    question: str
    old: str
    new: str
    better: str
    note: str


def load_preferences(path: Path) -> list[Preference]:
    """The picks saved in a JSON file. A pick other than old, new or tie
    is refused, since it could not be counted."""
    preferences = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        if item["better"] not in (OLD, NEW, TIE):
            raise ValueError(
                f"better must be old, new or tie for: {item['question']}"
            )
        preferences.append(
            Preference(
                item["question"],
                item["old"],
                item["new"],
                item["better"],
                item.get("note", ""),
            )
        )
    return preferences


def saved_pick(item: Comparison, preferences: list[Preference]) -> str | None:
    """The saved pick for this pair; None when no pick was saved for
    these two answers, word for word."""
    for preference in preferences:
        if (preference.question, preference.old, preference.new) == (
            item.question,
            item.old,
            item.new,
        ):
            return preference.better
    return None


def agreement(
    compared: list[Comparison], preferences: list[Preference]
) -> dict[str, dict[str, int]]:
    """How many pairs fall in each cell: by the saved pick, then by the
    judge's, "none" for no pick. Pairs with no saved pick, and pairs
    with the same answer twice, are left out."""
    counts = {
        saved: {judge: 0 for judge in (NEW, OLD, TIE, "none")}
        for saved in (NEW, OLD, TIE)
    }
    for item in compared:
        saved = saved_pick(item, preferences)
        if saved is None or item.winner == SAME:
            continue
        counts[saved][item.winner or "none"] += 1
    return counts
