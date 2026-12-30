"""Questions with the passage that answers each, for training the models of
search. The questions are the teacher's drafts of docqa write: it wrote each
one about a passage it was reading. A second look by the reranker finds the
questions their own passage does not answer, and the other passages that
answer them too."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from docqa.distill import Draft, passage_group
from docqa.ingest import Passage
from docqa.where import TEXT

# A question whose own passage the reranker scores lower than this is left
# out: the teacher asked for something the passage does not say.
ANSWERED = 0.1
# Another passage the reranker scores higher than this answers the question
# too, so no model is taught that it is wrong.
ALSO_RIGHT = 0.5

# How many of E5's first passages are kept beside a question. They look
# right to a search by meaning, so a reranker learns the most from them.
OTHERS = 10


@dataclass(frozen=True)
class Pair:
    """One question and the passage it was written about, named by its
    source and heading. score is what the reranker gives the two; others
    holds the passages E5 finds for the question, with their scores."""

    question: str
    passage: str
    score: float
    others: dict[str, float]


def own_names(passages: list[Passage]) -> dict[str, int]:
    """The number of each passage, counted from 1, by its name. A name that
    several passages share points at none of them, so it is left out."""
    names = [passage_group(passage) for passage in passages]
    count = Counter(names)
    return {
        name: number
        for number, name in enumerate(names, start=1)
        if count[name] == 1
    }


def asked_about(
    drafts: Iterable[Draft], names: Iterable[str]
) -> list[tuple[str, str]]:
    """Each draft about the text of one passage, as a question and the
    passage's name. A question that was there before is left out."""
    known = set(names)
    found = []
    seen = set()
    for draft in drafts:
        asked = draft.question.casefold().strip()
        if draft.wanted == TEXT and draft.group in known:
            if asked not in seen:
                found.append((draft.question, draft.group))
            seen.add(asked)
    return found


def also_right(pair: Pair) -> set[str]:
    """The other passages that answer the question, too."""
    return {name for name, score in pair.others.items() if score > ALSO_RIGHT}


def second_look(pairs: list[Pair]) -> list[Pair]:
    """The pairs whose passage answers the question."""
    return [pair for pair in pairs if pair.score >= ANSWERED]


def load_pairs(path: Path) -> list[Pair]:
    """The pairs of a file docqa pairs wrote."""
    return [
        Pair(**stored)
        for stored in json.loads(path.read_text(encoding="utf-8"))
    ]


def save_pairs(path: Path, pairs: list[Pair]) -> None:
    """One pair a line inside one JSON list, so a change to one question is
    a change to one line."""
    lines = [
        f" {json.dumps(asdict(pair), ensure_ascii=False)}" for pair in pairs
    ]
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")
