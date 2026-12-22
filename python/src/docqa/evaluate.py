"""Measure DocQA's two halves apart: did search find the passage that
answers a question, and does the model answer right from that passage?"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from docqa.ingest import Passage
from docqa.readers import READERS

# The kinds of question the set holds, each a way a question can be hard
# for search. Every kind has cases in the main set and in the held-out
# part, so both ask the same kinds of question.
KINDS = (
    "plain",
    "reworded",
    "short",
    "two places",
    "exact term",
    "language",
    "staff",
    "transcript",
)


@dataclass
class Label:
    """One passage that answers a case: its file and its heading, and
    words from its text when the heading alone names more than one
    passage. An empty quote matches every text."""

    source: str
    heading: str
    quote: str


@dataclass
class Case:
    """One question, its kind, who asks it, the passages that answer it,
    and the patterns a right answer matches, every one."""

    question: str
    kind: str
    reader: str
    passages: list[Label]
    must: list[str]


def load_cases(path: Path) -> list[Case]:
    """The cases in a JSON file. Each names its question, its kind, the
    passages that answer it and its patterns; its reader is customer
    unless it names another."""
    cases = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        cases.append(
            Case(
                question=item["question"],
                kind=item["kind"],
                reader=item.get("reader", "customer"),
                passages=[
                    Label(
                        source=where["source"],
                        heading=where["heading"],
                        quote=where.get("quote", ""),
                    )
                    for where in item["passages"]
                ],
                must=item["must"],
            )
        )
    return cases


def flat(text: str) -> str:
    """The text with every run of spaces and line breaks made one space,
    so a quote matches however the file wrapped its lines."""
    return " ".join(text.split())


def matches(passage: Passage, label: Label) -> bool:
    """The passage is the one the label names."""
    return (
        passage.source == label.source
        and passage.heading == label.heading
        and flat(label.quote) in flat(passage.text)
    )


def labelled(passages: list[Passage], case: Case) -> list[Passage]:
    """The passages the case says answer its question, in store order."""
    return [
        passage
        for passage in passages
        if any(matches(passage, label) for label in case.passages)
    ]


def search_found(case: Case, results: list[Passage]) -> bool:
    """Search found the answer: one of its results is a passage the case
    names."""
    return any(
        matches(passage, label)
        for passage in results
        for label in case.passages
    )


def problems(cases: list[Case], passages: list[Passage]) -> list[str]:
    """Every mistake in the cases that would make a score wrong: a kind or
    reader DocQA does not know, a case with no label, a label that names
    no passage or more than one, a label its reader may not read, and a
    question asked twice."""
    found = []
    asked: list[str] = []
    for case in cases:
        question = case.question
        if question in asked:
            found.append(f"asked twice: {question}")
        asked.append(question)
        if case.kind not in KINDS:
            found.append(f"no kind {case.kind}: {question}")
        if case.reader not in READERS:
            found.append(f"no reader {case.reader}: {question}")
            continue
        if not case.passages:
            found.append(f"no passages named for: {question}")
        for label in case.passages:
            where = f"{label.source}, {label.heading}"
            named = [
                passage for passage in passages if matches(passage, label)
            ]
            if not named:
                found.append(f"no passage {where} for: {question}")
            elif len(named) > 1:
                found.append(
                    f"{len(named)} passages match {where}; "
                    f"add a quote for: {question}"
                )
            elif named[0].meta.access not in READERS[case.reader]:
                found.append(
                    f"a {case.reader} may not read {where}: {question}"
                )
    return found


def kind_counts(cases: list[Case]) -> dict[str, int]:
    """How many cases of each kind, every kind included, so a kind with
    no case shows as 0."""
    counts: dict[str, int] = {}
    for kind in KINDS:
        counts[kind] = 0
    for case in cases:
        counts[case.kind] = counts.get(case.kind, 0) + 1
    return counts


def right(answer: str, case: Case) -> bool:
    """The answer matches every pattern of the case, ignoring case."""
    return all(
        re.search(pattern, answer, re.IGNORECASE) for pattern in case.must
    )


def verdict(search_found: bool, answer_right: bool) -> str:
    """Where a case stands, from search and the whole pipeline's answer."""
    if search_found:
        return "works" if answer_right else "model failed"
    return "right without it" if answer_right else "search missed"
