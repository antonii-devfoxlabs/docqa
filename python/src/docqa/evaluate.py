"""Measure DocQA's two halves apart: did search find the passage that
answers a question, and does the model answer right from that passage?"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from docqa.ingest import Passage


@dataclass
class Case:
    """One question, who asks it, the passages that answer it as (file,
    heading), and the patterns a right answer matches, every one."""

    question: str
    reader: str
    passages: list[tuple[str, str]]
    must: list[str]


def load_cases(path: Path) -> list[Case]:
    """The cases in a JSON file. Each names its question, the passages
    that answer it and its patterns; its reader is customer unless it
    names another."""
    cases = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        cases.append(
            Case(
                question=item["question"],
                reader=item.get("reader", "customer"),
                passages=[
                    (where["source"], where["heading"])
                    for where in item["passages"]
                ],
                must=item["must"],
            )
        )
    return cases


def labelled(passages: list[Passage], case: Case) -> list[Passage]:
    """The passages the case says answer its question, in store order."""
    return [
        passage
        for passage in passages
        if (passage.source, passage.heading) in case.passages
    ]


def search_found(case: Case, results: list[Passage]) -> bool:
    """Search found the answer: one of its results is a passage the case
    names."""
    return any(
        (passage.source, passage.heading) in case.passages
        for passage in results
    )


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
