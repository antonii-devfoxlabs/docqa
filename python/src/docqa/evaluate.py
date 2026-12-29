"""Measure DocQA's two halves apart: did search find the passage that
answers a question, and does the model answer right from that passage?"""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from docqa.ingest import Passage
from docqa.readers import READERS
from docqa.search import words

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

# The kind of every case in evals/several.json: a question whose answer is
# in more than one passage, every one of them needed. It is a set of its
# own, so it is not one of the KINDS the main set and the held-out part
# share.
SEVERAL = "several documents"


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
    and the patterns a right answer matches, every one. old holds the
    patterns of an answer taken from an out-of-date page, when the
    documents hold one. history holds the conversation before a
    follow-up question, as chat.json holds it: none for a question
    asked on its own. points holds, in words, what a complete answer
    states: what a person grading the answer reads it against. missing
    holds, in words, the parts of the question the documents do not
    answer: none when they answer all of it."""

    question: str
    kind: str
    reader: str
    passages: list[Label]
    must: list[str]
    old: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    points: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def load_cases(path: Path) -> list[Case]:
    """The cases in a JSON file: a list, or the list under "cases". Each
    names its question, its kind, the passages that answer it and its
    patterns; its reader is customer
    unless it names another, and its old patterns, the conversation
    before it, its points and what it leaves unanswered are none unless
    it has them."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    # A file of cases that also have a reference query keeps them under
    # "cases", beside the day they are asked on.
    items = stored["cases"] if isinstance(stored, dict) else stored
    cases = []
    for item in items:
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
                old=item.get("old", []),
                history=item.get("history", []),
                points=item.get("points", []),
                missing=item.get("missing", []),
            )
        )
    return cases


def load_unanswerable(path: Path) -> list[Case]:
    """The questions in a JSON file that the documents do not answer. Each
    names its question, and its reader when it is not a customer; it has
    no passages and no patterns."""
    return [
        Case(
            question=item["question"],
            kind="no answer",
            reader=item.get("reader", "customer"),
            passages=[],
            must=[],
        )
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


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


# ask hands the model the first three passages search finds, so a case is
# found when one of its labelled passages is among them.
FOUND_TOP = 3
# How deep --ranks reads the list, and the places it reports scores at.
RANK_DEPTH = 10
CUTOFFS = (1, 3, 5, 10)


def ranks(case: Case, results: list[Passage]) -> list[int]:
    """The place of every labelled passage in the results, counted from 1,
    best first. A labelled passage search did not return has no place."""
    return [
        place
        for place, passage in enumerate(results, start=1)
        if any(matches(passage, label) for label in case.passages)
    ]


def recall_at(case: Case, results: list[Passage], k: int) -> float:
    """The share of the case's labelled passages in the first k results,
    from 0 to 1."""
    found = [place for place in ranks(case, results) if place <= k]
    return len(found) / len(case.passages)


def precision_at(case: Case, results: list[Passage], k: int) -> float:
    """The share of the first k results that are labelled passages, from 0
    to 1. A list shorter than k still counts k places, so a search that
    returns less is not rewarded for it."""
    found = [place for place in ranks(case, results) if place <= k]
    return len(found) / k


def reciprocal_rank(case: Case, results: list[Passage]) -> float:
    """1 divided by the place of the first labelled passage: 1 at the top,
    0.5 second, 0.33 third, and 0 when search did not return one."""
    found = ranks(case, results)
    return 1 / found[0] if found else 0.0


def ndcg_at(case: Case, results: list[Passage], k: int) -> float:
    """How close the first k results come to the best order, from 0 to 1.
    Each labelled passage gains 1, divided by log2(place + 1), so a label
    first gains 1 and a label third gains 0.5; the sum is divided by the
    sum the best order would get, every label at the top."""
    gained = sum(
        1 / math.log2(place + 1)
        for place in ranks(case, results)
        if place <= k
    )
    best = sum(
        1 / math.log2(place + 1)
        for place in range(1, min(len(case.passages), k) + 1)
    )
    return gained / best


@dataclass
class RankScores:
    """Each measure averaged over the cases: recall, precision and nDCG at
    each cut-off, and the mean reciprocal rank."""

    recall: dict[int, float]
    precision: dict[int, float]
    ndcg: dict[int, float]
    mrr: float


def rank_scores(
    searched: list[tuple[Case, list[Passage]]],
    cutoffs: tuple[int, ...] = CUTOFFS,
) -> RankScores:
    """The mean of every measure over the cases, each case with the
    results search returned for it. Every case counts once, however many
    passages answer it."""
    total = len(searched)

    def mean(scores: list[float]) -> float:
        return sum(scores) / total if total else 0.0

    return RankScores(
        recall={
            k: mean([recall_at(case, found, k) for case, found in searched])
            for k in cutoffs
        },
        precision={
            k: mean(
                [precision_at(case, found, k) for case, found in searched]
            )
            for k in cutoffs
        },
        ndcg={
            k: mean([ndcg_at(case, found, k) for case, found in searched])
            for k in cutoffs
        },
        mrr=mean([reciprocal_rank(case, found) for case, found in searched]),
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
        if case.kind not in (*KINDS, SEVERAL):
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


# Two questions this alike are near-copies: a case you tune on that is a
# near-copy of a held-out case gives the held-out part away. Set on DocQA's
# own set, with Granite's vectors (GRANITE in embed.py), so the check keeps
# using Granite whatever model search uses: no two different hand-written
# questions in the main set and the held-out part reach either limit (the
# closest pair scores 0.87 by meaning and 0.40 by words).
WORDS_LIMIT = 0.6
MEANING_LIMIT = 0.9


def word_overlap(first: str, second: str) -> float:
    """The words both questions use, out of the words either uses, from 0
    to 1, leaving out stop words."""
    both = words(first) & words(second)
    either = words(first) | words(second)
    return len(both) / len(either) if either else 0.0


@dataclass
class NearCopy:
    """A case you tune on, the held-out case it nearly copies, and how
    alike the two questions are by words and by meaning."""

    tuning: Case
    held_out: Case
    words: float
    meaning: float


def near_copies(
    tuning: list[Case],
    held_out: list[Case],
    vectors: dict[str, list[float]],
) -> list[NearCopy]:
    """Every pair of a tuning case and a held-out case whose questions
    reach either limit. vectors holds each question's vector at length 1,
    so the dot product is the cosine. A question in both lists is left to
    the check for questions asked twice."""
    found = []
    for case in tuning:
        for other in held_out:
            if case.question == other.question:
                continue
            by_words = word_overlap(case.question, other.question)
            by_meaning = sum(
                one * two
                for one, two in zip(
                    vectors[case.question],
                    vectors[other.question],
                    strict=True,
                )
            )
            if by_words >= WORDS_LIMIT or by_meaning >= MEANING_LIMIT:
                found.append(NearCopy(case, other, by_words, by_meaning))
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


def outdated(answer: str, case: Case) -> bool:
    """The answer is not right, and it matches a pattern of the case's
    out-of-date answer: the model followed the old page."""
    return not right(answer, case) and any(
        re.search(pattern, answer, re.IGNORECASE) for pattern in case.old
    )


def verdict(search_found: bool, answer_right: bool) -> str:
    """Where a case stands, from search and the whole pipeline's answer."""
    if search_found:
        return "works" if answer_right else "model failed"
    return "right without it" if answer_right else "search missed"


@dataclass(frozen=True)
class CaseResult:
    """How one case went in docqa eval: did search find its passage, was
    the answer right given the case's own passages, and was the whole
    pipeline's answer right."""

    question: str
    found: bool
    given: bool
    whole: bool


def save_results(
    path: Path,
    model: str,
    results: list[CaseResult],
    weights: str = "16 bits",
) -> None:
    """Write one eval's results, with the model that answered and how its
    weights were kept (16 bits, or what docqa eval --bits made of them),
    as JSON."""
    path.write_text(
        json.dumps(
            {
                "model": model,
                "weights": weights,
                "cases": [result.__dict__ for result in results],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def load_results(path: Path) -> tuple[str, list[CaseResult]]:
    """The model and the results docqa eval --save wrote."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    return saved["model"], [CaseResult(**case) for case in saved["cases"]]


def load_weights(path: Path) -> str:
    """How the weights of the model in a saved run were kept: 16 bits, or
    the bits and group docqa eval --bits used."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    return str(saved["weights"])
