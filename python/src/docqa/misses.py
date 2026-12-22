"""Read the cases search missed, one at a time: where the labelled
passage came instead, how close its best chunk was, and what came first.
Each miss gets a cause, written down in a file kept with the cases, so
the causes can be counted and the next change to search can be checked
against them."""

import json
from dataclasses import dataclass
from pathlib import Path

from docqa.compare import Setting, allowed_by_reader, meaning_index
from docqa.evaluate import FOUND_TOP, RANK_DEPTH, Case, matches, ranks
from docqa.ingest import Passage
from docqa.similarity import nearest

# Where a miss can come from, in the order they are checked. The label
# comes first because a wrong label is not a miss of search at all.
CAUSES = ("label", "question", "passage", "chunk", "model")


@dataclass
class Cause:
    """What reading one miss found: its causes, from CAUSES, and a note in
    plain words that says what was seen."""

    question: str
    causes: list[str]
    note: str


def load_causes(path: Path) -> dict[str, Cause]:
    """The causes written down for the misses, by question. Stop with a
    ValueError on a cause DocQA does not know, a record with none, or a
    question written down twice."""
    found: dict[str, Cause] = {}
    for item in json.loads(path.read_text(encoding="utf-8")):
        cause = Cause(item["question"], item["causes"], item["note"])
        if not cause.causes:
            raise ValueError(f"no cause for: {cause.question}")
        for name in cause.causes:
            if name not in CAUSES:
                raise ValueError(
                    f"no cause {name} (the causes are: {', '.join(CAUSES)})"
                    f": {cause.question}"
                )
        if cause.question in found:
            raise ValueError(f"written down twice: {cause.question}")
        found[cause.question] = cause
    return found


def cause_counts(causes: list[Cause]) -> dict[str, int]:
    """How many misses each cause was found in, most first, ties in the
    order of CAUSES. A miss with two causes counts once for each."""
    counts = dict.fromkeys(CAUSES, 0)
    for cause in causes:
        for name in cause.causes:
            counts[name] += 1
    ordered = sorted(CAUSES, key=lambda name: -counts[name])
    return {name: counts[name] for name in ordered if counts[name]}


@dataclass
class Hit:
    """One text search compared the question with: the passage it leads
    to, the text that was embedded (a child with its context line, or the
    whole passage), its cosine with the question, and its place among
    every text the reader may read, counted from 1."""

    passage: Passage
    text: str
    score: float
    place: int


@dataclass
class Miss:
    """A case none of whose labelled passages came in the first
    FOUND_TOP: the place of the first one in the first RANK_DEPTH
    passages (None when it is not there), the first FOUND_TOP passages,
    each with the text that brought it, and the labelled passages' best
    text."""

    case: Case
    place: int | None
    results: list[Hit]
    labelled: Hit


def find_misses(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> list[Miss]:
    """Every case the setting does not find in the first FOUND_TOP
    passages, in the order of the cases. The setting searches by meaning:
    a search by words has no texts to compare and no cosines."""
    from docqa.embed import embed_question

    meaning = meaning_index(setting, passages, folder)
    allowed = allowed_by_reader(passages)
    found = []
    for case in cases:
        question = embed_question(meaning.model, case.question)
        kept = [
            number
            for number, parent in enumerate(meaning.parents)
            if parent in allowed[case.reader]
        ]
        ordered = nearest(
            question, [meaning.vectors[number] for number in kept], len(kept)
        )
        hits = []
        for place, (position, score) in enumerate(ordered, start=1):
            number = kept[position - 1]
            parent = passages[meaning.parents[number] - 1]
            text = meaning.texts[number].text
            hits.append(Hit(parent, text, score, place))
        # A passage counts once, at the place of its best text.
        best: list[Hit] = []
        for hit in hits:
            if all(hit.passage != earlier.passage for earlier in best):
                best.append(hit)
        if any(
            matches(hit.passage, label)
            for hit in best[:FOUND_TOP]
            for label in case.passages
        ):
            continue
        places = ranks(case, [hit.passage for hit in best[:RANK_DEPTH]])
        labelled = next(
            hit
            for hit in hits
            if any(matches(hit.passage, label) for label in case.passages)
        )
        found.append(
            Miss(
                case=case,
                place=places[0] if places else None,
                results=best[:FOUND_TOP],
                labelled=labelled,
            )
        )
    return found
