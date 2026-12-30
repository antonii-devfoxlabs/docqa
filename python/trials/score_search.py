"""DocQA's own search scores next to those of ir-measures, a library that
only counts. Both get the same results and the same labels, so when a
number differs, one of the two counts something else."""

import argparse
from pathlib import Path

import ir_measures
from ir_measures import RR, P, R, nDCG

from docqa.compare import SETTINGS, search_lists
from docqa.evaluate import (
    FOUND_TOP,
    RANK_DEPTH,
    Case,
    labelled,
    load_cases,
    rank_scores,
)
from docqa.ingest import Passage, without_duplicates
from docqa.store import load_store, store_path, stored_passages

DOCUMENTS = Path("../documents")
CASES = Path("../evals/questions.json")

# What the library reads: for each question, a number for each passage.
Table = dict[str, dict[str, float]]


def labels_table(cases: list[Case], passages: list[Passage]) -> Table:
    """The labels: for each question, 1 for every passage that answers
    it. The library calls this the qrels."""
    return {
        case.question: {
            str(passages.index(passage)): 1
            for passage in labelled(passages, case)
        }
        for case in cases
    }


def results_table(
    cases: list[Case],
    lists: list[list[Passage]],
    passages: list[Passage],
    places: bool = False,
) -> Table:
    """The results: for each question, a score for every passage found,
    the best passage the highest. The library calls this the run. It never
    sees our order: it sorts by the score. With places, the score is the
    place, 1 for the best, which is the wrong way round."""
    return {
        case.question: {
            str(passages.index(passage)): place
            if places
            else RANK_DEPTH - place
            for place, passage in enumerate(found, start=1)
        }
        for case, found in zip(cases, lists, strict=True)
    }


def report(
    cases: list[Case], lists: list[list[Passage]], labels: Table, run: Table
) -> str:
    """Each measure from our code and from the library."""
    ours = rank_scores(list(zip(cases, lists, strict=True)))
    k = FOUND_TOP
    pairs = [
        (f"recall@{k}", ours.recall[k], R @ k),
        (f"precision@{k}", ours.precision[k], P @ k),
        (f"nDCG@{k}", ours.ndcg[k], nDCG @ k),
        ("MRR", ours.mrr, RR),
    ]
    theirs = ir_measures.calc_aggregate(
        [measure for _, _, measure in pairs], labels, run
    )
    lines = [f"{len(cases)} questions", f"{'':<14}DocQA   ir-measures"]
    lines += [
        f"{name:<14}{own:.4f}  {theirs[measure]:.4f}"
        for name, own, measure in pairs
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--places",
        action="store_true",
        help="give the places as scores: 1 for the best, the wrong way",
    )
    options = parser.parse_args()
    store = load_store(store_path(DOCUMENTS))
    passages, _ = without_duplicates(stored_passages(store))
    cases = load_cases(CASES)
    lists, _ = search_lists(SETTINGS["rerank"], cases, passages, DOCUMENTS)
    print(
        report(
            cases,
            lists,
            labels_table(cases, passages),
            results_table(cases, lists, passages, options.places),
        )
    )


if __name__ == "__main__":
    main()
