"""Compare search settings on the same cases: each setting searches every
case, gets the same scores, and each pair of settings is compared case by
case, so a difference chance could make is not taken for a better
setting."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from docqa.evaluate import (
    FOUND_TOP,
    RANK_DEPTH,
    Case,
    ndcg_at,
    recall_at,
    reciprocal_rank,
    search_found,
)
from docqa.ingest import CHILD_WORDS, Passage
from docqa.parents import children, nearest_parents
from docqa.readers import READERS, allowed_numbers
from docqa.search import bm25_search, build_bm25, build_index, search

# Only for the type checker: importing sentence_transformers loads
# PyTorch, which the keyword and BM25 settings do not need.
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class Setting:
    """One way to search: by shared words, by BM25, by meaning over whole
    passages, or by meaning over children of at least size words, with or
    without a context line in front of each child, and the embedding model
    that makes the vectors (none for a search by words)."""

    name: str
    what: str
    search: str
    model: str = ""
    size: int = CHILD_WORDS
    context: bool = False


# The models the settings use. embed.py names the first two GRANITE and
# MODEL; it is not imported here, so the keyword and BM25 settings never
# load PyTorch.
GRANITE = "ibm-granite/granite-embedding-107m-multilingual"
E5 = "intfloat/multilingual-e5-small"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
QWEN3 = "Qwen/Qwen3-Embedding-0.6B"

# The steps DocQA took with Granite, then other models on the same
# children. Context lines are written only for children of CHILD_WORDS:
# they are saved per child, so lines for another size would replace the
# ones DocQA's own search reads.
SETTINGS = {
    setting.name: setting
    for setting in [
        Setting("keywords", "words shared with the question", "keywords"),
        Setting("bm25", "BM25 over whole passages", "bm25"),
        Setting("passages", "Granite, whole passages", "passages", GRANITE),
        Setting(
            "children", "Granite, children of 20 words", "children", GRANITE
        ),
        Setting(
            "children-10",
            "Granite, children of 10 words",
            "children",
            GRANITE,
            size=10,
        ),
        Setting(
            "children-40",
            "Granite, children of 40 words",
            "children",
            GRANITE,
            size=40,
        ),
        Setting(
            "context",
            "Granite, children with a context line",
            "children",
            GRANITE,
            context=True,
        ),
        Setting(
            "e5",
            "E5, children with a context line (DocQA now)",
            "children",
            E5,
            context=True,
        ),
        Setting("e5-children", "E5, children of 20 words", "children", E5),
        Setting(
            "minilm",
            "MiniLM (English only), children with a context line",
            "children",
            MINILM,
            context=True,
        ),
        Setting(
            "qwen3",
            "Qwen3-Embedding-0.6B, children with a context line",
            "children",
            QWEN3,
            context=True,
        ),
    ]
}

# What docqa compare runs when no --setting is given: the steps DocQA took
# from Module 1 to Module 4, oldest first, then the setting it uses now.
DEFAULT = ("keywords", "passages", "children", "context", "e5")


@dataclass
class MeaningIndex:
    """What a search by meaning compares a question with: the texts it
    embedded (whole passages, or children with or without their context
    line), each text's vector, the number of each text's parent passage,
    counted from 1, the model that embeds the question, and how many
    texts had no saved vector."""

    model: SentenceTransformer
    texts: list[Passage]
    vectors: list[list[float]]
    parents: list[int]
    embedded: int


def meaning_index(
    setting: Setting, passages: list[Passage], folder: Path
) -> MeaningIndex:
    """The texts and vectors a setting that searches by meaning compares a
    question with. Vectors and context lines saved by an earlier run are
    used again."""
    # Imported here, so a search by words never waits for PyTorch.
    from docqa.context import context_lines, contextual
    from docqa.embed import load_model, passage_vectors

    model = load_model(setting.model)
    if setting.search == "passages":
        texts = passages
        parents = list(range(1, len(passages) + 1))
        kind = ""
    else:
        texts, parents = children(passages, setting.size)
        if setting.context:
            lines, written = context_lines(folder, passages, texts)
            if written:
                print(f"wrote {written} context lines", file=sys.stderr)
            texts = contextual(texts, lines)
            kind = "children"
        else:
            # Its own file of vectors, so each size keeps its vectors and
            # DocQA's own search keeps the ones it reads.
            kind = f"children-{setting.size}"
    vectors, embedded = passage_vectors(
        model, setting.model, folder, texts, kind
    )
    return MeaningIndex(model, texts, vectors, parents, embedded)


def allowed_by_reader(passages: list[Passage]) -> dict[str, set[int]]:
    """For each reader, the numbers of the passages they may read."""
    return {
        reader: allowed_numbers(passages, groups)
        for reader, groups in READERS.items()
    }


def search_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> tuple[list[list[Passage]], int]:
    """The first RANK_DEPTH passages the setting finds for each case, best
    first, among the passages the case's reader may read, and how many
    vectors it searched: 0 for a search by words or by BM25."""
    allowed = allowed_by_reader(passages)
    found: list[list[Passage]] = []
    if setting.search == "keywords":
        index = build_index(passages)
        for case in cases:
            ranked = search(
                index, case.question, RANK_DEPTH, allowed[case.reader]
            )
            found.append([passages[number - 1] for number, _ in ranked])
        return found, 0
    if setting.search == "bm25":
        scored = build_bm25(passages)
        for case in cases:
            best = bm25_search(
                scored, case.question, RANK_DEPTH, allowed[case.reader]
            )
            found.append([passages[number - 1] for number, _ in best])
        return found, 0
    from docqa.embed import embed_question

    meaning = meaning_index(setting, passages, folder)
    if meaning.embedded:
        print(
            f"{setting.name}: embedded {meaning.embedded} chunks",
            file=sys.stderr,
        )
    for case in cases:
        question = embed_question(meaning.model, case.question)
        kept = [
            (vector, parent)
            for vector, parent in zip(
                meaning.vectors, meaning.parents, strict=True
            )
            if parent in allowed[case.reader]
        ]
        closest = nearest_parents(
            question,
            [vector for vector, _ in kept],
            [parent for _, parent in kept],
            k=RANK_DEPTH,
        )
        found.append([passages[number - 1] for number, _ in closest])
    return found, len(meaning.vectors)


@dataclass
class SettingScores:
    """One setting's scores on a set of cases: how many it found in the
    first FOUND_TOP, the means of the measures, how many vectors it
    searched, and each case's recall@3 and reciprocal rank, kept for the
    case-by-case comparison."""

    name: str
    found: int
    recall: float
    mrr: float
    ndcg: float
    recall_deep: float
    vectors: int
    case_recall: list[float]
    case_reciprocal: list[float]


def score_setting(
    name: str, cases: list[Case], lists: list[list[Passage]], vectors: int
) -> SettingScores:
    """Score every case's list, and average over every case: a case
    search missed counts as 0, never left out."""
    total = len(cases) or 1
    case_recall = [
        recall_at(case, found, FOUND_TOP)
        for case, found in zip(cases, lists, strict=True)
    ]
    case_reciprocal = [
        reciprocal_rank(case, found)
        for case, found in zip(cases, lists, strict=True)
    ]
    return SettingScores(
        name=name,
        found=sum(
            search_found(case, found[:FOUND_TOP])
            for case, found in zip(cases, lists, strict=True)
        ),
        recall=sum(case_recall) / total,
        mrr=sum(case_reciprocal) / total,
        ndcg=sum(
            ndcg_at(case, found, FOUND_TOP)
            for case, found in zip(cases, lists, strict=True)
        )
        / total,
        recall_deep=sum(
            recall_at(case, found, RANK_DEPTH)
            for case, found in zip(cases, lists, strict=True)
        )
        / total,
        vectors=vectors,
        case_recall=case_recall,
        case_reciprocal=case_reciprocal,
    )


def better_worse(before: list[float], after: list[float]) -> tuple[int, int]:
    """How many cases score higher after the change, and how many lower.
    Cases that score the same say nothing about which setting is better,
    so they are not counted."""
    better = sum(new > old for old, new in zip(before, after, strict=True))
    worse = sum(new < old for old, new in zip(before, after, strict=True))
    return better, worse


def sign_test(better: int, worse: int) -> float:
    """How often chance alone splits the changed cases at least this
    unevenly, from 0 to 1: the two-sided sign test. If the change made no
    difference, each changed case would be a coin toss, better or worse."""
    changed = better + worse
    if changed == 0:
        return 1.0
    fewer = min(better, worse)
    tail = sum(math.comb(changed, count) for count in range(fewer + 1))
    return min(1.0, 2 * tail / 2**changed)
