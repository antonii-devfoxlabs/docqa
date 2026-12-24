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
from docqa.search import (
    FUSE_DEPTH,
    bm25_search,
    build_bm25,
    build_index,
    fuse,
    search,
)

# Only for the type checker: importing sentence_transformers loads
# PyTorch, which the keyword and BM25 settings do not need.
if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from docqa.decompose import Search


@dataclass(frozen=True)
class Setting:
    """One way to search: by shared words, by BM25, by meaning over whole
    passages, by meaning over children of at least size words, with or
    without a context line in front of each child, by meaning and BM25
    merged into one list, by meaning with the first passages sorted again
    by a reranker, or the same after a model changed the question; and the
    embedding model that makes the vectors (none for a search by words)."""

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
            "E5, children with a context line",
            "children",
            E5,
            context=True,
        ),
        Setting("e5-children", "E5, children of 20 words", "children", E5),
        Setting(
            "hybrid",
            "E5 and BM25, merged by reciprocal rank fusion",
            "hybrid",
            E5,
            context=True,
        ),
        Setting(
            "rerank",
            "E5's first 30, reranked by bge-reranker-v2-m3 (DocQA now)",
            "rerank",
            E5,
            context=True,
        ),
        Setting(
            "route",
            "rerank, inside the part Qwen3 1.7B routes the question to",
            "route",
            E5,
            context=True,
        ),
        Setting(
            "rewrite",
            "rerank, E5 searching the question rewritten by Qwen3 1.7B",
            "rewrite",
            E5,
            context=True,
        ),
        Setting(
            "multi-query",
            "rerank, E5 searching the question and three versions of it",
            "multi-query",
            E5,
            context=True,
        ),
        Setting(
            "decompose",
            "rerank, one search for each smaller question Qwen3 1.7B"
            " splits the question into",
            "decompose",
            E5,
            context=True,
        ),
        Setting(
            "multi-step",
            "rerank, then one more search Qwen3 1.7B asks for after"
            " reading what was found",
            "multi-step",
            E5,
            context=True,
        ),
        Setting(
            "tool",
            "Qwen3 1.7B gets the search (rerank) as a tool and decides"
            " whether, what and how often to search",
            "tool",
            E5,
            context=True,
        ),
        Setting(
            "tool-forced",
            "tool, the first call made to ask for a search",
            "tool-forced",
            E5,
            context=True,
        ),
        Setting(
            "tool-first",
            "tool, after DocQA searched the question itself first",
            "tool-first",
            E5,
            context=True,
        ),
        Setting(
            "hypothetical",
            "rerank, E5 searching a hypothetical answer by Qwen3 1.7B",
            "hypothetical",
            E5,
            context=True,
        ),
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
# from Module 1 to Module 4, oldest first, then E5, and the setting it uses
# now, E5 with a reranker.
DEFAULT = ("keywords", "passages", "children", "context", "e5", "rerank")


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


def meaning_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
    depth: int,
    allowed_each: list[set[int]] | None = None,
) -> tuple[list[list[int]], int]:
    """The numbers of the first depth passages a search by meaning finds
    for each case, best first, among the passages the case's reader may
    read (or, given allowed_each, among each case's own allowed ones), and
    how many vectors it searched."""
    from docqa.embed import embed_question

    if allowed_each is None:
        by_reader = allowed_by_reader(passages)
        allowed_each = [by_reader[case.reader] for case in cases]
    meaning = meaning_index(setting, passages, folder)
    if meaning.embedded:
        print(
            f"{setting.name}: embedded {meaning.embedded} chunks",
            file=sys.stderr,
        )
    found = [
        nearest_allowed(
            meaning,
            embed_question(meaning.model, case.question),
            allowed,
            depth,
        )
        for case, allowed in zip(cases, allowed_each, strict=True)
    ]
    return found, len(meaning.vectors)


def nearest_allowed(
    meaning: MeaningIndex, vector: list[float], allowed: set[int], depth: int
) -> list[int]:
    """The numbers of the depth passages closest to vector, best first,
    among the allowed ones."""
    kept = [
        (child, parent)
        for child, parent in zip(
            meaning.vectors, meaning.parents, strict=True
        )
        if parent in allowed
    ]
    closest = nearest_parents(
        vector,
        [child for child, _ in kept],
        [parent for _, parent in kept],
        k=depth,
    )
    return [number for number, _ in closest]


def bm25_lists(
    cases: list[Case], passages: list[Passage], depth: int
) -> list[list[int]]:
    """The numbers of the first depth passages BM25 finds for each case,
    best first, among the passages the case's reader may read."""
    allowed = allowed_by_reader(passages)
    scored = build_bm25(passages)
    return [
        [
            number
            for number, _ in bm25_search(
                scored, case.question, depth, allowed[case.reader]
            )
        ]
        for case in cases
    ]


def reranked_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
    allowed_each: list[set[int]] | None = None,
) -> tuple[list[list[int]], int]:
    """For each case, the first RANK_DEPTH of the RERANK_DEPTH passages a
    search by meaning finds, after the reranker sorted them again, and how
    many vectors the search by meaning searched."""
    from docqa.rerank import (
        RERANK_DEPTH,
        RERANKER,
        SCORES_VERSION,
        load_pair_scores,
        load_reranker,
        rerank,
        save_pair_scores,
        scores_path,
    )
    from docqa.versions import model_revision

    by_meaning, vectors = meaning_lists(
        setting, cases, passages, folder, RERANK_DEPTH, allowed_each
    )
    model = load_reranker()
    # The reranker's scores are saved by question and passage text, so a
    # pair it read in an earlier run, on this commit or another, is not
    # read again: on CPU each pair is the slowest part of a measurement.
    path = scores_path(folder, RERANKER)
    made_by: dict[str, str | int | None] = {
        "version": SCORES_VERSION,
        "model": RERANKER,
        "revision": model_revision(RERANKER),
    }
    saved = load_pair_scores(path, made_by)
    before = len(saved)
    pairs = 0
    numbers = []
    for case, found in zip(cases, by_meaning, strict=True):
        reranked = rerank(
            model,
            case.question,
            [(number, passages[number - 1]) for number in found],
            saved,
        )
        pairs += len(reranked)
        numbers.append([number for number, _ in reranked[:RANK_DEPTH]])
    scored = len(saved) - before
    if scored:
        save_pair_scores(path, made_by, saved)
    print(
        f"{setting.name}: reranked {pairs} pairs, {scored} new, "
        f"{pairs - scored} saved before",
        file=sys.stderr,
    )
    return numbers, vectors


def case_routes(
    cases: list[Case], passages: list[Passage], folder: Path
) -> list[dict[str, float]]:
    """The router's label scores for each case, among the labels its
    reader is offered. Scores saved by an earlier run are used again."""
    from docqa.route import labels_for, routed_scores

    allowed = allowed_by_reader(passages)
    asked = [
        (case.question, labels_for(passages, allowed[case.reader]))
        for case in cases
    ]
    scores, count = routed_scores(folder, asked)
    if count:
        print(f"routed {count} questions", file=sys.stderr)
    return scores


def routed_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> tuple[list[list[int]], int]:
    """As the reranker's lists, but each case searched only inside the
    part the router sends it to, or everywhere when it names no part."""
    from docqa.route import choose, narrowed

    allowed = allowed_by_reader(passages)
    allowed_each = [
        narrowed(passages, allowed[case.reader], choose(scores))
        for case, scores in zip(
            cases, case_routes(cases, passages, folder), strict=True
        )
    ]
    return reranked_lists(setting, cases, passages, folder, allowed_each)


def changed_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> tuple[list[list[int]], int]:
    """For each case, the first RANK_DEPTH passages after a model changed
    the question (the setting's search names how), E5 searched what it
    wrote, and the reranker sorted the first RERANK_DEPTH found by the
    case's own question; and how many vectors E5 searched."""
    from docqa.embed import embed, embed_question
    from docqa.rerank import RERANK_DEPTH, load_reranker, rerank
    from docqa.rewrite import search_texts, written_texts

    kind = setting.search
    written, count = written_texts(
        folder, kind, [case.question for case in cases]
    )
    if count:
        print(f"{setting.name}: wrote {count} texts", file=sys.stderr)
    allowed = allowed_by_reader(passages)
    meaning = meaning_index(setting, passages, folder)
    model = load_reranker()
    numbers = []
    for case, text in zip(cases, written, strict=True):
        texts, as_passage = search_texts(kind, case.question, text)
        if as_passage:
            vectors = embed(meaning.model, texts)
        else:
            vectors = [embed_question(meaning.model, one) for one in texts]
        lists = [
            nearest_allowed(
                meaning, vector, allowed[case.reader], RERANK_DEPTH
            )
            for vector in vectors
        ]
        found = [number for number, _ in fuse(lists)][:RERANK_DEPTH]
        reranked = rerank(
            model,
            case.question,
            [(number, passages[number - 1]) for number in found],
        )
        numbers.append([number for number, _ in reranked[:RANK_DEPTH]])
    return numbers, len(meaning.vectors)


def reranked_search(
    meaning: MeaningIndex,
    reranker: CrossEncoder,
    passages: list[Passage],
    allowed: set[int],
) -> Search:
    """One search of the decompose and multi-step settings: E5's first
    RERANK_DEPTH passages for a text, among the allowed ones, sorted by
    the reranker against that same text."""
    from docqa.embed import embed_question
    from docqa.rerank import RERANK_DEPTH, rerank

    def search(text: str) -> list[tuple[int, float]]:
        found = nearest_allowed(
            meaning,
            embed_question(meaning.model, text),
            allowed,
            RERANK_DEPTH,
        )
        return rerank(
            reranker,
            text,
            [(number, passages[number - 1]) for number in found],
        )

    return search


def several_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> tuple[list[list[int]], int]:
    """For each case, the first RANK_DEPTH passages after several searches,
    each E5's first RERANK_DEPTH sorted by the reranker against its own
    text: one search per smaller question (decompose), or the question,
    then each search the model asks for after reading (multi-step). The
    lists take turns. Also how many vectors E5 searched."""
    from docqa.decompose import Writer, decomposed, multi_step
    from docqa.rerank import load_reranker

    allowed = allowed_by_reader(passages)
    meaning = meaning_index(setting, passages, folder)
    model = load_reranker()
    writer = Writer(folder)
    numbers = []
    try:
        for case in cases:
            search = reranked_search(
                meaning, model, passages, allowed[case.reader]
            )
            if setting.search == "decompose":
                _, taken = decomposed(writer, case.question, search)
            else:
                _, taken = multi_step(writer, case.question, search, passages)
            numbers.append([number for number, _ in taken[:RANK_DEPTH]])
    finally:
        # What the model wrote is kept, even when a run stops halfway.
        writer.save()
    if writer.written:
        print(
            f"{setting.name}: wrote {writer.written} texts", file=sys.stderr
        )
    return numbers, len(meaning.vectors)


def tool_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> tuple[list[list[int]], int]:
    """For each case, the first RANK_DEPTH passages of the searches the
    model asked for, with the search as a tool: each search E5's first
    RERANK_DEPTH sorted by the reranker against the model's query, the
    lists taking turns. A case the model searched nothing for has an
    empty list. Also how many vectors E5 searched."""
    from docqa.rerank import load_reranker
    from docqa.tool import Chooser, tool_search

    allowed = allowed_by_reader(passages)
    meaning = meaning_index(setting, passages, folder)
    model = load_reranker()
    chooser = Chooser(folder)
    starts = {"tool-forced": "forced", "tool-first": "first"}
    start = starts.get(setting.search, "auto")
    numbers = []
    try:
        for case in cases:
            search = reranked_search(
                meaning, model, passages, allowed[case.reader]
            )
            searched = tool_search(
                case.question, chooser.reply, search, passages, start
            )
            numbers.append(
                [number for number, _ in searched.found[:RANK_DEPTH]]
            )
    finally:
        # What the model wrote is kept, even when a run stops halfway.
        chooser.save()
    if chooser.written:
        print(
            f"{setting.name}: wrote {chooser.written} replies",
            file=sys.stderr,
        )
    return numbers, len(meaning.vectors)


def search_lists(
    setting: Setting,
    cases: list[Case],
    passages: list[Passage],
    folder: Path,
) -> tuple[list[list[Passage]], int]:
    """The first RANK_DEPTH passages the setting finds for each case, best
    first, among the passages the case's reader may read, and how many
    vectors it searched: 0 for a search by words or by BM25."""
    if setting.search == "keywords":
        allowed = allowed_by_reader(passages)
        index = build_index(passages)
        numbers = [
            [
                number
                for number, _ in search(
                    index, case.question, RANK_DEPTH, allowed[case.reader]
                )
            ]
            for case in cases
        ]
        vectors = 0
    elif setting.search == "bm25":
        numbers = bm25_lists(cases, passages, RANK_DEPTH)
        vectors = 0
    elif setting.search == "hybrid":
        # Each search hands over its first FUSE_DEPTH passages; the merged
        # list keeps the first RANK_DEPTH.
        by_meaning, vectors = meaning_lists(
            setting, cases, passages, folder, FUSE_DEPTH
        )
        by_words = bm25_lists(cases, passages, FUSE_DEPTH)
        numbers = [
            [number for number, _ in fuse([meaning, words])[:RANK_DEPTH]]
            for meaning, words in zip(by_meaning, by_words, strict=True)
        ]
    elif setting.search == "rerank":
        numbers, vectors = reranked_lists(setting, cases, passages, folder)
    elif setting.search == "route":
        numbers, vectors = routed_lists(setting, cases, passages, folder)
    elif setting.search in ("decompose", "multi-step"):
        numbers, vectors = several_lists(setting, cases, passages, folder)
    elif setting.search in ("tool", "tool-forced", "tool-first"):
        numbers, vectors = tool_lists(setting, cases, passages, folder)
    elif setting.search in ("rewrite", "multi-query", "hypothetical"):
        numbers, vectors = changed_lists(setting, cases, passages, folder)
    else:
        numbers, vectors = meaning_lists(
            setting, cases, passages, folder, RANK_DEPTH
        )
    found = [[passages[number - 1] for number in case] for case in numbers]
    return found, vectors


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
