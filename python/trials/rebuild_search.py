"""DocQA's search step, built a second time with LlamaIndex.

Both searches get the same passages, the same embedding model, the same
reranker and the same questions. So when the score differs, the search
step is the reason. With --own-chunks, LlamaIndex cuts the files itself
and nothing sorts its chunks again, so several things change at once."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import QueryBundle, VectorStoreIndex
from llama_index.core.constants import DEFAULT_SIMILARITY_TOP_K
from llama_index.core.llms import MockLLM
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import IndexNode, NodeWithScore, TextNode
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from look_inside import chosen_index
from pydantic import PrivateAttr

from docqa.compare import (
    SETTINGS,
    SettingScores,
    better_worse,
    score_setting,
    search_lists,
)
from docqa.context import context_lines, contextual
from docqa.embed import MODEL, PROMPTS, passage_text
from docqa.evaluate import (
    FOUND_TOP,
    RANK_DEPTH,
    Case,
    labelled,
    load_cases,
    search_found,
)
from docqa.ingest import Metadata, Passage, without_duplicates
from docqa.parents import children
from docqa.readers import READERS
from docqa.rerank import (
    RERANK_DEPTH,
    RERANKER,
    LazyReranker,
    load_pair_scores,
    load_reranker,
    rerank,
    save_pair_scores,
    scores_made_by,
    scores_path,
)
from docqa.search import words
from docqa.store import load_store, store_path, stored_passages

DOCUMENTS = Path("../documents")
CASES = [Path("../evals/questions.json"), Path("../evals/synthetic.json")]
# What a passage's text does not say: its number and who may read it.
HIDDEN = ["number", "access"]
# How much of a passage's words a chunk must hold to count as holding it.
MOST = 0.8


@dataclass
class Searched:
    """What one search found for each case, best first, and how many
    passages it found for each."""

    lists: list[list[Passage]]
    counts: list[int]


class SavedReranker(BaseNodePostprocessor):
    """DocQA's reranker in the place LlamaIndex has for one. It reads the
    first 30 passages of a search, as in DocQA, and each pair of question
    and passage only once: the scores are saved."""

    _passages: list[Passage] = PrivateAttr()
    _saved: dict[str, float] = PrivateAttr()
    _model: Any = PrivateAttr()

    def __init__(
        self, passages: list[Passage], saved: dict[str, float], model: Any
    ) -> None:
        super().__init__()
        self._passages = passages
        self._saved = saved
        self._model = model

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        if query_bundle is None:
            raise ValueError("a reranker needs the question")
        by_number = {
            node.metadata["number"]: node for node in nodes[:RERANK_DEPTH]
        }
        ranked = rerank(
            self._model,
            query_bundle.query_str,
            [(number, self._passages[number - 1]) for number in by_number],
            self._saved,
        )
        return [
            NodeWithScore(node=by_number[number].node, score=score)
            for number, score in ranked
        ]


def passage_node(number: int, passage: Passage) -> TextNode:
    """One of DocQA's passages as a node, LlamaIndex's word for a chunk.
    Search reads its text and never its number."""
    return TextNode(
        text=passage_text(passage),
        metadata={"number": number, "access": passage.meta.access},
        excluded_embed_metadata_keys=HIDDEN,
        excluded_llm_metadata_keys=HIDDEN,
    )


def child_nodes(passages: list[Passage], folder: Path) -> list[IndexNode]:
    """DocQA's children with their context lines. Each one leads to its
    passage: search finds the child and returns the passage."""
    small, parents = children(passages)
    lines, _ = context_lines(folder, passages, small)
    whole = [
        passage_node(number, passage)
        for number, passage in enumerate(passages, start=1)
    ]
    nodes = []
    for child, number in zip(contextual(small, lines), parents, strict=True):
        node = IndexNode.from_text_node(
            passage_node(number, child), index_id=str(number)
        )
        node.obj = whole[number - 1]
        nodes.append(node)
    return nodes


def e5() -> HuggingFaceEmbedding:
    """DocQA's embedding model, with the two marks it was trained with."""
    return HuggingFaceEmbedding(
        MODEL,
        cache_folder=HF_HUB_CACHE,
        query_instruction=PROMPTS[MODEL]["query"],
        text_instruction=PROMPTS[MODEL]["document"],
    )


def may_read(reader: str) -> MetadataFilters:
    """The rule of access.toml as a filter, applied before the search."""
    return MetadataFilters(
        filters=[
            MetadataFilter(
                key="access",
                value=list(READERS[reader]),
                operator=FilterOperator.IN,
            )
        ]
    )


def framework_search(
    index: VectorStoreIndex,
    cases: list[Case],
    passages: list[Passage],
    take: int,
    reranker: SavedReranker | None,
) -> Searched:
    """Every case searched by LlamaIndex. take is its similarity_top_k:
    how many nodes it takes before anything sorts them again."""
    engines = {
        reader: index.as_query_engine(
            # Only the search runs here: no model writes an answer.
            llm=MockLLM(),
            similarity_top_k=take,
            filters=may_read(reader),
            node_postprocessors=[reranker] if reranker else [],
        )
        for reader in READERS
    }
    lists = []
    counts = []
    for case in cases:
        found = engines[case.reader].retrieve(QueryBundle(case.question))
        numbers = [item.node.metadata["number"] for item in found]
        counts.append(len(numbers))
        lists.append([passages[number - 1] for number in numbers])
    return Searched([found[:RANK_DEPTH] for found in lists], counts)


def report(
    cases: list[Case],
    ours: SettingScores,
    theirs: SettingScores,
    same: int,
    counts: list[int],
    changed: bool = False,
) -> str:
    """Both scores, one under the other, then the cases that differ."""
    lines = [f"{'':<12}found  recall@{FOUND_TOP}   MRR"]
    lines += [
        f"{row.name:<12}{row.found:>5}  {row.recall:>8.2f}  {row.mrr:>4.2f}"
        for row in (ours, theirs)
    ]
    better, worse = better_worse(ours.case_recall, theirs.case_recall)
    lines += [
        f"{len(cases)} questions: LlamaIndex better on {better}, "
        f"worse on {worse}",
        f"the same first {FOUND_TOP} passages: {same} of {len(cases)}",
        f"passages it kept: {sum(counts) / len(counts):.1f} on "
        f"average, {min(counts)} at least",
    ]
    if changed:
        lines += [
            f"  {'+' if new > old else '-'} {case.question}"
            for case, old, new in zip(
                cases, ours.case_recall, theirs.case_recall, strict=True
            )
            if new != old
        ]
    return "\n".join(lines)


def holds(chunk: Passage, passage: Passage) -> bool:
    """A looser rule than a label: the chunk is from the passage's file
    and holds most of its words."""
    wanted = words(passage.text)
    shared = wanted & words(chunk.text)
    return chunk.source == passage.source and len(shared) >= MOST * len(
        wanted
    )


def own_chunks(
    cases: list[Case], ours: list[list[Passage]], passages: list[Passage]
) -> str:
    """LlamaIndex cuts the public files itself and searches its chunks.
    Only customers' questions, since it reads no staff file."""
    retriever = chosen_index().as_retriever(similarity_top_k=FOUND_TOP)
    pairs = [
        (case, found[:FOUND_TOP])
        for case, found in zip(cases, ours, strict=True)
        if case.reader == "customer"
    ]
    lines = [f"{len(pairs)} questions of customers"]
    theirs = [
        (
            case,
            [
                Passage(
                    source=item.node.metadata["file"],
                    heading="",
                    text=item.node.get_content(),
                    meta=Metadata("", "", "", "public"),
                )
                for item in retriever.retrieve(case.question)
            ],
        )
        for case, _ in pairs
    ]
    lines.append(f"{'':<12}by the labels  by most words  words to read")
    for name, searched in (("DocQA", pairs), ("LlamaIndex", theirs)):
        by_label = sum(search_found(case, found) for case, found in searched)
        held = sum(
            any(
                holds(chunk, passage)
                for chunk in found
                for passage in labelled(passages, case)
            )
            for case, found in searched
        )
        length = sum(
            len(chunk.text.split())
            for _, found in searched
            for chunk in found
        )
        lines.append(
            f"{name:<12}{by_label:>13}  {held:>13}"
            f"  {length / len(searched):>13.0f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own-chunks", action="store_true")
    parser.add_argument("--children", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--changed", action="store_true")
    parser.add_argument(
        "--main",
        action="store_true",
        help="only questions.json: quick without a graphics chip",
    )
    parser.add_argument("--take", type=int, default=DEFAULT_SIMILARITY_TOP_K)
    options = parser.parse_args()
    store = load_store(store_path(DOCUMENTS))
    passages, _ = without_duplicates(stored_passages(store))
    paths = CASES[:1] if options.main else CASES
    cases = [case for path in paths for case in load_cases(path)]
    ours, _ = search_lists(SETTINGS["rerank"], cases, passages, DOCUMENTS)
    if options.own_chunks:
        print(own_chunks(cases, ours, passages))
        return
    if options.children:
        index = VectorStoreIndex(
            objects=child_nodes(passages, DOCUMENTS), embed_model=e5()
        )
    else:
        index = VectorStoreIndex(
            [passage_node(*pair) for pair in enumerate(passages, start=1)],
            embed_model=e5(),
        )
    path = scores_path(DOCUMENTS, RERANKER)
    saved = load_pair_scores(path, scores_made_by())
    before = len(saved)
    reranker = SavedReranker(passages, saved, LazyReranker(load_reranker))
    searched = framework_search(
        index,
        cases,
        passages,
        options.take,
        reranker if options.rerank else None,
    )
    if len(saved) > before:
        save_pair_scores(path, scores_made_by(), saved)
    same = sum(
        mine[:FOUND_TOP] == other[:FOUND_TOP]
        for mine, other in zip(ours, searched.lists, strict=True)
    )
    print(
        report(
            cases,
            score_setting("DocQA", cases, ours, 0),
            score_setting("LlamaIndex", cases, searched.lists, 0),
            same,
            searched.counts,
            options.changed,
        )
    )


if __name__ == "__main__":
    main()
