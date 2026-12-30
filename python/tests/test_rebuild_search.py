"""The framework's version of the search step, with stand-ins for the
models. Skipped without the trials group."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core import MockEmbedding, VectorStoreIndex
from llama_index.core.schema import MetadataMode, NodeWithScore

from docqa.compare import score_setting
from docqa.evaluate import Case, Label
from docqa.ingest import Metadata, Passage
from docqa.rerank import RERANK_DEPTH

sys.path.insert(0, str(Path(__file__).parent.parent / "trials"))

import rebuild_search


def passage(source: str, text: str, access: str = "public") -> Passage:
    return Passage(source, "Heading", text, Metadata("", "", "", access))


def case(source: str, reader: str = "customer") -> Case:
    return Case(source, "plain", reader, [Label(source, "Heading", "")], [])


class LongestFirst:
    """Stands in for the reranker: the longer the text, the better."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(len(text)) for _, text in pairs]


def index_of(passages: list[Passage]) -> VectorStoreIndex:
    return VectorStoreIndex(
        [
            rebuild_search.passage_node(number, one)
            for number, one in enumerate(passages, start=1)
        ],
        embed_model=MockEmbedding(embed_dim=2),
    )


def test_the_model_never_reads_the_number_or_the_access() -> None:
    node = rebuild_search.passage_node(7, passage("a.md", "Mugs."))
    for mode in (MetadataMode.EMBED, MetadataMode.LLM):
        assert node.get_content(mode) == "Heading\nMugs."


def test_a_customer_never_gets_a_staff_passage() -> None:
    passages = [
        passage("staff.md", "Discount.", "staff"),
        passage("a.md", "Mugs."),
    ]
    cases = [case("a.md"), case("staff.md", "staff")]
    searched = rebuild_search.framework_search(
        index_of(passages), cases, passages, 10, None
    )
    assert [one.source for one in searched.lists[0]] == ["a.md"]
    assert searched.counts == [1, 2]


def test_take_counts_chunks_and_not_passages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = " ".join(
        f"Sentence {n} about mugs and their glaze here." * 3 for n in range(4)
    )
    passages = [passage("a.md", text), passage("b.md", text)]
    monkeypatch.setattr(
        rebuild_search,
        "context_lines",
        lambda folder, all_passages, small: ([""] * len(small), 0),
    )
    nodes = rebuild_search.child_nodes(passages, Path())
    assert len(nodes) > 2
    index = VectorStoreIndex(
        objects=nodes, embed_model=MockEmbedding(embed_dim=2)
    )
    searched = rebuild_search.framework_search(
        index, [case("a.md")], passages, len(nodes), None
    )
    assert searched.counts == [2]
    assert sorted(one.source for one in searched.lists[0]) == ["a.md", "b.md"]


def test_the_reranker_sorts_again_and_saves_its_scores() -> None:
    passages = [passage("a.md", "Short."), passage("b.md", "Much longer.")]
    saved: dict[str, float] = {}
    reranker = rebuild_search.SavedReranker(passages, saved, LongestFirst())
    nodes = [
        NodeWithScore(node=rebuild_search.passage_node(number, one), score=1)
        for number, one in enumerate(passages, start=1)
    ]
    ranked = reranker.postprocess_nodes(nodes, query_str="Mug?")
    assert [item.node.metadata["number"] for item in ranked] == [2, 1]
    assert len(saved) == 2


def test_the_reranker_reads_as_many_passages_as_in_docqa() -> None:
    passages = [passage(f"{n}.md", "Mug " * n) for n in range(1, 41)]
    saved: dict[str, float] = {}
    reranker = rebuild_search.SavedReranker(passages, saved, LongestFirst())
    nodes = [
        NodeWithScore(node=rebuild_search.passage_node(number, one), score=1)
        for number, one in enumerate(passages, start=1)
    ]
    ranked = reranker.postprocess_nodes(nodes, query_str="Mug?")
    assert len(ranked) == len(saved) == RERANK_DEPTH
    assert ranked[0].node.metadata["number"] == RERANK_DEPTH


def test_report_names_the_questions_that_differ() -> None:
    passages = [passage("a.md", "Mugs."), passage("b.md", "Lamps.")]
    cases = [case("a.md"), case("b.md")]
    ours = [[passages[0]], [passages[1]]]
    theirs = [[passages[0]], [passages[0]]]
    lines = rebuild_search.report(
        cases,
        score_setting("DocQA", cases, ours, 0),
        score_setting("LlamaIndex", cases, theirs, 0),
        same=1,
        counts=[1, 3],
        changed=True,
    ).split("\n")
    assert lines[1] == "DocQA           2      1.00  1.00"
    assert lines[2] == "LlamaIndex      1      0.50  0.50"
    assert lines[3] == ("2 questions: LlamaIndex better on 0, worse on 1")
    assert lines[5] == ("passages it kept: 2.0 on average, 1 at least")
    assert lines[6] == "  - b.md"


def test_a_chunk_holds_a_passage_with_most_of_its_words() -> None:
    whole = passage("a.md", "mugs lamps bowls plates vases")
    most = passage("a.md", "mugs lamps bowls plates")
    half = passage("a.md", "mugs lamps")
    assert rebuild_search.holds(most, whole)
    assert not rebuild_search.holds(half, whole)
    assert not rebuild_search.holds(passage("b.md", whole.text), whole)
