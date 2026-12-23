import sys
from pathlib import Path
from typing import cast

import pytest
from helpers import read_all
from sentence_transformers import SentenceTransformer
from test_similarity import MapModel

from docqa import embed as embed_module
from docqa.cli import main
from docqa.embed import MODEL
from docqa.ingest import CHILD_WORDS, Metadata, Passage, child_chunks
from docqa.parents import children, nearest_parents
from docqa.vectors import vectors_path

DOCUMENTS = Path(__file__).parents[2] / "documents"
GRANITE = "ibm-granite/granite-embedding-107m-multilingual"
META = Metadata("Stockist API", "2026-12-15", "", "public")


def words(count: int) -> str:
    """A sentence of count words."""
    return " ".join(["word"] * (count - 1)) + " end."


def test_sentences_are_joined_until_a_child_has_child_words() -> None:
    text = " ".join([words(8), words(9), words(5), words(30), words(25)])
    assert child_chunks(text) == [
        " ".join([words(8), words(9), words(5)]),
        words(30),
        words(25),
    ]


def test_sentences_left_over_join_the_last_child() -> None:
    text = " ".join([words(25), words(6)])
    assert child_chunks(text) == [text]


def test_a_text_shorter_than_child_words_is_one_child() -> None:
    assert child_chunks("Sixty requests a minute.") == [
        "Sixty requests a minute."
    ]


def test_children_hold_every_word_of_their_passage_in_order() -> None:
    for passage in read_all(DOCUMENTS):
        found = child_chunks(passage.text)
        assert " ".join(found).split() == passage.text.split()
        if len(passage.text.split()) >= CHILD_WORDS:
            assert all(len(child.split()) >= CHILD_WORDS for child in found)


def test_each_child_keeps_its_parents_heading_and_number() -> None:
    passages = [
        Passage("stockist-api.md", "Limits", "Sixty a minute.", META),
        Passage(
            "stockist-api.md", "Errors", f"{words(20)} {words(21)}", META
        ),
    ]
    found, parents = children(passages)
    headings = [child.heading for child in found]
    assert headings == ["Limits", "Errors", "Errors"]
    assert [child.text for child in found] == [
        "Sixty a minute.",
        words(20),
        words(21),
    ]
    assert parents == [1, 2, 2]


def test_a_parent_counts_once_with_the_score_of_its_best_child() -> None:
    vectors = [[0.6, 0.8], [1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]
    parents = [1, 2, 2, 3]
    found = nearest_parents([1.0, 0.0], vectors, parents, k=2)
    # Scores come back as float32 numbers: 0.6 to about seven digits.
    assert found == [(2, 1.0), (1, pytest.approx(0.6))]


def test_fewer_parents_than_k_gives_every_parent() -> None:
    found = nearest_parents([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [1, 1])
    assert found == [(1, 1.0)]


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_search_by_meaning_finds_children_and_prints_their_parents(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    model = MapModel()
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, model),
    )
    folder = str(documents)
    question = "How long can I send a mug back?"
    run(monkeypatch, "search", question, "--meaning", "--documents", folder)
    out = capsys.readouterr().out
    numbers = [int(line.split()[0]) for line in out.splitlines()]
    # Passage 83 has two children; it is printed once.
    assert numbers == [83, 1, 2]
    unused_items = [text for text in model.passages if "Unused" in text]
    assert len(unused_items) == 2


def test_search_and_map_keep_their_own_vectors(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, MapModel()),
    )
    folder = str(documents)
    picture = str(tmp_path / "map.svg")
    run(monkeypatch, "search", "mug", "--meaning", "--documents", folder)
    run(monkeypatch, "map", "--documents", folder, "--out", picture)
    capsys.readouterr()
    run(monkeypatch, "search", "mug", "--meaning", "--documents", folder)
    assert capsys.readouterr().err == ""
    assert vectors_path(documents, MODEL).is_file()
    assert vectors_path(documents, MODEL, "children").is_file()
