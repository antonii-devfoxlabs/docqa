import sys
from pathlib import Path
from typing import Any, cast

import pytest
from helpers import read_all
from sentence_transformers import SentenceTransformer

from docqa import embed as embed_module
from docqa.cli import main
from docqa.embed import passage_text, token_count
from docqa.ingest import readable_files, to_markdown


class Tokenizer:
    """Stands in for a model's tokenizer: one token a word, plus a start
    and an end mark, as real tokenizers add."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, text: str, verbose: bool = True) -> dict[str, Any]:
        self.calls.append({"text": text, "verbose": verbose})
        return {"input_ids": [0] + [1] * len(text.split()) + [2]}


class CountingModel:
    """Stands in for the embedding model: a word tokenizer, a limit of
    100 tokens and the prompts given, so no test downloads the real
    model."""

    def __init__(self, prompts: dict[str, str] | None = None) -> None:
        self.tokenizer = Tokenizer()
        self.max_seq_length = 100
        self.prompts = prompts or {}


def counting(name: str = "") -> SentenceTransformer:
    return cast(SentenceTransformer, CountingModel())


def words(text: str) -> int:
    """What CountingModel counts in a text: its words and two marks."""
    return len(text.split()) + 2


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_token_count_includes_the_start_and_end_marks() -> None:
    assert token_count(counting(), "Unused items within 60 days") == 7


def test_token_count_includes_the_document_prompt() -> None:
    model = cast(
        SentenceTransformer, CountingModel({"document": "passage: "})
    )
    assert token_count(model, "Unused items") == 5


def test_token_count_asks_the_tokenizer_not_to_warn() -> None:
    model = CountingModel()
    token_count(cast(SentenceTransformer, model), "a long text " * 300)
    assert model.tokenizer.calls[0]["verbose"] is False


def test_sizes_counts_every_passage(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.setattr(embed_module, "load_model", counting)
    run(monkeypatch, "sizes", "--documents", str(documents))
    lengths = sorted(words(passage_text(p)) for p in read_all(documents))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "132 passages, in tokens of "
        "ibm-granite/granite-embedding-107m-multilingual"
    )
    middle = lengths[len(lengths) // 2]
    assert lines[1] == (
        f"shortest {lengths[0]}, middle {middle}, longest {lengths[-1]}"
    )
    # The stand-in model reads 100 words; the workshop talk's chunks are
    # 100 words plus their heading, so they are listed.
    longer = [length for length in lengths if length > 100]
    assert longer
    assert lines[2] == f"longer than the 100 tokens it reads: {len(longer)}"
    assert len(lines) == 3 + len(longer)


def test_sizes_files_counts_whole_files_and_lists_the_long_ones(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(embed_module, "load_model", counting)
    run(monkeypatch, "sizes", "--files", "--documents", str(documents))
    lengths = {
        path.name: words(to_markdown(path))
        for path in readable_files(documents)
    }
    longer = sorted(
        ((length, name) for name, length in lengths.items() if length > 100),
        reverse=True,
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("12 files, in tokens of ")
    assert lines[2] == f"longer than the 100 tokens it reads: {len(longer)}"
    assert lines[3:] == [f"{length:>5}  {name}" for length, name in longer]
    # The longest file comes first.
    assert lines[3].endswith(max(lengths, key=lambda name: lengths[name]))


def test_sizes_names_the_model_it_counts_with(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    loaded: list[str] = []

    def record(name: str = "") -> SentenceTransformer:
        loaded.append(name)
        return counting()

    monkeypatch.setattr(embed_module, "load_model", record)
    other = "sentence-transformers/all-MiniLM-L6-v2"
    folder = str(documents)
    run(monkeypatch, "sizes", "--files", "--documents", folder)
    run(
        monkeypatch,
        "sizes",
        "--files",
        "--documents",
        folder,
        "--model",
        other,
    )
    assert loaded == [
        "ibm-granite/granite-embedding-107m-multilingual",
        other,
    ]
    assert f"12 files, in tokens of {other}" in capsys.readouterr().out


def test_sizes_of_passages_needs_an_ingest_first(
    monkeypatch: pytest.MonkeyPatch, documents: Path
) -> None:
    monkeypatch.setattr(embed_module, "load_model", counting)
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "sizes", "--documents", str(documents))
    assert str(stop.value) == (
        f"docqa: nothing ingested yet; run: docqa ingest {documents}"
    )
