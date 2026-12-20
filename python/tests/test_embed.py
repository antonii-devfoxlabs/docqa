import subprocess
import sys
from typing import Any, cast

import pytest
from sentence_transformers import SentenceTransformer

from docqa import embed as embed_module
from docqa.cli import main
from docqa.embed import embed, passage_text
from docqa.ingest import Metadata, Passage


class FakeModel:
    """Stands in for the embedding model: three numbers per text, made
    from the text's length, so no test downloads the real model."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> list[list[Any]]:
        self.seen.extend(texts)
        return [[len(text), 0.5, -1] for text in texts]


def fake() -> SentenceTransformer:
    return cast(SentenceTransformer, FakeModel())


def test_embed_gives_one_vector_per_text_in_order() -> None:
    assert embed(fake(), ["mug", "a teapot"]) == [
        [3.0, 0.5, -1.0],
        [8.0, 0.5, -1.0],
    ]


def test_every_number_is_a_float() -> None:
    [vector] = embed(fake(), ["mug"])
    assert all(type(number) is float for number in vector)


def test_vectors_have_the_same_length_for_short_and_long_texts() -> None:
    short, long = embed(fake(), ["mug", "a very long passage " * 50])
    assert len(short) == len(long)


def test_passage_text_puts_the_heading_before_the_text() -> None:
    meta = Metadata("Returns policy", "2026-12-01", "", "public")
    passage = Passage("returns-policy.md", "Unused items", "60 days.", meta)
    assert passage_text(passage) == "Unused items\n60 days."


def test_the_model_is_the_open_weight_minilm() -> None:
    assert embed_module.MODEL == "sentence-transformers/all-MiniLM-L6-v2"


def test_embed_command_prints_the_length_and_the_first_numbers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(embed_module, "load_model", fake)
    monkeypatch.setattr(sys, "argv", ["docqa", "embed", "mug"])
    main()
    assert capsys.readouterr().out == (
        "3 numbers from sentence-transformers/all-MiniLM-L6-v2\n"
        "first 8:  3.0000  0.5000 -1.0000\n"
    )


def test_the_command_line_does_not_load_pytorch_until_embed() -> None:
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, docqa.cli; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout == "False\n"
