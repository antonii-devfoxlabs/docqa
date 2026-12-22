import subprocess
import sys
from typing import Any, cast

import pytest
from sentence_transformers import SentenceTransformer

from docqa import embed as embed_module
from docqa.cli import main
from docqa.embed import embed, embed_question, passage_text
from docqa.ingest import Metadata, Passage
from docqa.similarity import length, normalize


class FakeModel:
    """Stands in for the embedding model: three numbers per text, made
    from the text's length, so no test downloads the real model."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode_document(self, texts: list[str]) -> list[list[Any]]:
        self.seen.extend(texts)
        return [[len(text), 0.5, -1] for text in texts]

    def encode_query(self, texts: list[str]) -> list[list[Any]]:
        # A question comes out with 1.0 in the middle, a passage with 0.5,
        # so a test can tell which way a text was embedded.
        self.seen.extend(texts)
        return [[len(text), 1.0, -1] for text in texts]


def fake(name: str = "") -> SentenceTransformer:
    return cast(SentenceTransformer, FakeModel())


def test_embed_gives_one_vector_per_text_in_order() -> None:
    assert embed(fake(), ["mug", "a teapot"]) == [
        normalize([3.0, 0.5, -1.0]),
        normalize([8.0, 0.5, -1.0]),
    ]


def test_embed_and_embed_question_give_vectors_of_length_1() -> None:
    # The fake model's vectors are longer than 1, as some models' are.
    for vector in embed(fake(), ["mug", "a teapot"]):
        assert length(vector) == pytest.approx(1.0)
    assert length(embed_question(fake(), "mug?")) == pytest.approx(1.0)


def test_every_number_is_a_float() -> None:
    [vector] = embed(fake(), ["mug"])
    assert all(type(number) is float for number in vector)


def test_vectors_have_the_same_length_for_short_and_long_texts() -> None:
    short, long = embed(fake(), ["mug", "a very long passage " * 50])
    assert len(short) == len(long)


def test_embed_embeds_texts_as_passages() -> None:
    assert embed(fake(), ["mug"]) == [normalize([3.0, 0.5, -1.0])]


def test_embed_question_embeds_one_text_as_a_question() -> None:
    vector = embed_question(fake(), "mug?")
    assert vector == normalize([4.0, 1.0, -1.0])
    assert all(type(number) is float for number in vector)


def test_passage_text_puts_the_heading_before_the_text() -> None:
    meta = Metadata("Returns policy", "2026-12-01", "", "public")
    passage = Passage("returns-policy.md", "Unused items", "60 days.", meta)
    assert passage_text(passage) == "Unused items\n60 days."


def test_search_uses_e5_and_granite_stays_for_the_rest() -> None:
    assert embed_module.MODEL == "intfloat/multilingual-e5-small"
    assert embed_module.GRANITE == (
        "ibm-granite/granite-embedding-107m-multilingual"
    )


def test_embed_command_prints_the_length_and_the_first_numbers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(embed_module, "load_model", fake)
    monkeypatch.setattr(sys, "argv", ["docqa", "embed", "mug"])
    main()
    assert capsys.readouterr().out == (
        "3 numbers from intfloat/multilingual-e5-small\n"
        "first 8:  0.9370  0.1562 -0.3123\n"
    )


def test_embed_command_embeds_the_text_as_a_question_with_question(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(embed_module, "load_model", fake)
    monkeypatch.setattr(sys, "argv", ["docqa", "embed", "mug", "--question"])
    main()
    assert capsys.readouterr().out.endswith(
        "first 8:  0.9045  0.3015 -0.3015\n"
    )


def test_embed_command_loads_the_model_named_by_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    loaded: list[str] = []

    def record(name: str = "") -> SentenceTransformer:
        loaded.append(name)
        return fake()

    monkeypatch.setattr(embed_module, "load_model", record)
    name = "sentence-transformers/all-MiniLM-L6-v2"
    monkeypatch.setattr(
        sys, "argv", ["docqa", "embed", "mug", "--model", name]
    )
    main()
    assert loaded == [name]
    assert capsys.readouterr().out.startswith(f"3 numbers from {name}\n")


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


def test_load_model_runs_the_model_in_32_bit_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Granite is stored in 16-bit numbers; run in them, its vectors are
    # not of length 1, and cosine and the dot product disagree.
    calls: list[tuple[str, dict[str, Any]]] = []

    def record(name: str, **options: Any) -> SentenceTransformer:
        calls.append((name, options))
        return fake()

    monkeypatch.setattr(embed_module, "SentenceTransformer", record)
    embed_module.load_model()
    assert calls[0][1]["model_kwargs"] == {"dtype": "float32"}


def test_load_model_gives_granite_no_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Granite was trained on plain text. None leaves a model's own
    # prompts in place, as Qwen3-Embedding's question instruction.
    calls: list[tuple[str, dict[str, Any]]] = []

    def record(name: str, **options: Any) -> SentenceTransformer:
        calls.append((name, options))
        return fake()

    monkeypatch.setattr(embed_module, "SentenceTransformer", record)
    embed_module.load_model(embed_module.GRANITE)
    embed_module.load_model("Qwen/Qwen3-Embedding-0.6B")
    assert [options["prompts"] for _, options in calls] == [None, None]


def test_load_model_gives_e5_the_prefixes_from_its_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # multilingual-e5-small's card asks for "query: " and "passage: ",
    # but its own settings name no prompts, so DocQA passes them.
    calls: list[tuple[str, dict[str, Any]]] = []

    def record(name: str, **options: Any) -> SentenceTransformer:
        calls.append((name, options))
        return fake()

    monkeypatch.setattr(embed_module, "SentenceTransformer", record)
    embed_module.load_model("intfloat/multilingual-e5-small")
    assert calls[0][1]["prompts"] == {
        "query": "query: ",
        "document": "passage: ",
    }
