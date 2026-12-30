"""The scripts in trials/ need LlamaIndex, which only the trials group
installs: without it these tests are skipped. No model is loaded."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core import Document, MockEmbedding, Settings
from llama_index.core import VectorStoreIndex as Index

sys.path.insert(0, str(Path(__file__).parent.parent / "trials"))

import local_model
import look_inside


@pytest.fixture(autouse=True)
def words_for_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """One token a word, so no test needs E5's tokenizer."""
    monkeypatch.setattr(
        look_inside, "tokens", lambda text: list(range(len(text.split())))
    )
    monkeypatch.setattr(Settings, "_embed_model", MockEmbedding(embed_dim=2))


def index_of(*sizes: int) -> Index:
    """An index of one file for each size, each of that many words."""
    return Index.from_documents(
        [
            Document(text="mug " * size, metadata={"file": f"{number}.md"})
            for number, size in enumerate(sizes)
        ]
    )


def test_report_counts_what_the_model_never_reads() -> None:
    lines = look_inside.report(index_of(100, 600), "mug?", None).split("\n")
    # Two words of metadata stand in front of each piece: "file: 1.md".
    assert lines[0] == "read    2 files"
    assert lines[1] == "cut     2 pieces, 1 of them too long"
    assert lines[2] == "embed   704 tokens, 90 of them never read"


def test_two_pieces_unless_told_otherwise() -> None:
    index = index_of(10, 10, 10, 10)
    assert "find    2 pieces" in look_inside.report(index, "mug?", None)
    assert "find    4 pieces" in look_inside.report(index, "mug?", 4)


def test_more_text_than_fits_asks_the_model_again() -> None:
    index = index_of(900, 900, 900, 900, 900, 900)
    report = look_inside.report(index, "mug?", 6)
    assert "ask     the model, 2 time(s)" in report
    assert "refine the existing answer" in report


def test_public_files_leave_out_the_staffs_files(tmp_path: Path) -> None:
    (tmp_path / "access.toml").write_text('public = ["returns.md"]\n')
    (tmp_path / "staff.md").write_text("Staff only.")
    files = look_inside.public_files(tmp_path)
    assert files == [str(tmp_path / "returns.md")]


def test_only_the_files_name_reaches_the_model() -> None:
    assert look_inside.only_name("/Users/ana/docqa/a.md") == {"file": "a.md"}


def test_local_model_answers_through_docqa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = []

    def reply(generator: object, prompt: str, tokens: int) -> str:
        asked.append((generator, prompt))
        return "60 days."

    monkeypatch.setattr(local_model, "load_rewriter", lambda name, kind: name)
    monkeypatch.setattr(local_model, "reply", reply)
    model = local_model.LocalModel(name="small")
    assert model.complete("How long?").text == "60 days."
    assert [piece.text for piece in model.stream_complete("Again?")] == [
        "60 days."
    ]
    assert asked == [("small", "How long?"), ("small", "Again?")]
