import json
import sys
from pathlib import Path
from typing import cast

import pytest
from sentence_transformers import SentenceTransformer
from test_similarity import MapModel

from docqa import embed as embed_module
from docqa.cli import main
from docqa.embed import MODEL, document_prompt
from docqa.vectors import load_vectors, save_vectors, text_key, vectors_path

GRANITE = "ibm-granite/granite-embedding-107m-multilingual"
MADE_BY: dict[str, str | int] = {
    "version": 1,
    "model": MODEL,
    "document_prompt": "",
}
QUESTION = "How long can I send a mug back?"
# The children of staff-handbook.md, whose vectors go when the file goes.
STAFF_HANDBOOK_CHILDREN = 9


def test_text_key_is_the_sha256_of_the_text() -> None:
    assert text_key("mug") == (
        "a19ee2577879b76a5b98cb022b10b3e5c5d07122267089a0505cd9ca792d304f"
    )
    assert text_key("mug") != text_key("Mug")


def test_vectors_path_is_one_file_per_model_beside_the_store() -> None:
    assert vectors_path(Path("docs"), GRANITE) == Path(
        "docs/.docqa/vectors/"
        "ibm-granite--granite-embedding-107m-multilingual.json"
    )


def test_each_kind_of_text_gets_a_file_of_its_own() -> None:
    assert vectors_path(Path("docs"), GRANITE, "children") == Path(
        "docs/.docqa/vectors/"
        "ibm-granite--granite-embedding-107m-multilingual.children.json"
    )


def test_saved_vectors_load_back(tmp_path: Path) -> None:
    path = tmp_path / "vectors.json"
    save_vectors(path, MADE_BY, {"key": [0.6, 0.8]})
    assert load_vectors(path, MADE_BY) == {"key": [0.6, 0.8]}
    assert not path.with_name("vectors.json.partial").exists()


def test_no_file_gives_no_vectors(tmp_path: Path) -> None:
    assert load_vectors(tmp_path / "vectors.json", MADE_BY) == {}


def test_vectors_made_otherwise_are_not_used(tmp_path: Path) -> None:
    path = tmp_path / "vectors.json"
    save_vectors(path, MADE_BY, {"key": [0.6, 0.8]})
    other_version: dict[str, str | int] = {**MADE_BY, "version": 2}
    other_prompt: dict[str, str | int] = {**MADE_BY, "document_prompt": "p: "}
    other_model: dict[str, str | int] = {**MADE_BY, "model": "another/model"}
    assert load_vectors(path, other_version) == {}
    assert load_vectors(path, other_prompt) == {}
    assert load_vectors(path, other_model) == {}


def test_document_prompt_is_the_one_encode_document_uses() -> None:
    def prompts(found: dict[str, str]) -> SentenceTransformer:
        return cast(SentenceTransformer, MapModel(found))

    assert document_prompt(prompts({})) == ""
    assert document_prompt(prompts({"query": "query: "})) == ""
    e5 = {"query": "query: ", "document": "passage: "}
    assert document_prompt(prompts(e5)) == "passage: "
    assert document_prompt(prompts({"passage": "p: "})) == "p: "


class Searcher:
    """Runs docqa search --meaning the way a reader does, one MapModel
    per run, as each run of the command loads the model again."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        documents: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self.monkeypatch = monkeypatch
        self.documents = documents
        self.capsys = capsys
        self.prompts: dict[str, str] = {}
        self.models: list[MapModel] = []

        def load(name: str = "") -> SentenceTransformer:
            model = MapModel(self.prompts)
            self.models.append(model)
            return cast(SentenceTransformer, model)

        monkeypatch.setattr(embed_module, "load_model", load)

    def run(self, *arguments: str) -> tuple[str, str]:
        self.monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
        main()
        printed = self.capsys.readouterr()
        return printed.out, printed.err

    def ingest(self) -> None:
        self.run("ingest", str(self.documents))

    def search(self, *options: str) -> tuple[str, str]:
        folder = str(self.documents)
        return self.run(
            "search", QUESTION, "--meaning", "--documents", folder, *options
        )

    def embedded(self) -> list[str]:
        """The passages the last search embedded."""
        return self.models[-1].passages


@pytest.fixture
def searcher(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> Searcher:
    searcher = Searcher(monkeypatch, documents, capsys)
    searcher.ingest()
    return searcher


def test_the_first_search_embeds_and_saves_every_child(
    searcher: Searcher,
) -> None:
    out, err = searcher.search()
    assert err == "wrote 184 context lines\nembedded 184 chunks\n"
    assert out.startswith(" 83  1.000  ")
    assert len(searcher.embedded()) == 184
    path = vectors_path(searcher.documents, MODEL, "children")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["made_by"] == MADE_BY
    assert len(saved["vectors"]) == 184


def test_a_second_search_embeds_only_the_question(
    searcher: Searcher,
) -> None:
    first, _ = searcher.search()
    second, err = searcher.search()
    assert err == ""
    assert searcher.embedded() == []
    assert searcher.models[-1].questions == [QUESTION]
    assert second == first


def test_an_edited_child_is_the_only_one_embedded_again(
    searcher: Searcher,
) -> None:
    searcher.search()
    policy = searcher.documents / "returns-policy.md"
    text = policy.read_text(encoding="utf-8")
    policy.write_text(
        text.replace("within 60 days", "within 90 days"), encoding="utf-8"
    )
    searcher.ingest()
    _, err = searcher.search()
    # Every child of the policy gets a new line, since its document
    # changed; the test's lines name only the title, so they read the
    # same, and only the edited child is embedded again.
    assert err == "wrote 18 context lines\nembedded 1 chunk\n"
    [child] = searcher.embedded()
    assert child.startswith("Unused items\n")
    assert "within 90 days" in child


def test_vectors_follow_the_text_when_passage_numbers_move(
    searcher: Searcher,
) -> None:
    searcher.search()
    # A new file whose name sorts first gives every passage a new number.
    (searcher.documents / "a-bulk-orders.md").write_text(
        "# Bulk orders\n\n## Ten or more\n\nAsk us for a price.\n",
        encoding="utf-8",
    )
    searcher.ingest()
    out, err = searcher.search()
    assert err == "wrote 1 context line\nembedded 1 chunk\n"
    assert out.startswith(" 84  1.000  ")
    assert "returns-policy.md, Unused items\n" in out.splitlines(True)[0]


def test_the_vectors_of_removed_passages_are_dropped(
    searcher: Searcher,
) -> None:
    searcher.search()
    (searcher.documents / "staff-handbook.md").unlink()
    searcher.ingest()
    _, err = searcher.search()
    assert err == ""
    path = vectors_path(searcher.documents, MODEL, "children")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["vectors"]) == 184 - STAFF_HANDBOOK_CHILDREN


def test_a_new_document_prompt_embeds_every_child_again(
    searcher: Searcher,
) -> None:
    searcher.search()
    searcher.prompts = {"document": "passage: "}
    _, err = searcher.search()
    assert err == "embedded 184 chunks\n"


def test_new_code_embeds_every_child_again(
    searcher: Searcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    searcher.search()
    monkeypatch.setattr(embed_module, "VERSION", embed_module.VERSION + 1)
    _, err = searcher.search()
    assert err == "embedded 184 chunks\n"


def test_a_new_query_prompt_embeds_no_passage_again(
    searcher: Searcher,
) -> None:
    searcher.search()
    searcher.prompts = {"query": "query: "}
    _, err = searcher.search()
    assert err == ""


def test_each_model_keeps_its_own_vectors(searcher: Searcher) -> None:
    other = "sentence-transformers/all-MiniLM-L6-v2"
    searcher.search()
    _, err = searcher.search("--model", other)
    assert err == "embedded 184 chunks\n"
    _, err = searcher.search()
    assert err == ""
    assert vectors_path(searcher.documents, other, "children").is_file()
