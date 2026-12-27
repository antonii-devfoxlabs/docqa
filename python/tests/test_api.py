import threading
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from docqa.api import PROVIDER_OF, AnswerModel, Models, create_app
from docqa.cli import main
from docqa.compare import MeaningIndex
from docqa.ingest import Passage
from docqa.providers import HOSTED, has_key
from docqa.search import bm25_search
from docqa.store import refresh, store_path

STAFF_ONLY = {"kilnworth-price-list.md", "staff-handbook.md"}


@pytest.fixture
def client(documents: Path) -> TestClient:
    """A client of the API over a fresh copy of documents/, ingested."""
    refresh(documents, store_path(documents))
    return TestClient(create_app(documents))


def names(listed: list[dict[str, Any]]) -> set[str]:
    return {document["name"] for document in listed}


def test_health_says_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_a_customer_lists_only_public_documents(client: TestClient) -> None:
    listed = client.get("/documents").json()
    assert len(listed) == 11
    assert not names(listed) & STAFF_ONLY


def test_staff_list_every_document(client: TestClient) -> None:
    listed = client.get("/documents", params={"reader": "staff"}).json()
    assert len(listed) == 13
    assert STAFF_ONLY <= names(listed)
    returns = next(d for d in listed if d["name"] == "returns-policy.md")
    assert returns == {
        "name": "returns-policy.md",
        "title": "Returns policy",
        "passages": 14,
    }


def test_a_staff_document_is_missing_for_a_customer(
    client: TestClient,
) -> None:
    hidden = client.get("/documents/staff-handbook.md")
    missing = client.get("/documents/no-such-file.md")
    assert hidden.status_code == missing.status_code == 404
    assert hidden.json() == missing.json() == {"detail": "No such document"}
    shown = client.get(
        "/documents/staff-handbook.md", params={"reader": "staff"}
    )
    assert shown.status_code == 200
    assert shown.json()["name"] == "staff-handbook.md"


def test_search_finds_staff_passages_for_staff_only(
    client: TestClient,
) -> None:
    body = {"question": "staff discount", "method": "bm25", "top": 10}
    customer = client.post("/search", json=body).json()
    staff = client.post("/search", json={**body, "reader": "staff"}).json()
    assert customer["question"] == "staff discount"
    assert customer["hits"]
    assert not {hit["source"] for hit in customer["hits"]} & STAFF_ONLY
    assert {hit["source"] for hit in staff["hits"]} & STAFF_ONLY


def test_search_sends_hits_best_first_with_four_decimals(
    client: TestClient,
) -> None:
    body = {"question": "return an unused item", "method": "bm25"}
    found = client.post("/search", json=body).json()
    assert found["method"] == "bm25"
    hits = found["hits"]
    assert len(hits) == 3
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(round(score, 4) == score for score in scores)
    assert set(hits[0]) == {"source", "heading", "text", "score"}


@pytest.mark.parametrize(
    ("body", "where", "kind"),
    [
        (
            {"question": "returns", "reader": "admin"},
            "reader",
            "literal_error",
        ),
        ({"question": "returns", "top": 0}, "top", "greater_than_equal"),
        ({"question": "returns", "top": 11}, "top", "less_than_equal"),
        ({"question": ""}, "question", "string_too_short"),
        ({"reader": "staff"}, "question", "missing"),
        (
            {"question": "returns", "readr": "staff"},
            "readr",
            "extra_forbidden",
        ),
        (
            {"question": "returns", "method": "bm26"},
            "method",
            "literal_error",
        ),
    ],
)
def test_the_request_model_refuses_a_bad_body(
    client: TestClient, body: dict[str, Any], where: str, kind: str
) -> None:
    response = client.post("/search", json=body)
    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", where]
    assert error["type"] == kind


def test_a_question_in_the_query_string_is_not_a_body(
    client: TestClient,
) -> None:
    response = client.post("/search", params={"question": "returns"})
    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body"]
    assert error["type"] == "missing"


def test_search_takes_post_only(client: TestClient) -> None:
    response = client.get("/search")
    assert response.status_code == 405
    assert response.json() == {"detail": "Method Not Allowed"}


def test_an_unknown_reader_in_the_query_is_refused(
    client: TestClient,
) -> None:
    response = client.get("/documents", params={"reader": "admin"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["query", "reader"]


def test_the_app_needs_an_ingested_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nothing ingested yet"):
        create_app(tmp_path)


def test_docqa_serve_listens_on_this_computer_only(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refresh(documents, store_path(documents))
    started: dict[str, Any] = {}

    def fake_run(app: object, host: str, port: int) -> None:
        started.update(app=app, host=host, port=port)

    monkeypatch.setattr("uvicorn.run", fake_run)
    arguments = ["docqa", "serve", "--documents", str(documents)]
    monkeypatch.setattr("sys.argv", [*arguments, "--port", "8123"])
    main()
    assert started["host"] == "127.0.0.1"
    assert started["port"] == 8123
    served = TestClient(started["app"])
    assert served.get("/health").json() == {"status": "ok"}


def test_docqa_serve_reads_the_keys_in_dot_env(
    documents: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hosted model's key in .env reaches POST /ask, as it reaches
    every other command that calls a hosted model."""
    refresh(documents, store_path(documents))
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_API_KEY=sk-test-not-a-key\n")
    monkeypatch.chdir(project)
    # setenv first, so the key .env sets is taken away after the test.
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.delenv("OPENAI_API_KEY")
    started: dict[str, Any] = {}

    def fake_run(app: object, host: str, port: int) -> None:
        started.update(app=app)

    monkeypatch.setattr("uvicorn.run", fake_run)
    monkeypatch.setattr(
        "sys.argv", ["docqa", "serve", "--documents", str(documents)]
    )
    main()
    assert has_key("openai")


def test_docqa_serve_stops_when_nothing_is_ingested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["docqa", "serve", "--documents", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="nothing ingested yet"):
        main()


class FakeReranker:
    """Scores a passage by how many of the question's words it holds."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [shared(question, text) / 10 for question, text in pairs]


class FakeModels(Models):
    """No model is loaded: the reranker counts words, and the answer
    cites the first passage. Every context the answerer got is kept."""

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[list[Passage]] = []
        self.reply = ""

    def reranker(self) -> Any:
        return FakeReranker()

    def answer(
        self, model: str, question: str, context: list[Passage]
    ) -> str:
        if model in PROVIDER_OF:
            return super().answer(model, question, context)
        self.contexts.append(context)
        return self.reply or f"From {context[0].source} [1]."


def shared(question: str, text: str) -> int:
    """How many words of text are words of the question."""
    words = set(question.lower().split())
    return sum(1 for word in text.lower().split() if word in words)


def word_meaning(library: Any, folder: Path) -> MeaningIndex:
    """A search by meaning with no model: one vector per passage, each
    pointing its own way, so the question's vector alone ranks them."""
    count = len(library.passages)
    vectors = [
        [1.0 if column == row else 0.0 for column in range(count)]
        for row in range(count)
    ]
    parents = list(range(1, count + 1))
    model: Any = library.passages
    return MeaningIndex(model, library.passages, vectors, parents, 0)


def word_question(model: Any, question: str) -> list[float]:
    """A question's vector: it leans to the passages sharing its words."""
    counts = [shared(question, passage.text) + 0.01 for passage in model]
    length = sum(count * count for count in counts) ** 0.5
    return [count / length for count in counts]


@pytest.fixture
def models() -> FakeModels:
    return FakeModels()


@pytest.fixture
def served(
    documents: Path, models: FakeModels, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    """A client of the API with the fake models and the word meaning."""
    refresh(documents, store_path(documents))
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    monkeypatch.setattr("docqa.embed.embed_question", word_question)
    return TestClient(create_app(documents, models))


@pytest.mark.parametrize("method", ["meaning", "hybrid", "rerank"])
def test_every_method_keeps_staff_passages_from_a_customer(
    served: TestClient, method: str
) -> None:
    body = {"question": "staff discount", "method": method, "top": 10}
    customer = served.post("/search", json=body).json()
    staff = served.post("/search", json={**body, "reader": "staff"}).json()
    assert customer["method"] == method
    assert len(customer["hits"]) == 10
    assert not {hit["source"] for hit in customer["hits"]} & STAFF_ONLY
    assert {hit["source"] for hit in staff["hits"]} & STAFF_ONLY


def test_rerank_is_the_default_and_sorts_by_the_reranker(
    served: TestClient,
) -> None:
    body = {"question": "staff discount", "reader": "staff"}
    found = served.post("/search", json=body).json()
    assert found["method"] == "rerank"
    scores = [hit["score"] for hit in found["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert found["hits"][0]["source"] == "staff-handbook.md"


def test_ask_answers_with_the_sources_it_cites(
    served: TestClient, models: FakeModels
) -> None:
    body = {"question": "staff discount", "reader": "staff"}
    response = served.post("/ask", json=body)
    assert response.status_code == 200
    asked = response.json()
    first = asked["passages"][0]["source"]
    assert asked["model"] == "Qwen/Qwen3-1.7B"
    assert asked["answer"] == f"From {first} [1]."
    assert asked["sources"] == [first]
    assert len(asked["passages"]) == 3
    [context] = models.contexts
    assert [passage.source for passage in context] == [
        hit["source"] for hit in asked["passages"]
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know. [2]",
        "I don't know.\n\n[2] says nothing.",
        "[2] says 60 days. Therefore, the answer is: I don't know.",
        "[1] 60 days \n[3] 30 days \n\nI don't know.",
    ],
)
def test_a_decline_names_no_source_even_with_a_number(
    served: TestClient, models: FakeModels, reply: str
) -> None:
    models.reply = reply
    body = {"question": "How much discount do staff get?"}
    asked = served.post("/ask", json=body).json()
    assert asked["answer"] == reply
    assert asked["sources"] == []
    assert len(asked["passages"]) == 3


def test_ask_gives_a_customer_no_staff_passage(
    served: TestClient, models: FakeModels
) -> None:
    for method in ["bm25", "meaning", "hybrid", "rerank"]:
        body = {"question": "How much discount do staff get?"}
        served.post("/ask", json={**body, "method": method})
    assert len(models.contexts) == 4
    for context in models.contexts:
        assert not {passage.source for passage in context} & STAFF_ONLY


def test_ask_names_only_the_models_it_can_run(served: TestClient) -> None:
    body = {"question": "returns", "model": "gpt-4"}
    response = served.post("/ask", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "model"]


def test_the_hosted_answer_models_are_the_providers_models() -> None:
    hosted = [name for name in get_args(AnswerModel) if name in PROVIDER_OF]
    assert sorted(hosted) == sorted(HOSTED.values())


def test_a_hosted_model_without_its_key_is_a_503(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    body = {"question": "returns", "model": "gemini-3.5-flash-lite"}
    response = served.post("/ask", json=body)
    assert response.status_code == 503
    assert response.json() == {
        "detail": "GEMINI_API_KEY is not set on the server"
    }


def test_a_hosted_model_answers_through_its_provider(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    sent: list[tuple[str, str, int]] = []

    def fake_hosted(provider: str) -> Any:
        assert provider == "openai"

        def ask(system: str, prompt: str, tokens: int) -> str:
            sent.append((system, prompt, tokens))
            return "Thirty days [2]."

        return ask

    monkeypatch.setattr("docqa.api.hosted", fake_hosted)
    body = {"question": "return an unused item", "model": "gpt-6-luna"}
    asked = served.post("/ask", json=body).json()
    assert asked["answer"] == "Thirty days [2]."
    assert asked["sources"] == [asked["passages"][1]["source"]]
    [(system, prompt, tokens)] = sent
    assert prompt.endswith("Question: return an unused item")
    assert "\n\n[3] " in prompt


def test_one_local_model_is_kept_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    freed: list[int] = []

    def load(name: str) -> tuple[str, str]:
        loaded.append(name)
        return name, name

    monkeypatch.setattr("docqa.decompose.load_splitter", load)
    monkeypatch.setattr(
        "docqa.answers.free_memory", lambda: freed.append(len(loaded))
    )
    monkeypatch.setattr(
        "docqa.api.generate_local",
        lambda generator, question, context: f"{generator[0]} answers",
    )
    models = Models()
    qwen, phi = "Qwen/Qwen3-1.7B", "microsoft/Phi-4-mini-instruct"
    assert models.answer(qwen, "q", []) == f"{qwen} answers"
    assert models.answer(qwen, "q", []) == f"{qwen} answers"
    assert models.answer(phi, "q", []) == f"{phi} answers"
    assert loaded == [qwen, phi]
    # Freed before each load: the old model goes before the new comes.
    assert freed == [0, 1]


def test_ingest_brings_a_new_document_into_search(
    client: TestClient, documents: Path
) -> None:
    body = {"question": "gift wrapping", "method": "bm25", "top": 1}
    staff = {**body, "reader": "staff"}
    before = client.post("/search", json=staff).json()["hits"]
    assert before[0]["source"] != "gift-wrapping.md"
    (documents / "gift-wrapping.md").write_text(
        "# Gift wrapping\n\nGift wrapping costs 4 euros an order. Choose "
        "it at checkout, before you pay.\n",
        encoding="utf-8",
    )
    response = client.post("/ingest")
    assert response.status_code == 200
    ingested = response.json()
    assert ingested["read"] == ["gift-wrapping.md"]
    assert ingested["unchanged"] == 13
    assert ingested["files"] == 14
    assert ingested["removed"] == []
    after = client.post("/search", json=staff).json()["hits"]
    assert after[0]["source"] == "gift-wrapping.md"


def test_a_new_document_is_staff_only_until_access_toml_names_it(
    client: TestClient, documents: Path
) -> None:
    (documents / "gift-wrapping.md").write_text(
        "# Gift wrapping\n\nGift wrapping costs 4 euros an order.\n",
        encoding="utf-8",
    )
    client.post("/ingest")
    body = {"question": "gift wrapping", "method": "bm25", "top": 1}
    hits = client.post("/search", json=body).json()["hits"]
    assert hits[0]["source"] != "gift-wrapping.md"
    assert client.get("/documents/gift-wrapping.md").status_code == 404
    access = documents / "access.toml"
    access.write_text(
        access.read_text(encoding="utf-8").replace(
            "public = [", 'public = [\n    "gift-wrapping.md",'
        ),
        encoding="utf-8",
    )
    assert client.post("/ingest").json()["read"] == ["gift-wrapping.md"]
    hits = client.post("/search", json=body).json()["hits"]
    assert hits[0]["source"] == "gift-wrapping.md"
    assert client.get("/documents/gift-wrapping.md").status_code == 200


def test_ingest_drops_a_removed_document(
    client: TestClient, documents: Path
) -> None:
    (documents / "help-faq.md").unlink()
    ingested = client.post("/ingest").json()
    assert ingested["removed"] == ["help-faq.md"]
    assert client.get("/documents/help-faq.md").status_code == 404


def test_a_second_ingest_at_the_same_time_is_a_409(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refresh(documents, store_path(documents))
    started = threading.Event()
    finish = threading.Event()

    def slow_refresh(folder: Path, store: Path) -> Any:
        started.set()
        finish.wait(5)
        return refresh(folder, store)

    monkeypatch.setattr("docqa.api.refresh", slow_refresh)
    client = TestClient(create_app(documents))
    first: list[int] = []
    running = threading.Thread(
        target=lambda: first.append(client.post("/ingest").status_code)
    )
    running.start()
    assert started.wait(5)
    second = client.post("/ingest")
    finish.set()
    running.join(5)
    assert second.status_code == 409
    assert second.json() == {"detail": "An ingest is already running"}
    assert first == [200]
    assert client.post("/ingest").status_code == 200


def test_a_search_running_during_an_ingest_reads_one_whole_library(
    client: TestClient, documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search ranks with the old index while an ingest drops a file.
    Its passage numbers must still point into the old passages: had the
    ingest changed the passages in place, they would point at others."""
    old = client.post(
        "/search",
        json={"question": "gift card", "method": "bm25", "top": 10},
    ).json()["hits"]
    ranking = threading.Event()
    ingested = threading.Event()
    real_search = bm25_search

    def slow_search(*arguments: Any, **options: Any) -> Any:
        ranking.set()
        ingested.wait(5)
        return real_search(*arguments, **options)

    monkeypatch.setattr("docqa.api.bm25_search", slow_search)
    body = {"question": "gift card", "method": "bm25", "top": 10}
    result: list[Any] = []
    running = threading.Thread(
        target=lambda: result.append(client.post("/search", json=body))
    )
    running.start()
    assert ranking.wait(5)
    (documents / "help-faq.md").unlink()
    monkeypatch.setattr("docqa.api.bm25_search", real_search)
    assert client.post("/ingest").json()["removed"] == ["help-faq.md"]
    ingested.set()
    running.join(5)
    [response] = result
    assert response.json()["hits"] == old
    assert any(hit["source"] == "help-faq.md" for hit in old)
