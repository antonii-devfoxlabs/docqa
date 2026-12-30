import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from docqa.api import (
    PROVIDER_OF,
    AnswerModel,
    Models,
    ServerModels,
    create_app,
)
from docqa.cache import Cache, Kept, Key, version_of
from docqa.cli import main
from docqa.compare import MeaningIndex
from docqa.contract import contract_text, find_operation, reply_problems
from docqa.feedback import Answers, Ratings, feedback_path
from docqa.ingest import Passage
from docqa.jobs import Job, Jobs, jobs_path
from docqa.providers import HOSTED, has_key
from docqa.search import bm25_search
from docqa.server import ServedModel, ServerError
from docqa.sse import read_events
from docqa.store import Entry, refresh, store_path
from docqa.users import Users, fingerprint, users_path

STAFF_ONLY = {"kilnworth-price-list.md", "staff-handbook.md"}

# Two users every test server knows: ana, a customer, and sam, staff.
# Their tokens are fixed here, so a test can send either.
ANA_TOKEN = "dq_test-token-of-ana-a-customer"
SAM_TOKEN = "dq_test-token-of-sam-on-the-staff"
AS_ANA = {"Authorization": f"Bearer {ANA_TOKEN}"}
AS_SAM = {"Authorization": f"Bearer {SAM_TOKEN}"}


def sign_up(folder: Path) -> None:
    """Write ana and sam into the folder's users.json, as docqa user add
    would, with the fixed tokens above."""
    Users(users_path(folder)).save(
        {
            "ana": {"reader": "customer", "token": fingerprint(ANA_TOKEN)},
            "sam": {"reader": "staff", "token": fingerprint(SAM_TOKEN)},
        }
    )


@pytest.fixture
def client(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """A client of the API over a fresh copy of documents/, ingested,
    signed in as ana unless a request sends another token. As a context
    manager, TestClient runs the app's lifespan: the job worker starts,
    and stops at the end of the test."""
    refresh(documents, store_path(documents))
    sign_up(documents)
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    with TestClient(create_app(documents), headers=AS_ANA) as client:
        yield client


def finished(client: TestClient, job: dict[str, Any]) -> dict[str, Any]:
    """The job once the worker has finished it, as staff see it."""
    deadline = time.monotonic() + 10
    while job["status"] in ("queued", "running"):
        assert time.monotonic() < deadline, f"still {job['status']}"
        time.sleep(0.02)
        job = client.get(f"/jobs/{job['id']}", headers=AS_SAM).json()
    return job


def ingest(client: TestClient) -> dict[str, Any]:
    """POST /ingest as staff, then wait for its job; the job's result."""
    response = client.post("/ingest", headers=AS_SAM)
    assert response.status_code == 202
    job = finished(client, response.json())
    assert job["status"] == "done", job["error"]
    result: dict[str, Any] = job["result"]
    return result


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
    listed = client.get("/documents", headers=AS_SAM).json()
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
    shown = client.get("/documents/staff-handbook.md", headers=AS_SAM)
    assert shown.status_code == 200
    assert shown.json()["name"] == "staff-handbook.md"


def test_search_finds_staff_passages_for_staff_only(
    client: TestClient,
) -> None:
    body = {"question": "staff discount", "method": "bm25", "top": 10}
    customer = client.post("/search", json=body).json()
    staff = client.post("/search", json=body, headers=AS_SAM).json()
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
            {"question": "returns", "reader": "staff"},
            "reader",
            "extra_forbidden",
        ),
        ({"question": "returns", "top": 0}, "top", "greater_than_equal"),
        ({"question": "returns", "top": 11}, "top", "less_than_equal"),
        ({"question": ""}, "question", "string_too_short"),
        ({"method": "bm25"}, "question", "missing"),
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


def test_a_reader_in_the_query_string_changes_nothing(
    client: TestClient,
) -> None:
    """FastAPI ignores a query parameter no route asks for: ana is still a
    customer, whatever the address says."""
    listed = client.get("/documents", params={"reader": "staff"})
    assert listed.status_code == 200
    assert len(listed.json()) == 11
    hidden = client.get(
        "/documents/staff-handbook.md", params={"reader": "staff"}
    )
    assert hidden.status_code == 404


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
    assert served.get("/documents").status_code == 401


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
        self.pause = 0.0
        self.fail = ""
        self.written = 0

    def reranker(self) -> Any:
        return FakeReranker()

    def answer(
        self, model: str, question: str, context: list[Passage]
    ) -> str:
        if model in PROVIDER_OF:
            return super().answer(model, question, context)
        self.contexts.append(context)
        return self.reply or f"From {context[0].source} [1]."

    def write(
        self,
        model: str,
        question: str,
        context: list[Passage],
        put: Callable[[str], None],
        stop: threading.Event,
    ) -> None:
        """The same answer, a word at a time. self.pause waits between
        words, self.fail raises after the first, and self.written counts
        the words put before stop was set."""
        if model in PROVIDER_OF:
            return super().write(model, question, context, put, stop)
        self.contexts.append(context)
        reply = self.reply or f"From {context[0].source} [1]."
        for number, word in enumerate(reply.split(" ")):
            if stop.is_set():
                return
            put(f" {word}" if number else word)
            self.written += 1
            if self.fail:
                raise RuntimeError(self.fail)
            time.sleep(self.pause)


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
    """A client of the API with the fake models and the word meaning,
    signed in as ana unless a request sends another token."""
    refresh(documents, store_path(documents))
    sign_up(documents)
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    monkeypatch.setattr("docqa.embed.embed_question", word_question)
    return TestClient(create_app(documents, models), headers=AS_ANA)


@pytest.mark.parametrize("method", ["meaning", "hybrid", "rerank"])
def test_every_method_keeps_staff_passages_from_a_customer(
    served: TestClient, method: str
) -> None:
    body = {"question": "staff discount", "method": method, "top": 10}
    customer = served.post("/search", json=body).json()
    staff = served.post("/search", json=body, headers=AS_SAM).json()
    assert customer["method"] == method
    assert len(customer["hits"]) == 10
    assert not {hit["source"] for hit in customer["hits"]} & STAFF_ONLY
    assert {hit["source"] for hit in staff["hits"]} & STAFF_ONLY


def test_rerank_is_the_default_and_sorts_by_the_reranker(
    served: TestClient,
) -> None:
    body = {"question": "staff discount"}
    found = served.post("/search", json=body, headers=AS_SAM).json()
    assert found["method"] == "rerank"
    scores = [hit["score"] for hit in found["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert found["hits"][0]["source"] == "staff-handbook.md"


def test_ask_answers_with_the_sources_it_cites(
    served: TestClient, models: FakeModels
) -> None:
    body = {"question": "staff discount"}
    response = served.post("/ask", json=body, headers=AS_SAM)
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
    assert asked["declined"] is True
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


def test_ingest_answers_at_once_with_a_job_and_where_to_ask(
    client: TestClient,
) -> None:
    response = client.post("/ingest", headers=AS_SAM)
    assert response.status_code == 202
    job = response.json()
    assert job["status"] in ("queued", "running")
    assert job["result"] is None
    assert response.headers["location"] == f"/jobs/{job['id']}"
    done = finished(client, job)
    assert done["status"] == "done"
    assert done["step"] == "done"
    assert done["files_done"] == done["files_total"] == 13
    assert done["started"] and done["finished"]


def test_an_unknown_job_is_a_404(client: TestClient) -> None:
    response = client.get("/jobs/no-such-job")
    assert response.status_code == 404
    assert response.json() == {"detail": "No such job"}


def test_ingest_brings_a_new_document_into_search(
    client: TestClient, documents: Path
) -> None:
    body = {"question": "gift wrapping", "method": "bm25", "top": 1}
    before = client.post("/search", json=body, headers=AS_SAM).json()["hits"]
    assert before[0]["source"] != "gift-wrapping.md"
    (documents / "gift-wrapping.md").write_text(
        "# Gift wrapping\n\nGift wrapping costs 4 euros an order. Choose "
        "it at checkout, before you pay.\n",
        encoding="utf-8",
    )
    result = ingest(client)
    assert result["read"] == ["gift-wrapping.md"]
    assert result["unchanged"] == 13
    assert result["files"] == 14
    assert result["removed"] == []
    after = client.post("/search", json=body, headers=AS_SAM).json()["hits"]
    assert after[0]["source"] == "gift-wrapping.md"


def test_a_new_document_is_staff_only_until_access_toml_names_it(
    client: TestClient, documents: Path
) -> None:
    (documents / "gift-wrapping.md").write_text(
        "# Gift wrapping\n\nGift wrapping costs 4 euros an order.\n",
        encoding="utf-8",
    )
    ingest(client)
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
    assert ingest(client)["read"] == ["gift-wrapping.md"]
    hits = client.post("/search", json=body).json()["hits"]
    assert hits[0]["source"] == "gift-wrapping.md"
    assert client.get("/documents/gift-wrapping.md").status_code == 200


def test_a_job_shows_a_customer_no_staff_file(
    client: TestClient, documents: Path
) -> None:
    """The job's result goes through the reader's access filter, as every
    route does: a customer never learns a staff file's name."""
    (documents / "staff-rota.md").write_text(
        "# Staff rota\n\nThe warehouse opens at 7:00 on weekdays.\n",
        encoding="utf-8",
    )
    response = client.post("/ingest", headers=AS_SAM)
    job_id = response.json()["id"]
    staff = finished(client, response.json())["result"]
    assert staff["read"] == ["staff-rota.md"]
    assert staff["files"] == 14
    job = client.get(f"/jobs/{job_id}").json()
    customer = job["result"]
    assert customer["read"] == []
    assert customer["files"] == 11
    assert customer["unchanged"] == 11
    assert customer["passages"] < staff["passages"]
    assert "staff-rota" not in str(job)
    assert "staff-handbook" not in str(job)


def test_a_customers_job_counts_only_the_files_the_customer_may_read(
    client: TestClient, documents: Path
) -> None:
    """The counts go through the reader's access filter too: a customer who
    compares two jobs must not see that a staff file was added."""

    def counts(job: str, headers: dict[str, str]) -> tuple[int, int]:
        view = client.get(f"/jobs/{job}", headers=headers).json()
        return view["files_done"], view["files_total"]

    before = client.post("/ingest", headers=AS_SAM).json()
    finished(client, before)
    (documents / "staff-rota.md").write_text(
        "# Staff rota\n\nThe warehouse opens at 7:00 on weekdays.\n",
        encoding="utf-8",
    )
    after = client.post("/ingest", headers=AS_SAM).json()
    finished(client, after)
    assert counts(before["id"], AS_SAM) == (13, 13)
    assert counts(after["id"], AS_SAM) == (14, 14)
    assert counts(before["id"], AS_ANA) == (11, 11)
    assert counts(after["id"], AS_ANA) == (11, 11)


def test_a_running_job_counts_only_the_files_the_customer_may_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same while the job runs: the total is there from the first
    file on, so it would tell as much as the total of a finished job."""
    read = threading.Event()
    go_on = threading.Event()

    def stopped_refresh(folder: Path, store: Path, progress: Any) -> Any:
        def first_file(*done: Any) -> None:
            progress(*done)
            read.set()
            go_on.wait(5)

        return refresh(folder, store, first_file)

    monkeypatch.setattr("docqa.api.refresh", stopped_refresh)
    job = client.post("/ingest", headers=AS_SAM).json()
    assert read.wait(5)
    ana = client.get(f"/jobs/{job['id']}").json()
    sam = client.get(f"/jobs/{job['id']}", headers=AS_SAM).json()
    go_on.set()
    assert ana["status"] == sam["status"] == "running"
    assert (ana["files_total"], sam["files_total"]) == (11, 13)
    finished(client, job)


def test_a_failed_job_does_not_tell_a_customer_why(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error's text may name the file that broke, a staff file too."""

    def broken(*arguments: Any) -> Any:
        raise ValueError("staff-rota.md: line 3 is not UTF-8")

    monkeypatch.setattr("docqa.api.refresh", broken)
    job = client.post("/ingest", headers=AS_SAM).json()
    sam = finished(client, job)
    assert "staff-rota.md" in sam["error"]
    ana = client.get(f"/jobs/{job['id']}").json()
    assert ana["status"] == "failed"
    assert ana["error"] == "The ingest failed. Staff can see why."


def test_ingest_drops_a_removed_document(
    client: TestClient, documents: Path
) -> None:
    (documents / "help-faq.md").unlink()
    assert ingest(client)["removed"] == ["help-faq.md"]
    assert client.get("/documents/help-faq.md").status_code == 404


def test_the_job_makes_the_new_librarys_vectors_before_the_swap(
    client: TestClient, documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first search after an ingest should not wait for the vectors:
    the job makes them, for the library it is about to swap in."""
    made: list[int] = []

    def counting_meaning(library: Any, folder: Path) -> MeaningIndex:
        made.append(len(library.passages))
        return word_meaning(library, folder)

    monkeypatch.setattr("docqa.api.meaning_of", counting_meaning)
    (documents / "help-faq.md").unlink()
    ingest(client)
    assert len(made) == 1
    listed = client.get("/documents", headers=AS_SAM).json()
    assert made[0] == sum(document["passages"] for document in listed)


def test_ingests_wait_in_one_queue_and_a_queued_one_is_shared(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a job runs, the next request queues a second job; more
    requests get that same queued job, since it has not read the files
    yet. Two jobs run, one after the other, never side by side."""
    refresh(documents, store_path(documents))
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    started = threading.Event()
    finish = threading.Event()
    running: list[int] = []
    most_at_once: list[int] = [0]

    def slow_refresh(*arguments: Any) -> Any:
        running.append(1)
        most_at_once[0] = max(most_at_once[0], len(running))
        started.set()
        finish.wait(5)
        result = refresh(*arguments)
        running.pop()
        return result

    monkeypatch.setattr("docqa.api.refresh", slow_refresh)
    sign_up(documents)
    with TestClient(create_app(documents)) as client:
        first = client.post("/ingest", headers=AS_SAM).json()
        assert started.wait(5)
        second = client.post("/ingest", headers=AS_SAM).json()
        third = client.post("/ingest", headers=AS_SAM).json()
        assert second["id"] != first["id"]
        assert third["id"] == second["id"]
        assert second["status"] == "queued"
        finish.set()
        assert finished(client, first)["status"] == "done"
        assert finished(client, second)["status"] == "done"
    assert most_at_once == [1]


def test_a_failed_job_says_why_and_the_next_job_still_runs(
    client: TestClient, documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_refresh = refresh

    def broken_refresh(*arguments: Any) -> Any:
        raise OSError("the disk is full")

    monkeypatch.setattr("docqa.api.refresh", broken_refresh)
    failed = finished(client, client.post("/ingest", headers=AS_SAM).json())
    assert failed["status"] == "failed"
    assert failed["error"] == "OSError: the disk is full"
    assert failed["result"] is None
    monkeypatch.setattr("docqa.api.refresh", real_refresh)
    assert ingest(client)["files"] == 13


def test_a_job_the_server_did_not_finish_runs_again_at_the_next_start(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refresh(documents, store_path(documents))
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    jobs = Jobs(jobs_path(documents))
    jobs.jobs["cut-off"] = Job(
        "cut-off",
        "running",
        "2026-12-28T10:00:00+00:00",
        started="2026-12-28T10:00:01+00:00",
        step="reading files",
        files={"public": (5, 11), "staff": (1, 2)},
    )
    with jobs.lock:
        jobs.save()
    sign_up(documents)
    with TestClient(create_app(documents)) as client:
        job = finished(client, {"id": "cut-off", "status": "queued"})
    assert job["status"] == "done"
    assert job["files_done"] == 13
    assert job["result"]["files"] == 13


def test_a_failed_or_finished_job_is_not_run_again(tmp_path: Path) -> None:
    path = tmp_path / "jobs.json"
    jobs = Jobs(path)
    jobs.update(jobs.submit().id, status="failed", error="OSError: full")
    jobs.update(jobs.submit().id, status="done")
    again = Jobs(path)
    assert [job.status for job in again.jobs.values()] == ["failed", "done"]
    assert again.waiting.empty()


def test_jobs_an_older_docqa_saved_still_load(tmp_path: Path) -> None:
    """Its jobs held one count for every file; this one keeps a count for
    each access group, and leaves the old one out."""
    path = tmp_path / "jobs.json"
    old = {"id": "a", "status": "done", "created": "2026-12-28", "step": ""}
    path.write_text(json.dumps([old | {"files_done": 13, "files_total": 13}]))
    assert Jobs(path).jobs["a"].files == {}


def test_jobs_are_saved_whole_and_only_the_newest_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("docqa.jobs.KEEP", 3)
    path = tmp_path / ".docqa" / "jobs.json"
    jobs = Jobs(path)
    for number in range(5):
        jobs.update(jobs.submit().id, status="done")
        assert not path.with_name("jobs.json.partial").exists()
        assert len(Jobs(path).jobs) == min(number + 1, 3)
    assert list(Jobs(path).jobs) == list(jobs.jobs)[-3:]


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
    assert ingest(client)["removed"] == ["help-faq.md"]
    ingested.set()
    running.join(5)
    [response] = result
    assert response.json()["hits"] == old
    assert any(hit["source"] == "help-faq.md" for hit in old)


def streamed_events(
    served: TestClient,
    body: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> list[tuple[str, Any]]:
    """POST /ask/stream, read to the end: each event's name and data."""
    with served.stream(
        "POST", "/ask/stream", json=body, headers=headers
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "text/event-stream"
        )
        return [
            (name, json.loads(data))
            for name, data in read_events(response.iter_lines())
        ]


def test_read_events_splits_a_stream_into_its_events() -> None:
    lines = [
        ": ping",
        "event: token",
        'data: {"text": "Yes"}',
        "",
        "",
        "data: one",
        "data: two",
        "",
        "event: done",
        "data:{}",
        "",
    ]
    assert list(read_events(lines)) == [
        ("token", '{"text": "Yes"}'),
        ("message", "one\ntwo"),
        ("done", "{}"),
    ]


def test_ask_stream_sends_passages_then_tokens_then_done(
    served: TestClient,
) -> None:
    body = {"question": "staff discount"}
    received = streamed_events(served, body, AS_SAM)
    names = [name for name, _ in received]
    assert names[0] == "passages"
    assert names[-1] == "done"
    assert set(names[1:-1]) == {"token"}
    passages, done = received[0][1], received[-1][1]
    first = passages[0]["source"]
    pieces = "".join(data["text"] for name, data in received[1:-1])
    assert pieces == done["answer"] == f"From {first} [1]."
    assert done["sources"] == [first]
    assert done["model"] == "Qwen/Qwen3-1.7B"
    assert len(passages) == 3


def test_ask_stream_gives_the_same_answer_as_ask(served: TestClient) -> None:
    body = {"question": "staff discount"}
    asked = served.post("/ask", json=body, headers=AS_SAM).json()
    done = streamed_events(served, body, AS_SAM)[-1][1]
    assert done["answer"] == asked["answer"]
    assert done["sources"] == asked["sources"]


def test_ask_stream_names_no_source_for_a_decline(
    served: TestClient, models: FakeModels
) -> None:
    models.reply = "I don't know. [2]"
    body = {"question": "How much discount do staff get?"}
    done = streamed_events(served, body)[-1][1]
    assert done["answer"] == "I don't know. [2]"
    assert done["sources"] == []
    assert done["declined"] is True


def test_an_answer_that_cites_nothing_is_not_a_decline(
    served: TestClient, models: FakeModels
) -> None:
    """No sources has two causes: the model declined, or it answered
    without a citation. A page shows them differently, so every reply
    says which, the kept one from the cache too."""
    models.reply = "Staff get 30 percent off."
    body = {"question": "How much discount do staff get?"}
    asked = served.post("/ask", json=body, headers=AS_SAM).json()
    assert (asked["sources"], asked["declined"]) == ([], False)
    done = streamed_events(served, body, AS_SAM)[-1][1]
    assert done["cached"] is True
    assert (done["sources"], done["declined"]) == ([], False)
    models.reply = "I don't know."
    fresh = {"question": "Can I bring my dog to the workshop?"}
    done = streamed_events(served, fresh, AS_SAM)[-1][1]
    assert (done["sources"], done["declined"]) == ([], True)


def test_ask_stream_gives_a_customer_no_staff_passage(
    served: TestClient, models: FakeModels
) -> None:
    body = {"question": "How much discount do staff get?"}
    passages = streamed_events(served, body)[0][1]
    assert not {hit["source"] for hit in passages} & STAFF_ONLY
    [context] = models.contexts
    assert not {passage.source for passage in context} & STAFF_ONLY


def test_ask_stream_refuses_before_the_stream_starts(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    body = {"question": "returns", "model": "gemini-3.5-flash-lite"}
    response = served.post("/ask/stream", json=body)
    assert response.status_code == 503
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "detail": "GEMINI_API_KEY is not set on the server"
    }
    response = served.post("/ask/stream", json={"question": ""})
    assert response.status_code == 422


def test_ask_stream_reports_a_bad_field_once(served: TestClient) -> None:
    """The body is read in one place: a misspelt field is one error, as
    POST /ask reports it, not one per function that reads the body."""
    body = {"question": "returns", "modle": "gpt-6-luna"}
    streamed = served.post("/ask/stream", json=body)
    asked = served.post("/ask", json=body)
    assert streamed.status_code == asked.status_code == 422
    assert streamed.json() == asked.json()
    assert len(streamed.json()["detail"]) == 1


def test_ask_stream_says_when_the_answer_breaks_off(
    served: TestClient, models: FakeModels
) -> None:
    models.fail = "the model ran out of memory"
    body = {"question": "returns"}
    received = streamed_events(served, body)
    assert [name for name, _ in received] == ["passages", "token", "error"]
    assert received[-1][1] == {
        "detail": "RuntimeError: the model ran out of memory"
    }


def test_ask_stream_streams_a_hosted_model(
    served: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    closed: list[bool] = []

    def fake_streamed(provider: str) -> Any:
        assert provider == "anthropic"

        def stream(system: str, prompt: str, tokens: int) -> Iterator[str]:
            try:
                yield "Thirty days"
                yield " [2]."
            finally:
                closed.append(True)

        return stream

    monkeypatch.setattr("docqa.api.streamed", fake_streamed)
    body = {"question": "return an unused item", "model": HOSTED["anthropic"]}
    received = streamed_events(served, body)
    tokens = [data["text"] for name, data in received if name == "token"]
    assert tokens == ["Thirty days", " [2]."]
    done = received[-1][1]
    assert done["sources"] == [received[0][1][1]["source"]]
    assert closed == [True]


def test_a_hosted_stream_is_closed_once_stop_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    closed: list[bool] = []
    stop = threading.Event()

    def fake_streamed(provider: str) -> Any:
        def stream(system: str, prompt: str, tokens: int) -> Iterator[str]:
            try:
                for number in range(100):
                    yield f"word{number} "
            finally:
                closed.append(True)

        return stream

    monkeypatch.setattr("docqa.api.streamed", fake_streamed)
    put: list[str] = []

    def keep(piece: str) -> None:
        put.append(piece)
        if len(put) == 3:
            stop.set()

    Models().write(HOSTED["openai"], "q", [], keep, stop)
    assert put == ["word0 ", "word1 ", "word2 "]
    assert closed == [True]


# The app behind each URL listening gives, so a test can look inside it.
APPS: dict[str, Any] = {}


def listening_app(url: str) -> Any:
    return APPS[url]


@pytest.fixture
def listening(served: TestClient) -> Iterator[str]:
    """The same app on a real port of this computer, as docqa serve runs
    it: the URL to reach it at."""
    import socket

    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = uvicorn.Config(
        served.app, host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "the server did not start"
        time.sleep(0.02)
    APPS[f"http://127.0.0.1:{port}"] = served.app
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(10)


def test_docqa_stream_prints_the_answer_then_its_timings(
    listening: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = ["docqa", "stream", "staff discount", "--token", SAM_TOKEN]
    monkeypatch.setattr("sys.argv", [*arguments, "--url", listening])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("From ") and lines[0].endswith(" [1].")
    assert lines[1] == ""
    assert lines[2].startswith("Sources:     ")
    assert lines[3] == "Cached:      no"
    assert lines[4].startswith("Passages:    ") and lines[4].endswith(" s")
    assert lines[5].startswith("First token: ") and lines[5].endswith(" s")
    assert lines[6].startswith("Whole:       ")
    assert lines[6].endswith(" pieces)")
    passages = float(lines[4].split()[1])
    first = float(lines[5].split()[2])
    whole = float(lines[6].split()[1])
    assert passages <= first <= whole
    # "From", the file's name and "[1].": three pieces.
    assert lines[6].split()[3] == "(3"
    # The same question again: the kept answer, in one piece.
    main()
    again = capsys.readouterr().out.splitlines()
    assert again[0] == lines[0]
    assert again[3] == "Cached:      yes"
    assert again[6].split()[3:] == ["(1", "piece)"]


def test_docqa_stream_shows_the_server_s_refusal(
    listening: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DOCQA_TOKEN", ANA_TOKEN)
    arguments = ["docqa", "stream", "returns", "--url", listening]
    model = ["--model", "gemini-3.5-flash-lite"]
    monkeypatch.setattr("sys.argv", [*arguments, *model])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == (
        "docqa: 503: GEMINI_API_KEY is not set on the server"
    )
    # No piece came, so there is no half-written line to end.
    assert capsys.readouterr().out == ""


def test_docqa_stream_shows_an_answer_that_broke_off(
    listening: str, models: FakeModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    models.fail = "the model ran out of memory"
    monkeypatch.setenv("DOCQA_TOKEN", ANA_TOKEN)
    arguments = ["docqa", "stream", "returns", "--url", listening]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == (
        "docqa: RuntimeError: the model ran out of memory"
    )


def test_docqa_stream_says_when_no_server_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    arguments = ["docqa", "stream", "q", "--url", url, "--token", ANA_TOKEN]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit, match=f"docqa: no server at {url}"):
        main()


def test_the_model_stops_when_the_client_leaves(
    listening: str, models: FakeModels
) -> None:
    """Over a real connection: the client reads the first piece and hangs
    up, and the model stops long before its 200 words."""
    from urllib.request import Request, urlopen

    models.reply = " ".join(f"word{number}" for number in range(200))
    models.pause = 0.01
    request = Request(
        f"{listening}/ask/stream",
        data=json.dumps({"question": "returns"}).encode("utf-8"),
        headers={"Content-Type": "application/json", **AS_ANA},
    )
    with urlopen(request) as response:
        lines = (line.decode("utf-8") for line in response)
        for name, _ in read_events(lines):
            if name == "token":
                break
    deadline = time.monotonic() + 5
    written = -1
    while written != models.written:
        assert time.monotonic() < deadline, "the model is still writing"
        written = models.written
        time.sleep(0.2)
    assert models.written < 100
    # Stopped part-way, the answer is not whole: nothing is kept.
    assert len(listening_app(listening).state.cache) == 0


# Who is asking: the token in the header, and nothing else.


def path_with_values(path: str) -> str:
    """A route's path with a value in each of its parameters."""
    return path.replace("{name}", "returns-policy.md").replace(
        "{job_id}", "no-such-job"
    )


def test_every_route_but_health_needs_a_token(served: TestClient) -> None:
    """Walks every route in the app's OpenAPI description, so a route
    added later without the signed-in router fails here."""
    open_routes = {"/health"}
    checked = []
    paths = served.app.openapi()["paths"]  # type: ignore[attr-defined]
    for path, operations in paths.items():
        if path in open_routes:
            continue
        for method in operations:
            response = served.request(
                method,
                path_with_values(path),
                json={"question": "returns"},
                headers={"Authorization": ""},
            )
            assert response.status_code == 401, (
                f"{method.upper()} {path} answered "
                f"{response.status_code} without a token"
            )
            assert response.headers["www-authenticate"] == "Bearer"
            checked.append(f"{method.upper()} {path}")
    assert len(checked) == 9, checked


def test_no_route_takes_the_reader_from_the_client(
    served: TestClient,
) -> None:
    """A route behind a token can still leak, if what the filter reads
    comes from the request: a query parameter or a body field called
    reader. Every route's parameters and body are listed in the app's
    OpenAPI description; none may name a reader."""
    description = served.app.openapi()  # type: ignore[attr-defined]
    schemas = description["components"]["schemas"]
    for path, operations in description["paths"].items():
        for method, operation in operations.items():
            where = f"{method.upper()} {path}"
            names = [p["name"] for p in operation.get("parameters", [])]
            assert "reader" not in names, (
                f"{where} takes reader from the client"
            )
            body = operation.get("requestBody", {})
            for media in body.get("content", {}).values():
                model = media["schema"]["$ref"].rsplit("/", 1)[-1]
                assert "reader" not in schemas[model]["properties"], (
                    f"{where} takes reader from the client"
                )


def test_an_unknown_token_is_a_401(served: TestClient) -> None:
    response = served.get(
        "/documents", headers={"Authorization": "Bearer dq_made-up"}
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "Unknown or ended token"}
    assert response.headers["www-authenticate"] == "Bearer"


def test_another_scheme_is_not_a_token(served: TestClient) -> None:
    response = served.get(
        "/documents", headers={"Authorization": f"Basic {ANA_TOKEN}"}
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}


def test_me_says_who_the_token_belongs_to(served: TestClient) -> None:
    assert served.get("/me").json() == {"name": "ana", "reader": "customer"}
    assert served.get("/me", headers=AS_SAM).json() == {
        "name": "sam",
        "reader": "staff",
    }


def test_a_reader_in_a_body_is_refused_on_every_route(
    served: TestClient,
) -> None:
    """A client that still says who it is gets a 422, not a quiet
    customer's answer and not staff's."""
    body = {"question": "staff discount", "reader": "staff"}
    for path in ["/search", "/ask", "/ask/stream"]:
        response = served.post(path, json=body)
        assert response.status_code == 422, path
        [error] = response.json()["detail"]
        assert error["loc"] == ["body", "reader"]
        assert error["type"] == "extra_forbidden"


def test_a_customer_may_not_start_an_ingest(client: TestClient) -> None:
    response = client.post("/ingest")
    assert response.status_code == 403
    assert response.json() == {"detail": "Only staff may do this"}


def test_a_removed_user_is_refused_at_the_next_request(
    served: TestClient, documents: Path
) -> None:
    """users.json is read again when it changes: no restart."""
    assert served.get("/me").status_code == 200
    assert Users(users_path(documents)).remove("ana")
    assert served.get("/me").status_code == 401
    assert served.get("/me", headers=AS_SAM).status_code == 200


def test_a_new_token_ends_the_old_one(
    served: TestClient, documents: Path
) -> None:
    token = Users(users_path(documents)).add("ana", "customer")
    assert served.get("/me").status_code == 401
    new = {"Authorization": f"Bearer {token}"}
    assert served.get("/me", headers=new).json()["name"] == "ana"


def test_the_users_file_keeps_no_token(documents: Path) -> None:
    users = Users(users_path(documents))
    token = users.add("lena", "staff")
    saved = users_path(documents).read_text(encoding="utf-8")
    assert token not in saved
    assert fingerprint(token) in saved
    assert token.startswith("dq_")
    assert len(token) == 46


def test_a_user_with_an_unknown_reader_stops_the_lookup(
    documents: Path,
) -> None:
    users = Users(users_path(documents))
    users.save({"max": {"reader": "admin", "token": fingerprint("dq_x")}})
    with pytest.raises(ValueError, match="no reader called admin"):
        users.find("dq_x")


def test_a_customer_token_keeps_staff_out_of_every_answer_route(
    served: TestClient, models: FakeModels
) -> None:
    """The reader's filter takes its value from the token on search, ask
    and the stream alike."""
    body = {"question": "How much discount do staff get?", "top": 10}
    hits = served.post("/search", json=body).json()["hits"]
    assert not {hit["source"] for hit in hits} & STAFF_ONLY
    ask = {"question": "How much discount do staff get?"}
    passages = served.post("/ask", json=ask).json()["passages"]
    assert not {hit["source"] for hit in passages} & STAFF_ONLY
    streamed = streamed_events(served, ask)[0][1]
    assert not {hit["source"] for hit in streamed} & STAFF_ONLY
    assert all(
        not {passage.source for passage in context} & STAFF_ONLY
        for context in models.contexts
    )


def test_docqa_user_add_prints_the_token_alone(
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = ["docqa", "user", "add", "lena", "--reader", "staff"]
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--documents", str(documents)]
    )
    main()
    captured = capsys.readouterr()
    [token] = captured.out.splitlines()
    assert Users(users_path(documents)).find(token) is not None
    assert "added lena (staff)" in captured.err
    monkeypatch.setattr(
        "sys.argv", ["docqa", "user", "list", "--documents", str(documents)]
    )
    main()
    assert capsys.readouterr().out == "lena         staff\n"


def test_docqa_user_remove_says_when_there_is_no_such_user(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = ["docqa", "user", "remove", "nobody"]
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--documents", str(documents)]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == "docqa: no user called nobody"


def test_docqa_stream_needs_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCQA_TOKEN", raising=False)
    monkeypatch.setattr("sys.argv", ["docqa", "stream", "returns"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == (
        "docqa: no token; pass --token or set DOCQA_TOKEN "
        "(docqa user add prints one)"
    )


def test_docqa_stream_shows_a_refused_token(
    listening: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = ["docqa", "stream", "returns", "--url", listening]
    monkeypatch.setattr("sys.argv", [*arguments, "--token", "dq_made-up"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == "docqa: 401: Unknown or ended token"


# The cache: what an answer depends on, and when it is forgotten.


@pytest.fixture
def working(
    documents: Path, models: FakeModels, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """The fake models, as in served, with the job worker running, so a
    test can ingest and ask in turn."""
    refresh(documents, store_path(documents))
    sign_up(documents)
    monkeypatch.setattr("docqa.api.meaning_of", word_meaning)
    monkeypatch.setattr("docqa.embed.embed_question", word_question)
    app = create_app(documents, models)
    with TestClient(app, headers=AS_ANA) as client:
        yield client


LAMP = {"question": "Is the lamp shade safe in a steamy room?"}
DISCOUNT = {"question": "How much discount do staff get?"}


def test_the_same_question_is_answered_once(
    served: TestClient, models: FakeModels
) -> None:
    first = served.post("/ask", json=LAMP).json()
    again = served.post(
        "/ask",
        json={"question": "  is the LAMP shade safe in a steamy room? "},
    ).json()
    assert first["cached"] is False
    assert again["cached"] is True
    assert again["answer"] == first["answer"]
    assert again["sources"] == first["sources"]
    assert again["passages"] == first["passages"]
    assert len(models.contexts) == 1


def test_another_model_or_method_is_another_answer(
    served: TestClient, models: FakeModels
) -> None:
    served.post("/ask", json=LAMP)
    by_model = served.post(
        "/ask", json={**LAMP, "model": "ibm-granite/granite-4.2-3b"}
    ).json()
    by_method = served.post("/ask", json={**LAMP, "method": "bm25"}).json()
    assert by_model["cached"] is False
    assert by_method["cached"] is False
    assert len(models.contexts) == 3


def test_a_staff_answer_is_never_handed_to_a_customer(
    served: TestClient, models: FakeModels
) -> None:
    """Sam asks first, so his answer is kept. Ana's key holds her own
    reader and version, so she gets an answer of her own, from public
    passages only."""
    staff = served.post("/ask", json=DISCOUNT, headers=AS_SAM).json()
    customer = served.post("/ask", json=DISCOUNT).json()
    assert set(staff["sources"]) & STAFF_ONLY
    assert customer["cached"] is False, "a customer got staff's kept answer"
    assert not set(customer["sources"]) & STAFF_ONLY
    assert not {hit["source"] for hit in customer["passages"]} & STAFF_ONLY
    assert len(models.contexts) == 2


def test_customers_share_their_answers(
    served: TestClient, documents: Path, models: FakeModels
) -> None:
    """The key holds the reader, not the user's name: an answer depends
    on what its reader may read, and every customer may read the same."""
    lena = Users(users_path(documents)).add("lena", "customer")
    served.post("/ask", json=LAMP)
    shared_answer = served.post(
        "/ask", json=LAMP, headers={"Authorization": f"Bearer {lena}"}
    ).json()
    assert shared_answer["cached"] is True
    assert len(models.contexts) == 1


def change_one(documents: Path, change: str, source: str) -> None:
    """Change the document an answer came from: its text, its access or
    whether it is there at all."""
    path = documents / source
    if change == "text":
        path.write_text(
            path.read_text(encoding="utf-8")
            + "\n\n## Steam\n\nKeep every shade away from steam.\n",
            encoding="utf-8",
        )
    elif change == "deleted":
        path.unlink()
    else:
        access = documents / "access.toml"
        text = access.read_text(encoding="utf-8")
        listed = f'    "{source}",\n'
        assert listed in text
        access.write_text(text.replace(listed, ""), encoding="utf-8")


def ingest_both_ways(
    client: TestClient,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """POST /ingest as staff and wait for its job; the job's result as
    staff see it, then as a customer sees it."""
    job = finished(client, client.post("/ingest", headers=AS_SAM).json())
    assert job["status"] == "done", job["error"]
    customer = client.get(f"/jobs/{job['id']}", headers=AS_ANA).json()
    return job["result"], customer["result"]


@pytest.mark.parametrize("change", ["text", "deleted", "access"])
def test_an_answer_is_forgotten_when_its_document_changes(
    working: TestClient, documents: Path, models: FakeModels, change: str
) -> None:
    first = working.post("/ask", json=LAMP).json()
    [source] = first["sources"]
    change_one(documents, change, source)
    staff, customer = ingest_both_ways(working)
    assert customer["forgotten"] == 1
    assert staff["forgotten"] == 0
    again = working.post("/ask", json=LAMP).json()
    assert again["cached"] is False
    assert len(models.contexts) == 2
    if change != "text":
        # Deleted, or now for staff only: Ana's new answer cannot use it.
        assert source not in {hit["source"] for hit in again["passages"]}


def test_a_staff_document_s_change_keeps_the_customers_answers(
    working: TestClient, documents: Path, models: FakeModels
) -> None:
    """The version is each reader's own: the staff handbook changes what
    Sam may read, not what Ana may read."""
    working.post("/ask", json=LAMP)
    working.post("/ask", json=DISCOUNT, headers=AS_SAM)
    change_one(documents, "text", "staff-handbook.md")
    staff, customer = ingest_both_ways(working)
    assert staff["forgotten"] == 1
    assert customer["forgotten"] == 0
    assert working.post("/ask", json=LAMP).json()["cached"] is True
    sam = working.post("/ask", json=DISCOUNT, headers=AS_SAM).json()
    assert sam["cached"] is False
    assert len(models.contexts) == 3


def test_an_answer_written_during_an_ingest_keeps_its_old_version(
    working: TestClient,
    documents: Path,
    models: FakeModels,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model is still writing when the ingest swaps in a new library.
    The answer was made from the old documents, so it is kept under the
    old version, and the next request, on the new version, misses."""
    writing = threading.Event()
    ingested = threading.Event()
    real_answer = models.answer

    def slow_answer(model: str, question: str, context: list[Passage]) -> str:
        writing.set()
        ingested.wait(5)
        return real_answer(model, question, context)

    monkeypatch.setattr(models, "answer", slow_answer)
    result: list[Any] = []
    running = threading.Thread(
        target=lambda: result.append(working.post("/ask", json=LAMP))
    )
    running.start()
    assert writing.wait(5)
    # Any public document will do: a change to it is a new version.
    change_one(documents, "text", "lamp-shades.md")
    ingest(working)
    ingested.set()
    running.join(5)
    [response] = result
    assert response.json()["cached"] is False
    monkeypatch.setattr(models, "answer", real_answer)
    again = working.post("/ask", json=LAMP).json()
    assert again["cached"] is False
    assert len(models.contexts) == 2


def test_a_kept_answer_streams_as_one_piece(served: TestClient) -> None:
    asked = served.post("/ask", json=LAMP).json()
    events = streamed_events(served, LAMP)
    assert [name for name, _ in events] == ["passages", "token", "done"]
    assert events[0][1] == asked["passages"]
    assert events[1][1] == {"text": asked["answer"]}
    assert events[2][1]["cached"] is True
    assert events[2][1]["sources"] == asked["sources"]


def test_a_streamed_answer_is_kept_for_ask(
    served: TestClient, models: FakeModels
) -> None:
    events = streamed_events(served, LAMP)
    assert events[-1][1]["cached"] is False
    asked = served.post("/ask", json=LAMP).json()
    assert asked["cached"] is True
    assert asked["answer"] == events[-1][1]["answer"]
    assert len(models.contexts) == 1


def test_an_answer_that_broke_off_is_not_kept(
    served: TestClient, models: FakeModels
) -> None:
    models.fail = "the model ran out of memory"
    events = streamed_events(served, LAMP)
    assert events[-1][0] == "error"
    models.fail = ""
    assert served.post("/ask", json=LAMP).json()["cached"] is False


def entry(text: str, access: str) -> Entry:
    return Entry(fingerprint=text, access=access, passages=[])


def test_a_reader_s_version_changes_only_with_what_they_may_read() -> None:
    entries = {
        "returns.md": entry("aaa", "public"),
        "handbook.md": entry("bbb", "staff"),
    }
    customer = version_of(entries, "customer")
    staff = version_of(entries, "staff")
    assert customer != staff
    changed = {**entries, "handbook.md": entry("ccc", "staff")}
    assert version_of(changed, "customer") == customer
    assert version_of(changed, "staff") != staff
    for after in (
        {**entries, "returns.md": entry("ddd", "public")},
        {**entries, "returns.md": entry("aaa", "staff")},
        {"handbook.md": entries["handbook.md"]},
        {**entries, "new.md": entry("eee", "public")},
    ):
        assert version_of(after, "customer") != customer
        assert version_of(after, "staff") != staff


def kept(text: str) -> Kept:
    return Kept(answer=text, sources=[], found=[])


def key(question: str, reader: str = "customer", version: str = "v1") -> Key:
    return Key(reader, version, "Qwen/Qwen3-1.7B", "rerank", question)


def test_the_cache_drops_the_answer_used_longest_ago() -> None:
    cache = Cache(limit=2)
    cache.put(key("one"), kept("1"))
    cache.put(key("two"), kept("2"))
    assert cache.get(key("one")) == kept("1")
    cache.put(key("three"), kept("3"))
    assert cache.get(key("two")) is None
    assert cache.get(key("one")) == kept("1")
    assert len(cache) == 2


def test_forget_older_drops_old_versions_and_counts_by_reader() -> None:
    cache = Cache()
    cache.put(key("one", "customer", "c1"), kept("1"))
    cache.put(key("two", "customer", "c2"), kept("2"))
    cache.put(key("one", "staff", "s1"), kept("3"))
    lost = cache.forget_older({"customer": "c2", "staff": "s2"})
    assert lost == {"customer": 1, "staff": 1}
    assert len(cache) == 1
    assert cache.get(key("two", "customer", "c2")) == kept("2")


# The contract: openapi.json, beside python/, and replies that keep to it.

CONTRACT_FILE = Path(__file__).parents[2] / "openapi.json"


def test_the_saved_contract_is_the_apps(served: TestClient) -> None:
    """openapi.json is what clients read. A change to a route or a model
    that is not saved to it fails here, so every change to the contract
    shows in the diff of openapi.json, where a reviewer can see it."""
    description = served.app.openapi()  # type: ignore[attr-defined]
    saved = CONTRACT_FILE.read_text(encoding="utf-8")
    assert contract_text(description) == saved, (
        "openapi.json is not the app's contract; run: uv run docqa "
        "contract write, then read the diff of openapi.json"
    )


def test_every_route_names_its_operation_after_its_function(
    served: TestClient,
) -> None:
    description = served.app.openapi()  # type: ignore[attr-defined]
    ids = [
        operation["operationId"]
        for operations in description["paths"].values()
        for operation in operations.values()
    ]
    assert ids == [
        "health",
        "me",
        "list_documents",
        "get_document",
        "ingest",
        "get_job",
        "search",
        "ask",
        "ask_stream",
        "feedback",
    ]


def test_every_route_but_health_lists_its_401(served: TestClient) -> None:
    description = served.app.openapi()  # type: ignore[attr-defined]
    for path, operations in description["paths"].items():
        for method, operation in operations.items():
            listed = "401" in operation["responses"]
            assert listed == (path != "/health"), f"{method} {path}"


def ask_hosted_without_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, path: str
) -> Any:
    for name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    body = {"question": "returns", "model": "gemini-3.5-flash-lite"}
    return client.post(path, json=body)


NO_HEADER = {"Authorization": ""}
NO_SUCH_ANSWER = {"answer_id": "no-such-answer", "rating": "down"}
UNKNOWN_TOKEN = {"Authorization": "Bearer dq_made-up"}

# Each refusal a route can answer, made to happen: the operation, the
# request, and the status it must get. The requests go as ana, unless
# they send other headers.
REFUSALS: list[tuple[str, str, str, dict[str, Any], dict[str, str], int]] = [
    ("me", "GET", "/me", {}, NO_HEADER, 401),
    ("list_documents", "GET", "/documents", {}, UNKNOWN_TOKEN, 401),
    ("search", "POST", "/search", {"question": "x"}, UNKNOWN_TOKEN, 401),
    ("get_document", "GET", "/documents/gift-cards.md", {}, NO_HEADER, 401),
    ("get_document", "GET", "/documents/staff-handbook.md", {}, {}, 404),
    ("get_job", "GET", "/jobs/no-such-job", {}, UNKNOWN_TOKEN, 401),
    ("get_job", "GET", "/jobs/no-such-job", {}, {}, 404),
    ("ingest", "POST", "/ingest", {}, NO_HEADER, 401),
    ("ingest", "POST", "/ingest", {}, {}, 403),
    ("ask", "POST", "/ask", {"question": "x"}, UNKNOWN_TOKEN, 401),
    ("ask_stream", "POST", "/ask/stream", {"question": "x"}, NO_HEADER, 401),
    ("search", "POST", "/search", {"question": ""}, {}, 422),
    ("ask", "POST", "/ask", {"question": "x", "reader": "staff"}, {}, 422),
    ("ask_stream", "POST", "/ask/stream", {"modle": "x"}, {}, 422),
    ("feedback", "POST", "/feedback", {}, NO_HEADER, 401),
    ("feedback", "POST", "/feedback", NO_SUCH_ANSWER, {}, 404),
    ("feedback", "POST", "/feedback", {"answer_id": "x"}, {}, 422),
]


@pytest.mark.parametrize(
    ("operation", "method", "path", "body", "headers", "status"),
    REFUSALS,
    ids=[f"{row[0]}-{row[-1]}" for row in REFUSALS],
)
def test_every_refusal_keeps_to_the_contract(
    served: TestClient,
    operation: str,
    method: str,
    path: str,
    body: dict[str, Any],
    headers: dict[str, str],
    status: int,
) -> None:
    """The contract's refusals are written by hand, so they can lie. Each
    one is made to happen here, and its reply checked against it."""
    response = served.request(
        method, path, json=body or None, headers=headers
    )
    assert response.status_code == status
    description = served.app.openapi()  # type: ignore[attr-defined]
    assert (
        reply_problems(description, operation, status, response.json()) == []
    )


# The 503 of a hosted model without its key, made to happen below.
MISSING_KEY = [("ask", "/ask"), ("ask_stream", "/ask/stream")]


@pytest.mark.parametrize(("operation", "path"), MISSING_KEY)
def test_a_missing_key_keeps_to_the_contract(
    served: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    path: str,
) -> None:
    response = ask_hosted_without_key(served, monkeypatch, path)
    assert response.status_code == 503
    description = served.app.openapi()  # type: ignore[attr-defined]
    assert reply_problems(description, operation, 503, response.json()) == []


def test_every_listed_refusal_is_made_to_happen(served: TestClient) -> None:
    """Each refusal in the contract needs a row in REFUSALS, or the 503
    test: a refusal listed and never made to happen could be a lie. The
    422s are FastAPI's own, written from the models, so they are left
    out."""
    description = served.app.openapi()  # type: ignore[attr-defined]
    listed = {
        (operation["operationId"], int(status))
        for operations in description["paths"].values()
        for operation in operations.values()
        for status in operation["responses"]
        if int(status) >= 400 and status != "422"
    }
    made = {(row[0], row[-1]) for row in REFUSALS}
    made |= {(operation, 503) for operation, _ in MISSING_KEY}
    assert sorted(listed - made) == []


def test_every_success_keeps_to_the_contract(served: TestClient) -> None:
    description = served.app.openapi()  # type: ignore[attr-defined]
    replies = [
        ("health", served.get("/health")),
        ("me", served.get("/me")),
        ("list_documents", served.get("/documents")),
        ("get_document", served.get("/documents/returns-policy.md")),
        ("search", served.post("/search", json={"question": "returns"})),
        ("ask", served.post("/ask", json={"question": "returns"})),
        ("ingest", served.post("/ingest", headers=AS_SAM)),
    ]
    answer_id = replies[5][1].json()["id"]
    rated = {"answer_id": answer_id, "rating": "up"}
    replies.append(("feedback", served.post("/feedback", json=rated)))
    for operation, response in replies:
        problems = reply_problems(
            description, operation, response.status_code, response.json()
        )
        assert problems == [], operation


def test_ingest_says_where_its_job_is_as_the_contract_lists(
    served: TestClient,
) -> None:
    response = served.post("/ingest", headers=AS_SAM)
    description = served.app.openapi()  # type: ignore[attr-defined]
    _, _, operation = find_operation(description, "ingest")
    assert "Location" in operation["responses"]["202"]["headers"]
    assert response.headers["location"] == f"/jobs/{response.json()['id']}"


def event_problems(
    description: dict[str, Any], name: str, data: Any
) -> list[str]:
    """What is wrong with one event of POST /ask/stream, by the contract."""
    _, _, operation = find_operation(description, "ask_stream")
    content = operation["responses"]["200"]["content"]["text/event-stream"]
    kinds = {
        kind["properties"]["event"]["const"]: kind
        for kind in content["itemSchema"]["oneOf"]
    }
    if name not in kinds:
        return [f"the contract lists no {name} event, only {list(kinds)}"]
    schema = {
        **kinds[name]["properties"]["data"]["contentSchema"],
        "components": description["components"],
    }
    return [
        error.message
        for error in Draft202012Validator(schema).iter_errors(data)
    ]


def test_every_event_keeps_to_the_contract(
    served: TestClient, models: FakeModels
) -> None:
    description = served.app.openapi()  # type: ignore[attr-defined]
    body = {"question": "returns"}
    answered = streamed_events(served, body)
    kept = streamed_events(served, body)
    models.fail = "the model ran out of memory"
    broken = streamed_events(served, {"question": "gift cards"})
    received = answered + kept + broken
    assert {name for name, _ in received} == {
        "passages",
        "token",
        "done",
        "error",
    }
    for name, data in received:
        assert event_problems(description, name, data) == [], name


def test_reply_problems_names_what_is_wrong(served: TestClient) -> None:
    description = served.app.openapi()  # type: ignore[attr-defined]
    good = {"name": "ana", "reader": "customer"}
    assert reply_problems(description, "me", 200, good) == []
    assert reply_problems(description, "me", 200, {"name": "ana"}) == [
        "body: 'reader' is a required property"
    ]
    assert reply_problems(
        description, "me", 200, {"name": "ana", "reader": "admin"}
    ) == ["reader: 'admin' is not one of ['customer', 'staff']"]
    assert reply_problems(description, "me", 404, {"detail": "x"}) == [
        "GET /me lists no 404, only 200, 401"
    ]
    with pytest.raises(KeyError):
        find_operation(description, "delete_everything")


def test_docqa_contract_checks_a_saved_reply(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = tmp_path / "me.json"
    reply.write_text('{"name": "ana", "reader": "staff"}', encoding="utf-8")
    argv = [
        "docqa",
        "contract",
        "check",
        str(reply),
        "--operation",
        "me",
        "--contract",
        str(CONTRACT_FILE),
    ]
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert capsys.readouterr().out == (
        f"{reply} keeps to me 200 in {CONTRACT_FILE}\n"
    )
    reply.write_text('{"name": "ana"}', encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    assert capsys.readouterr().err == (
        "docqa: body: 'reader' is a required property\n"
    )


def test_docqa_contract_writes_the_app_s_description(
    served: TestClient,
    documents: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written = tmp_path / "openapi.json"
    argv = [
        "docqa",
        "contract",
        "write",
        "--documents",
        str(documents),
        "--contract",
        str(written),
    ]
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert capsys.readouterr().err == f"docqa: {written} written\n"
    assert written.read_text(encoding="utf-8") == CONTRACT_FILE.read_text(
        encoding="utf-8"
    )
    main()
    assert capsys.readouterr().err == f"docqa: {written} unchanged\n"


def test_docqa_contract_lists_each_route_and_its_statuses(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["docqa", "contract", "routes", "--contract", str(CONTRACT_FILE)]
    monkeypatch.setattr("sys.argv", argv)
    main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 10
    assert lines[0].split() == ["GET", "/health", "health", "200"]
    assert lines[-2].split() == [
        "POST",
        "/ask/stream",
        "ask_stream",
        "200",
        "401",
        "422",
        "503",
    ]
    assert lines[-1].split() == [
        "POST",
        "/feedback",
        "feedback",
        "200",
        "401",
        "404",
        "422",
    ]


def test_every_answer_gets_an_id_of_its_own(served: TestClient) -> None:
    """A kept answer is given again under a new id: a rating names what
    one reader was shown, at one time."""
    body = {"question": "returns"}
    first = served.post("/ask", json=body).json()
    again = served.post("/ask", json=body).json()
    streamed = dict(streamed_events(served, body))
    assert again["cached"] and streamed["done"]["cached"]
    ids = {first["id"], again["id"], streamed["done"]["id"]}
    assert len(ids) == 3


def rate(
    served: TestClient,
    answer_id: str,
    rating: str,
    note: str = "",
    headers: dict[str, str] | None = None,
) -> Any:
    body = {"answer_id": answer_id, "rating": rating, "note": note}
    return served.post("/feedback", json=body, headers=headers)


def test_feedback_keeps_the_answer_the_server_gave(
    served: TestClient, documents: Path
) -> None:
    answer = served.post("/ask", json={"question": "returns"}).json()
    response = rate(served, answer["id"], "down", "It never says how long.")
    assert response.status_code == 200
    assert response.json() == {
        "answer_id": answer["id"],
        "rating": "down",
        "note": "It never says how long.",
    }
    [kept] = Ratings(feedback_path(documents)).listed()
    assert kept["user"] == "ana"
    assert kept["reader"] == "customer"
    assert kept["question"] == "returns"
    assert kept["model"] == "Qwen/Qwen3-1.7B"
    assert kept["answer"] == answer["answer"]
    assert kept["sources"] == answer["sources"]
    assert [hit["text"] for hit in kept["passages"]] == [
        hit["text"] for hit in answer["passages"]
    ]
    assert kept["rating"] == "down"


def test_a_streamed_answer_is_rated_by_the_id_in_done(
    served: TestClient, documents: Path
) -> None:
    events = dict(streamed_events(served, {"question": "gift cards"}))
    assert rate(served, events["done"]["id"], "up").status_code == 200
    [kept] = Ratings(feedback_path(documents)).listed()
    assert kept["answer"] == events["done"]["answer"]


def test_a_second_rating_takes_the_first_ones_place(
    served: TestClient, documents: Path
) -> None:
    answer_id = served.post("/ask", json={"question": "returns"}).json()["id"]
    rate(served, answer_id, "up")
    rate(served, answer_id, "down", "Wrong number of days.")
    [kept] = Ratings(feedback_path(documents)).listed()
    assert (kept["rating"], kept["note"]) == ("down", "Wrong number of days.")


def test_another_users_answer_is_missing(
    served: TestClient, documents: Path
) -> None:
    """Sam cannot rate Ana's answer, nor learn that it exists: the same
    404 as for an id nobody was given."""
    answer_id = served.post("/ask", json={"question": "returns"}).json()["id"]
    others = rate(served, answer_id, "down", headers=AS_SAM)
    unknown = rate(served, "no-such-answer", "down")
    assert others.status_code == unknown.status_code == 404
    assert others.json() == unknown.json() == {"detail": "No such answer"}
    assert not feedback_path(documents).exists()


def test_feedback_takes_no_answer_text_from_the_client(
    served: TestClient,
) -> None:
    """What was asked and answered comes from the server's memory. A body
    that brings its own answer is refused, not trusted."""
    answer_id = served.post("/ask", json={"question": "returns"}).json()["id"]
    body = {"answer_id": answer_id, "rating": "down", "answer": "Made up."}
    response = served.post("/feedback", json=body)
    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "answer"]


def test_a_rating_is_up_or_down(served: TestClient) -> None:
    answer_id = served.post("/ask", json={"question": "returns"}).json()["id"]
    response = rate(served, answer_id, "thumbs-down")
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "rating"]


def test_the_server_forgets_the_oldest_answer_past_its_limit() -> None:
    answers = Answers(limit=2)
    given = [
        answers.give("ana", "customer", q, "m", "rerank", "a", [], [], "v")
        for q in ("one", "two", "three")
    ]
    assert answers.find(given[0].id, "ana") is None
    assert answers.find(given[2].id, "ana") == given[2]
    assert answers.find(given[2].id, "sam") is None


QWEN_COPY = ServedModel("ggml-org/Qwen3-1.7B-GGUF", "Q4_K_M", 4096)
NO_CLIENT: Any = None


@pytest.fixture
def behind(documents: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The API with an inference server for its local answers."""
    refresh(documents, store_path(documents))
    sign_up(documents)
    models = ServerModels(NO_CLIENT, QWEN_COPY)
    return TestClient(create_app(documents, models), headers=AS_ANA)


def test_the_server_answers_under_the_name_of_the_model_it_runs(
    behind: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask(
        client: Any, served: ServedModel, prompt: str, tokens: int
    ) -> str:
        assert served == QWEN_COPY
        assert "Question: return an unused item" in prompt
        return "Within 30 days [1]."

    monkeypatch.setattr("docqa.api.ask_server", ask)
    body = {"question": "return an unused item", "method": "bm25"}
    reply = behind.post("/ask", json=body).json()
    assert reply["answer"] == "Within 30 days [1]."
    assert reply["model"] == "Qwen/Qwen3-1.7B"
    # A model the server does not run is refused, not quietly replaced.
    other = {**body, "model": "microsoft/Phi-4-mini-instruct"}
    for route in ("/ask", "/ask/stream"):
        refused = behind.post(route, json=other)
        assert refused.status_code == 503
        assert refused.json()["detail"] == (
            "The inference server runs Qwen/Qwen3-1.7B, not "
            "microsoft/Phi-4-mini-instruct"
        )


def test_the_server_gets_two_questions_at_the_same_time(
    behind: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each answer waits for the other question to arrive: with a lock
    around the model, the first would wait for ever."""
    both = threading.Barrier(2, timeout=20)

    def ask(
        client: Any, served: ServedModel, prompt: str, tokens: int
    ) -> str:
        both.wait()
        return "Yes [1]."

    monkeypatch.setattr("docqa.api.ask_server", ask)
    statuses: list[int] = []

    def user(question: str) -> None:
        body = {"question": question, "method": "bm25"}
        statuses.append(behind.post("/ask", json=body).status_code)

    users = [
        threading.Thread(target=user, args=(question,))
        for question in ("return an unused item", "delivery to Norway")
    ]
    for one in users:
        one.start()
    for one in users:
        one.join()
    assert statuses == [200, 200]


def test_a_server_that_stops_is_a_503_and_an_error_event(
    behind: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*arguments: Any) -> str:
        raise ServerError("no server answers at http://127.0.0.1:9931")

    monkeypatch.setattr("docqa.api.ask_server", gone)
    monkeypatch.setattr("docqa.api.stream_server", gone)
    body = {"question": "return an unused item", "method": "bm25"}
    refused = behind.post("/ask", json=body)
    assert refused.status_code == 503
    assert "no server answers" in refused.json()["detail"]
    name, data = streamed_events(behind, body)[-1]
    assert name == "error"
    assert "no server answers" in data["detail"]


def test_a_server_with_another_model_cannot_stand_in() -> None:
    granite = ServedModel("ibm-granite/granite-4.0-1b-GGUF", "Q4_K_M", 4096)
    with pytest.raises(ServerError, match="not one of the models"):
        ServerModels(NO_CLIENT, granite)
