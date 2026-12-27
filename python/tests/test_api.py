from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.cli import main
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
    body = {"question": "staff discount", "top": 10}
    customer = client.post("/search", json=body).json()
    staff = client.post("/search", json={**body, "reader": "staff"}).json()
    assert customer["question"] == "staff discount"
    assert customer["hits"]
    assert not {hit["source"] for hit in customer["hits"]} & STAFF_ONLY
    assert {hit["source"] for hit in staff["hits"]} & STAFF_ONLY


def test_search_sends_hits_best_first_with_two_decimals(
    client: TestClient,
) -> None:
    hits = client.post(
        "/search", json={"question": "return an unused item"}
    ).json()["hits"]
    assert len(hits) == 3
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(round(score, 2) == score for score in scores)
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


def test_docqa_serve_stops_when_nothing_is_ingested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["docqa", "serve", "--documents", str(tmp_path)]
    )
    with pytest.raises(SystemExit, match="nothing ingested yet"):
        main()
