"""--offline: what it stops, what it lets through, and what it says."""

import os
import socket
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from docqa import cli, offline
from docqa.api import Models
from docqa.database import database_url, reader_url
from docqa.offline import (
    OfflineError,
    go_offline,
    on_this_computer,
    refuse_hosted,
    refuse_others,
)
from docqa.providers import (
    anthropic_client,
    google_client,
    openai_client,
)


@pytest.fixture
def no_internet(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """DocQA offline for one test. The hook itself stays in Python for
    good, so the test takes the switch back out of the list."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    go_offline()
    yield
    offline.switched_on.clear()


@pytest.mark.parametrize(
    ("host", "here"),
    [
        ("localhost", True),
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("::1", True),
        (b"localhost", True),
        (None, True),
        ("192.168.1.20", False),
        ("0.0.0.0", False),
        ("huggingface.co", False),
        ("localhost.example.com", False),
        ("127.0.0.1.example.com", False),
    ],
)
def test_only_this_computer_s_own_names_count_as_here(
    host: object, here: bool
) -> None:
    assert on_this_computer(host) is here


def test_offline_stops_a_lookup_before_it_leaves(no_internet: None) -> None:
    with pytest.raises(OfflineError, match="connection to huggingface.co"):
        socket.getaddrinfo("huggingface.co", 443)


def test_offline_stops_a_connection_by_address(no_internet: None) -> None:
    # 192.0.2.1 is kept for documentation: no computer has it.
    with socket.socket() as connection:
        connection.settimeout(1)
        with pytest.raises(OfflineError, match=r"192\.0\.2\.1"):
            connection.connect(("192.0.2.1", 443))


def test_offline_stops_the_older_lookups(no_internet: None) -> None:
    with pytest.raises(OfflineError, match="connection to huggingface.co"):
        socket.gethostbyname("huggingface.co")
    with pytest.raises(OfflineError, match=r"192\.0\.2\.1"):
        socket.gethostbyaddr("192.0.2.1")


@pytest.mark.parametrize("call", ["sendto", "sendmsg"])
def test_offline_stops_a_single_message(call: str, no_internet: None) -> None:
    address = ("192.0.2.1", 9)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as message:
        with pytest.raises(OfflineError, match=r"192\.0\.2\.1"):
            if call == "sendto":
                message.sendto(b"hello", address)
            else:
                message.sendmsg([b"hello"], [], 0, address)


def test_offline_lets_this_computer_through(no_internet: None) -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        with socket.create_connection(server.getsockname(), timeout=5):
            pass


def test_the_hook_does_nothing_until_offline_is_asked_for() -> None:
    refuse_others("socket.getaddrinfo", ("huggingface.co", 443, 0, 0, 0))


def test_offline_is_set_before_hugging_face_reads_it(
    no_internet: None,
) -> None:
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_no_hosted_client_is_made_offline(
    monkeypatch: pytest.MonkeyPatch, no_internet: None
) -> None:
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "a-test-key")
    for make in (anthropic_client, google_client, openai_client):
        with pytest.raises(OfflineError, match="keeps every question"):
            make()


def test_the_api_refuses_a_hosted_model_offline(no_internet: None) -> None:
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as refused:
        Models().check("claude-haiku-5-5")
    assert refused.value.status_code == 503
    assert "--offline" in str(refused.value.detail)


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://docqa:docqa@db.example.com:5432/docqa",
        "postgresql://docqa:docqa@localhost,db.example.com/docqa",
        "host=localhost hostaddr=192.0.2.1 dbname=docqa",
    ],
)
def test_offline_refuses_a_database_elsewhere(
    url: str, monkeypatch: pytest.MonkeyPatch, no_internet: None
) -> None:
    monkeypatch.setenv("DATABASE_URL", url)
    with pytest.raises(OfflineError, match="a database on this computer"):
        database_url()
    monkeypatch.delenv("DATABASE_URL")
    monkeypatch.setenv("READER_DATABASE_URL", url)
    with pytest.raises(OfflineError, match="a database on this computer"):
        reader_url()


def test_offline_keeps_the_database_here(
    monkeypatch: pytest.MonkeyPatch, no_internet: None
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert "localhost" in database_url()
    monkeypatch.setenv("DATABASE_URL", "host=/tmp dbname=docqa")
    assert database_url() == "host=/tmp dbname=docqa"


def test_hosted_models_are_free_to_use_without_offline() -> None:
    refuse_hosted("openai")


def test_ask_offline_says_why_instead_of_asking_for_a_key(
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_internet: None,
) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    cli.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docqa",
            "--offline",
            "ask",
            "How long can I send a mug back?",
            "--documents",
            str(documents),
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert "--offline keeps every question" in str(stopped.value.code)


def test_offline_refuses_a_model_server_elsewhere(no_internet: None) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.open_server("http://models.example.com:9931")
    assert "not models.example.com" in str(stopped.value.code)
