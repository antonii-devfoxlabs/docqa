import os
import sys
import uuid
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import psycopg
import pytest

from docqa.cli import main
from docqa.database import (
    count_by_source,
    create_tables,
    database_url,
    save_passages,
)
from docqa.ingest import Metadata, Passage

PUBLIC = Metadata("Returns policy", "2026-12-01", "", "public")
NO_DATE = Metadata("Lamp shades", "", "", "public")


@pytest.fixture
def url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The database of compose.yaml, with a schema of its own for this
    test, so your own passages table is never touched. The test is
    skipped when no database answers: run docker compose up -d first."""
    base = database_url()
    try:
        with psycopg.connect(base, connect_timeout=3) as connection:
            schema = f"test_{uuid.uuid4().hex}"
            connection.execute(f"CREATE SCHEMA {schema}")
    except psycopg.OperationalError:
        # In CI the database must answer: a skip would hide a broken one.
        if os.environ.get("CI"):
            raise
        pytest.skip("no database; run: docker compose up -d --wait")
    url = f"{base}?options=-csearch_path%3D{schema}"
    monkeypatch.setenv("DATABASE_URL", url)
    yield url
    with psycopg.connect(base) as connection:
        connection.execute(f"DROP SCHEMA {schema} CASCADE")


def test_each_passage_is_a_row_numbered_as_search_numbers_it(
    url: str,
) -> None:
    passages = [
        Passage("returns-policy.md", "Unused items", "60 days.", PUBLIC),
        Passage("lamp-shades.md", "Bulbs", "LED only.", NO_DATE),
    ]
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_passages(connection, passages)
        rows = connection.execute(
            "SELECT * FROM passages ORDER BY id"
        ).fetchall()
    assert rows == [
        (
            1,
            "returns-policy.md",
            "Unused items",
            "60 days.",
            date(2026, 12, 1),
            "public",
        ),
        (2, "lamp-shades.md", "Bulbs", "LED only.", None, "public"),
    ]


def test_saving_again_replaces_the_rows(url: str) -> None:
    first = [Passage("a.md", "A", "One.", PUBLIC)] * 3
    second = [Passage("b.md", "B", "Two.", PUBLIC)]
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_passages(connection, first)
        save_passages(connection, second)
        assert count_by_source(connection) == [("b.md", 1)]


def test_a_text_with_quotes_is_saved_as_written(url: str) -> None:
    text = "The shop's newest teapot; it's called 'Harbour'."
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_passages(connection, [Passage("a.md", "A", text, PUBLIC)])
        [(body,)] = connection.execute("SELECT body FROM passages").fetchall()
    assert body == text


def test_other_connections_see_the_rows_only_after_the_commit(
    url: str,
) -> None:
    with psycopg.connect(url) as writer, psycopg.connect(url) as reader:
        create_tables(writer)
        writer.commit()
        save_passages(writer, [Passage("a.md", "A", "One.", PUBLIC)])
        before = reader.execute("SELECT count(*) FROM passages").fetchone()
        writer.commit()
        after = reader.execute("SELECT count(*) FROM passages").fetchone()
    assert (before, after) == ((0,), (1,))


def test_source_has_an_index(url: str) -> None:
    with psycopg.connect(url) as connection:
        create_tables(connection)
        names = connection.execute(
            "SELECT indexname FROM pg_indexes"
            " WHERE schemaname = current_schema() AND tablename = 'passages'"
        ).fetchall()
    assert sorted(names) == [("passages_pkey",), ("passages_source",)]


def test_db_saves_the_store_and_counts_each_source(
    url: str,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    main()
    capsys.readouterr()
    arguments = ["docqa", "db", "--documents", str(documents)]
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "contact-and-hours.md        12"
    assert output.splitlines()[-1] == "saved 125 passages in PostgreSQL"


def test_db_says_when_the_database_does_not_answer(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    main()
    # Nothing listens on port 1, so the connection is refused at once.
    monkeypatch.setenv("DATABASE_URL", "postgresql://docqa@localhost:1/x")
    arguments = ["docqa", "db", "--documents", str(documents)]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value).startswith("docqa: cannot reach the database")
