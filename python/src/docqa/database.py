"""DocQA's passages in PostgreSQL, one row per passage."""

import os
from datetime import date

import psycopg

from docqa.ingest import Passage

# The database compose.yaml starts on this computer. Set DATABASE_URL to
# use another one, and keep its password in your .env file.
LOCAL_URL = "postgresql://docqa:docqa@localhost:5433/docqa"

TABLES = """
CREATE TABLE IF NOT EXISTS passages (
    id integer PRIMARY KEY,
    source text NOT NULL,
    heading text NOT NULL,
    body text NOT NULL,
    written date,
    access text NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_source ON passages (source);
"""

INSERT = """
INSERT INTO passages (id, source, heading, body, written, access)
VALUES (%s, %s, %s, %s, %s, %s)
"""


def database_url() -> str:
    """DATABASE_URL if it is set, or the database on this computer."""
    return os.environ.get("DATABASE_URL", "").strip() or LOCAL_URL


def create_tables(connection: psycopg.Connection) -> None:
    """Make the passages table and its index, unless they exist."""
    connection.execute(TABLES)


def save_passages(
    connection: psycopg.Connection, passages: list[Passage]
) -> None:
    """Replace every row with these passages, numbered from 1 as search
    numbers them. Until the connection commits, other connections still
    see the old rows."""
    rows = []
    for number, passage in enumerate(passages, start=1):
        meta = passage.meta
        written = date.fromisoformat(meta.date) if meta.date else None
        rows.append(
            (
                number,
                passage.source,
                passage.heading,
                passage.text,
                written,
                meta.access,
            )
        )
    connection.execute("DELETE FROM passages")
    with connection.cursor() as cursor:
        cursor.executemany(INSERT, rows)


def count_by_source(connection: psycopg.Connection) -> list[tuple[str, int]]:
    """How many passages each source has, by source name."""
    query = """
        SELECT source, count(*) FROM passages
        GROUP BY source
        ORDER BY source
    """
    return connection.execute(query).fetchall()
