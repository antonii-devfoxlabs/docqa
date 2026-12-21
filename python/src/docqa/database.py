"""DocQA's passages in PostgreSQL, one row per passage, and the vectors of
their children, one row per child."""

import os
from datetime import date

import numpy
import psycopg
from pgvector.psycopg import register_vector

from docqa.ingest import Passage

# The database compose.yaml starts on this computer. Set DATABASE_URL to
# use another one, and keep its password in your .env file.
LOCAL_URL = "postgresql://docqa:docqa@localhost:5433/docqa"

TABLES = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS passages (
    id integer PRIMARY KEY,
    source text NOT NULL,
    heading text NOT NULL,
    body text NOT NULL,
    written date,
    access text NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_source ON passages (source);
CREATE TABLE IF NOT EXISTS children (
    id integer PRIMARY KEY,
    parent integer NOT NULL,
    source text NOT NULL,
    access text NOT NULL,
    embedding vector(384) NOT NULL
);
"""

INSERT = """
INSERT INTO passages (id, source, heading, body, written, access)
VALUES (%s, %s, %s, %s, %s, %s)
"""

INSERT_CHILD = """
INSERT INTO children (id, parent, source, access, embedding)
VALUES (%s, %s, %s, %s, %s)
"""

# The closest child of each parent, closest parents first, among the
# children the reader may read, and with sources only those from these
# files. The WHERE runs before the LIMIT, so the LIMIT counts only rows
# that passed it. Exact search: every row left is measured, which is
# enough for 175 children.
NEAREST = """
SELECT parent, min(embedding <=> %(question)s) AS distance
FROM children
WHERE access = ANY(%(groups)s)
  AND (%(sources)s::text[] IS NULL OR source = ANY(%(sources)s))
GROUP BY parent
ORDER BY distance, parent
LIMIT %(k)s
"""


def database_url() -> str:
    """DATABASE_URL if it is set, or the database on this computer."""
    return os.environ.get("DATABASE_URL", "").strip() or LOCAL_URL


def create_tables(connection: psycopg.Connection) -> None:
    """Make the tables and their index, unless they exist, and let the
    connection send NumPy arrays as vectors."""
    connection.execute(TABLES)
    register_vector(connection)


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


def save_children(
    connection: psycopg.Connection,
    vectors: list[list[float]],
    parents: list[int],
    passages: list[Passage],
) -> None:
    """Replace every child row: its vector, the number of its parent
    passage, and its parent's file and access, numbered from 1 in child
    order."""
    rows = []
    for number, (vector, parent) in enumerate(
        zip(vectors, parents, strict=True), start=1
    ):
        passage = passages[parent - 1]
        embedding = numpy.asarray(vector, dtype=numpy.float32)
        rows.append(
            (number, parent, passage.source, passage.meta.access, embedding)
        )
    connection.execute("DELETE FROM children")
    with connection.cursor() as cursor:
        cursor.executemany(INSERT_CHILD, rows)


def nearest_parents_in(
    connection: psycopg.Connection,
    question: list[float],
    k: int = 3,
    *,
    groups: list[str],
    sources: list[str] | None = None,
) -> list[tuple[int, float]]:
    """The k parents whose children are closest to the question, best
    first, as nearest_parents finds them: (parent number, the cosine of
    its closest child). Only passages in the reader's access groups count;
    with sources, only those from these files. groups has no default, so
    no search can forget who is asking."""
    register_vector(connection)
    values = {
        "question": numpy.asarray(question, dtype=numpy.float32),
        "groups": groups,
        "sources": sources,
        "k": k,
    }
    rows = connection.execute(NEAREST, values).fetchall()
    # Cosine distance is 1 minus the cosine, so the cosine is 1 minus it.
    return [(parent, 1 - distance) for parent, distance in rows]


def count_by_source(connection: psycopg.Connection) -> list[tuple[str, int]]:
    """How many passages each source has, by source name."""
    query = """
        SELECT source, count(*) FROM passages
        GROUP BY source
        ORDER BY source
    """
    return connection.execute(query).fetchall()
