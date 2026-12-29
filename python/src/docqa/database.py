"""DocQA's passages in PostgreSQL, one row per passage, and the vectors of
their children, one row per child."""

import os
import time
from datetime import date

import numpy
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from docqa.ingest import Passage
from docqa.offline import OfflineError, is_offline, on_this_computer

# The database compose.yaml starts on this computer. Set DATABASE_URL to
# use another one, and keep its password in your .env file.
LOCAL_URL = "postgresql://docqa:docqa@localhost:5433/docqa"

# The role a model's query runs as: it logs in on its own and may read the
# shop's tables, nothing else. docqa tables makes it. On another server,
# make it there with a password of its own, and set READER_DATABASE_URL.
READER = "docqa_reader"
READER_LOCAL_PASSWORD = "docqa_reader"

# Each table docqa db builds, and the indexes PostgreSQL names after it.
# A search reads the live tables, "passages" and "children". docqa db
# builds new ones beside them, "passages_next" and "children_next", then
# switches. An index keeps its name when its table is renamed, so a
# switch renames the indexes too. Otherwise the next build would find
# "passages_next_source" taken by the live table's index and make none.
INDEXES = {"passages": ["pkey", "source"], "children": ["pkey"]}
LIVE = ""
NEXT = "_next"
PREVIOUS = "_previous"

# How long a switch waits for searches that are using a table. While it
# waits, new searches wait behind it, so it gives up soon and tries again.
LOCK_TIMEOUT = "1s"

TABLES = """
CREATE TABLE IF NOT EXISTS {passages} (
    id integer PRIMARY KEY,
    source text NOT NULL,
    heading text NOT NULL,
    body text NOT NULL,
    written date,
    access text NOT NULL
);
CREATE INDEX IF NOT EXISTS {passages_source} ON {passages} (source);
CREATE TABLE IF NOT EXISTS {children} (
    id integer PRIMARY KEY,
    parent integer NOT NULL,
    source text NOT NULL,
    access text NOT NULL,
    model text NOT NULL,
    embedding vector(384) NOT NULL
);
"""

INSERT = """
INSERT INTO {table} (id, source, heading, body, written, access)
VALUES (%s, %s, %s, %s, %s, %s)
"""

INSERT_CHILD = """
INSERT INTO {table} (id, parent, source, access, model, embedding)
VALUES (%s, %s, %s, %s, %s, %s)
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


def stop_if_elsewhere(url: str) -> None:
    """Offline, refuse a database on another computer. PostgreSQL's driver
    connects from C, where offline.py cannot stop it, so the address is
    read here, before the driver gets it."""
    if not is_offline():
        return
    given = conninfo_to_dict(url)
    # What the address leaves out, the driver reads from these two.
    host = given.get("host") or os.environ.get("PGHOST")
    address = given.get("hostaddr") or os.environ.get("PGHOSTADDR")
    for name in (host, address):
        # A path is a socket: a file on this computer.
        if not str(name or "").startswith("/") and not on_this_computer(name):
            raise OfflineError(
                f"--offline needs a database on this computer, and the "
                f"address names {name}"
            )


def database_url() -> str:
    """DATABASE_URL if it is set, or the database on this computer."""
    url = os.environ.get("DATABASE_URL", "").strip() or LOCAL_URL
    stop_if_elsewhere(url)
    return url


def reader_url() -> str:
    """READER_DATABASE_URL if it is set, or DocQA's database with the
    reader role's name and password in place of DocQA's own."""
    url = os.environ.get("READER_DATABASE_URL", "").strip()
    if url:
        stop_if_elsewhere(url)
        return url
    return make_conninfo(
        database_url(), user=READER, password=READER_LOCAL_PASSWORD
    )


def create_tables(connection: psycopg.Connection, suffix: str = LIVE) -> None:
    """Make the tables and their index, unless they exist, with suffix at
    the end of every name, and let the connection send NumPy arrays as
    vectors."""
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    names = {
        "passages": f"passages{suffix}",
        "passages_source": f"passages{suffix}_source",
        "children": f"children{suffix}",
    }
    # A placeholder carries a value, never a table's name: sql.Identifier
    # puts a name into the SQL, quoted as PostgreSQL needs.
    identifiers = {key: sql.Identifier(name) for key, name in names.items()}
    connection.execute(sql.SQL(TABLES).format(**identifiers))
    register_vector(connection)


def save_passages(
    connection: psycopg.Connection,
    passages: list[Passage],
    suffix: str = LIVE,
) -> None:
    """Replace every row of the passages table with these passages,
    numbered from 1 as search numbers them. Until the connection commits,
    other connections still see the old rows."""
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
    table = sql.Identifier(f"passages{suffix}")
    connection.execute(sql.SQL("DELETE FROM {}").format(table))
    with connection.cursor() as cursor:
        cursor.executemany(sql.SQL(INSERT).format(table=table), rows)


def save_children(
    connection: psycopg.Connection,
    vectors: list[list[float]],
    parents: list[int],
    passages: list[Passage],
    suffix: str = LIVE,
    *,
    model: str,
) -> None:
    """Replace every child row: its vector, the embedding model that made
    it, the number of its parent passage, and its parent's file and
    access, numbered from 1 in child order."""
    rows = []
    for number, (vector, parent) in enumerate(
        zip(vectors, parents, strict=True), start=1
    ):
        passage = passages[parent - 1]
        embedding = numpy.asarray(vector, dtype=numpy.float32)
        rows.append(
            (
                number,
                parent,
                passage.source,
                passage.meta.access,
                model,
                embedding,
            )
        )
    table = sql.Identifier(f"children{suffix}")
    connection.execute(sql.SQL("DELETE FROM {}").format(table))
    with connection.cursor() as cursor:
        cursor.executemany(sql.SQL(INSERT_CHILD).format(table=table), rows)


def build_next(
    connection: psycopg.Connection,
    passages: list[Passage],
    vectors: list[list[float]],
    parents: list[int],
    *,
    model: str,
) -> None:
    """Make the next tables from scratch, beside the live ones, and fill
    them; model names the embedding model that made the vectors. Searches
    still read the live tables, so nothing they see changes. Made from
    scratch, the next tables always have today's columns."""
    schema = current_schema(connection)
    for table in INDEXES:
        name = sql.Identifier(schema, f"{table}{NEXT}")
        connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(name))
    create_tables(connection, NEXT)
    save_passages(connection, passages, NEXT)
    save_children(connection, vectors, parents, passages, NEXT, model=model)


def current_schema(connection: psycopg.Connection) -> str:
    """The schema this connection makes its tables in. Every name below is
    taken from it, so a rename never reaches a table of the same name in
    another schema of the search path, as your own tables are while the
    tests run in a schema of their own."""
    row = connection.execute("SELECT current_schema()").fetchone()
    assert row is not None
    return str(row[0])


def exists(connection: psycopg.Connection, name: str) -> bool:
    """Whether the connection's schema has a table of this name."""
    query = """
        SELECT 1 FROM pg_tables
        WHERE schemaname = current_schema() AND tablename = %s
    """
    return connection.execute(query, (name,)).fetchone() is not None


def rename(
    connection: psycopg.Connection,
    schema: str,
    table: str,
    old: str,
    new: str,
) -> None:
    """Rename one of DocQA's tables from one suffix to another, with the
    indexes named after it."""
    alter_table = sql.SQL("ALTER TABLE {} RENAME TO {}")
    connection.execute(
        alter_table.format(
            sql.Identifier(schema, f"{table}{old}"),
            sql.Identifier(f"{table}{new}"),
        )
    )
    alter_index = sql.SQL("ALTER INDEX {} RENAME TO {}")
    for index in INDEXES[table]:
        connection.execute(
            alter_index.format(
                sql.Identifier(schema, f"{table}{old}_{index}"),
                sql.Identifier(f"{table}{new}_{index}"),
            )
        )


def switch_tables(
    connection: psycopg.Connection,
    back: bool = False,
    lock_timeout: str = LOCK_TIMEOUT,
    attempts: int = 5,
) -> None:
    """Put the next tables where searches read, and keep the live ones as
    the previous ones; with back, swap the live and the previous ones.
    Every rename runs in one transaction, so a search sees the old tables
    or the new ones, never one of each and never none. When searches hold
    a table longer than lock_timeout, it rolls back, waits a second and
    tries again; after the last attempt it raises LockNotAvailable."""
    schema = current_schema(connection)
    for attempt in range(1, attempts + 1):
        try:
            with connection.transaction():
                connection.execute(
                    sql.SQL("SET LOCAL lock_timeout = {}").format(
                        sql.Literal(lock_timeout)
                    )
                )
                for table in INDEXES:
                    if back:
                        rename(connection, schema, table, LIVE, "_swap")
                        rename(connection, schema, table, PREVIOUS, LIVE)
                        rename(connection, schema, table, "_swap", PREVIOUS)
                        continue
                    name = sql.Identifier(schema, f"{table}{PREVIOUS}")
                    connection.execute(
                        sql.SQL("DROP TABLE IF EXISTS {}").format(name)
                    )
                    if exists(connection, table):
                        rename(connection, schema, table, LIVE, PREVIOUS)
                    rename(connection, schema, table, NEXT, LIVE)
            return
        except psycopg.errors.LockNotAvailable:
            if attempt == attempts:
                raise
            time.sleep(1)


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


def vectors_model(connection: psycopg.Connection) -> str | None:
    """The embedding model that made the children's vectors, or None when
    the table is empty. A question must be embedded by the same model:
    vectors of two models have the same length but do not compare."""
    row = connection.execute("SELECT min(model) FROM children").fetchone()
    return None if row is None else row[0]


def count_by_source(connection: psycopg.Connection) -> list[tuple[str, int]]:
    """How many passages each source has, by source name."""
    query = """
        SELECT source, count(*) FROM passages
        GROUP BY source
        ORDER BY source
    """
    return connection.execute(query).fetchall()
