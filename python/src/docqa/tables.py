"""The shop's orders, order lines and returns as tables in PostgreSQL, for
questions that ask for a count or a total, not for a passage, and the
links between the things the documents name, so a query can follow
them."""

from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

# The tables, with a note on each column the names alone do not explain.
# docqa tables runs this SQL, and docqa sql shows it to the model: the
# notes are written for both. A line's "--" starts a comment, which
# PostgreSQL skips.
SCHEMA = """
CREATE TABLE orders (
    id integer PRIMARY KEY,
    placed_on date NOT NULL,
    country text NOT NULL,  -- where it was sent, such as 'Portugal'
    -- 'delivered', 'on its way' or 'cancelled': a cancelled order sold
    -- nothing
    status text NOT NULL,
    delivery numeric(5, 2) NOT NULL,  -- delivery charge, in euros
    total numeric(7, 2) NOT NULL  -- items plus delivery, in euros
);
CREATE TABLE order_lines (
    order_id integer NOT NULL REFERENCES orders (id),
    -- 'mug', 'mug, gold rim', 'Harbour Small', 'Harbour Large',
    -- 'linen shade' or 'paper shade'
    product text NOT NULL,
    quantity integer NOT NULL,  -- how many: sum it to count items
    price numeric(6, 2) NOT NULL  -- the price of one, in euros
);
-- One row per product sent back: one order can have several rows.
CREATE TABLE returns (
    id integer PRIMARY KEY,
    order_id integer NOT NULL REFERENCES orders (id),
    product text NOT NULL,  -- as in order_lines
    quantity integer NOT NULL,  -- how many: sum it to count items
    received_on date NOT NULL,  -- the day the return reached the shop
    reason text NOT NULL,  -- 'broken', 'unwanted' or 'wrong item'
    refund numeric(7, 2) NOT NULL  -- in euros
);
-- Links the documents state between two things, checked by a person: one
-- row per link, the edges of a small knowledge graph. Every link today is
-- 'made by', from a product to its maker. A product no document names a
-- maker for has no row.
CREATE TABLE links (
    subject text NOT NULL,  -- a product, as in order_lines
    relation text NOT NULL,  -- 'made by'
    -- the maker: 'the workshop in Portugal' or 'Kilnworth Ceramics'
    object text NOT NULL,
    source text NOT NULL  -- the document that states the link
);
"""

# The tables in the order they are filled: a row may point only at an
# order that is already there.
TABLES = ["orders", "order_lines", "returns", "links"]


def plain_schema(schema: str = SCHEMA) -> str:
    """The schema without its notes: every comment and every line left
    empty by one taken away."""
    lines = []
    for line in schema.splitlines():
        code = line.split("--")[0].rstrip()
        if code or not line.strip():
            lines.append(code)
    return "\n".join(lines)


def load_tables(
    connection: psycopg.Connection, folder: Path, reader: str | None = None
) -> list[int]:
    """Make the tables again from SCHEMA and fill each from its CSV file in
    folder, in one transaction: other connections see the old tables until
    it commits. With reader, a connection string, let its role read the
    tables. Return how many rows each table got."""
    # Only the connection's own schema, the first on its search path: a
    # bare DROP TABLE would find a table of that name further down the
    # path, such as yours in public while the tests run. A name goes into
    # the SQL through sql.Identifier, never pasted in: the rule from "Just
    # enough SQL" holds for names too.
    row = connection.execute("SELECT current_schema()").fetchone()
    schema = row[0] if row else "public"
    names = sql.SQL(", ").join(
        sql.Identifier(schema, table) for table in TABLES
    )
    connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(names))
    connection.execute(SCHEMA)
    counts = []
    with connection.cursor() as cursor:
        for table in TABLES:
            path = folder / f"{table}.csv"
            # COPY reads the whole file in one statement: the first line
            # holds the column names, every other line is a row.
            command = sql.SQL(
                "COPY {} FROM STDIN WITH (FORMAT csv, HEADER true)"
            ).format(sql.Identifier(table))
            with cursor.copy(command) as copy:
                copy.write(path.read_bytes())
            counts.append(cursor.rowcount)
    if reader:
        allow_reader(connection, schema, reader)
    connection.commit()
    return counts


def allow_reader(
    connection: psycopg.Connection, schema: str, reader: str
) -> None:
    """Make the reader's role if it is missing, and let it read the
    shop's tables in schema: SELECT on these four, and nothing on any
    other table, the passages and their vectors included. A table made
    again has no grants, so every load gives them again."""
    login = conninfo_to_dict(reader)
    role = sql.Identifier(str(login["user"]))
    found = connection.execute(
        "SELECT 1 FROM pg_roles WHERE rolname = %s", (login["user"],)
    ).fetchone()
    if found is None:
        connection.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                role, sql.Literal(str(login.get("password", "")))
            )
        )
    connection.execute(
        sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
            sql.Identifier(schema), role
        )
    )
    tables = sql.SQL(", ").join(
        sql.Identifier(schema, table) for table in TABLES
    )
    connection.execute(
        sql.SQL("GRANT SELECT ON {} TO {}").format(tables, role)
    )
