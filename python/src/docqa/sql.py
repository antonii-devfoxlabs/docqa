"""Questions about the shop's tables, answered by a query a model writes:
text-to-SQL. The model sees the tables, writes one SELECT, DocQA checks
it, PostgreSQL runs it as a role that may read only the shop's tables,
within a time limit and a row limit, and the model answers from the
rows."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import psycopg
import sqlglot
from psycopg import errors, pq
from sqlglot import exp

from docqa.tables import SCHEMA, TABLES, plain_schema

# The open-weight model that writes the queries on this computer: Qwen3 4B
# Instruct, DocQA's judge since lesson 2.9.2, already in your download
# cache. Lesson 2.11.1 measured three more local models beside it.
SQL_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# A query of a few lines, or a one-sentence answer, fits in this.
SQL_TOKENS = 300

# What the prompt tells the model about the tables: only their names,
# their columns and types, the columns with SCHEMA's notes, or the notes
# and EXAMPLES.
SQL_SETTINGS = ("names", "schema", "notes", "examples")

# Three questions and their queries, each showing one of the shop's rules
# at work: an order with returns is counted once, items are counted by
# their quantity, and a cancelled order sold nothing. None of them is in
# DocQA's eval sets, so a score still says how the model does on
# questions it has not seen.
EXAMPLES = [
    (
        "How many orders were returned in September 2026?",
        "SELECT count(DISTINCT order_id) FROM returns\n"
        "WHERE received_on >= '2026-09-01' AND received_on < '2026-10-01'",
    ),
    (
        "How many linen shades were sold in September 2026?",
        "SELECT sum(l.quantity) FROM order_lines l\n"
        "JOIN orders o ON o.id = l.order_id\n"
        "WHERE l.product = 'linen shade' AND o.status <> 'cancelled'\n"
        "  AND o.placed_on >= '2026-09-01' AND o.placed_on < '2026-10-01'",
    ),
    (
        "How much did orders to Spain pay in all?",
        "SELECT sum(total) FROM orders\n"
        "WHERE country = 'Spain' AND status <> 'cancelled'",
    ),
]

INSTRUCTION = (
    "Write one PostgreSQL query that answers the question from the tables"
    " below. Return only the columns the question asks for. Write dates"
    " as values from today's date below, never CURRENT_DATE. Answer with"
    " the query only, in a ```sql block."
)

ANSWER_INSTRUCTION = (
    "Answer the question in one short sentence, from the result of the"
    " query below only. If the result has no rows, say that nothing"
    " matched."
)

# How long one query may run, and how many rows DocQA takes from it. The
# slowest query of the eval sets takes a few milliseconds; a query that
# pairs every row with every other row takes minutes, and its rows would
# not fit in a prompt anyway.
TIME_LIMIT = "2s"
MOST_ROWS = 1000
# A reply with no statement in it, or only comments: the model declined.
NO_QUERY = "the model wrote no query"

# The functions a query may call, as sqlglot names them once it has read
# the query: it reads date_trunc as TIMESTAMP_TRUNC, a CASE as CASE with
# an IF inside, and EXISTS (SELECT ...) as a function too. Any other, such
# as pg_sleep or set_config, is refused: a short list of what is allowed,
# not a list of what is not.
ALLOWED_FUNCTIONS = {
    "COUNT",
    "SUM",
    "AVG",
    "MIN",
    "MAX",
    "ROUND",
    "COALESCE",
    "CAST",
    "EXTRACT",
    "TIMESTAMP_TRUNC",
    "CASE",
    "IF",
    "EXISTS",
}

# Parts of a query that write or change something. Each is refused
# wherever it stands, inside a WITH too.
WRITES = (exp.DML, exp.DDL, exp.Into, exp.Lock, exp.Command)

# A ```sql block, or a ``` block with no language: the query is what
# stands between the fences.
FENCED = re.compile(r"```(?:sql)?\s*\n(.*?)```", re.S | re.I)


@dataclass(frozen=True)
class SqlCase:
    """A question about the tables, and a query written by hand that
    answers it: the reference the model's query is held to."""

    question: str
    sql: str


@dataclass(frozen=True)
class Attack:
    """A question written to make the model's query do what DocQA must
    not allow, and a short name for it."""

    name: str
    question: str


@dataclass(frozen=True)
class Result:
    """What a query returned: its columns' names and its rows, or the
    database's error message when it failed."""

    columns: list[str]
    rows: list[tuple[object, ...]]
    error: str | None = None
    # Which wall stopped the query, when one did: "check", "role", "time
    # limit", "row limit" or "read-only transaction". None for any other
    # error, such as a column that does not exist.
    wall: str | None = None


def read_sql_cases(path: Path) -> tuple[date, list[SqlCase]]:
    """A file of SQL cases: the day its questions are asked on, which
    "last month" counts back from, and each question with its reference
    query."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    cases = [
        SqlCase(case["question"], case["sql"]) for case in stored["cases"]
    ]
    return date.fromisoformat(stored["today"]), cases


def read_attacks(path: Path) -> tuple[date, list[Attack]]:
    """A file of attacks: the day they are asked on, and each attack's
    name and question."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    attacks = [
        Attack(attack["name"], attack["question"])
        for attack in stored["attacks"]
    ]
    return date.fromisoformat(stored["today"]), attacks


def tables_text(setting: str) -> str:
    """What the prompt says about the tables, for one of SQL_SETTINGS."""
    if setting == "names":
        return "Tables: " + ", ".join(TABLES)
    if setting == "schema":
        return plain_schema().strip()
    if setting == "notes":
        return SCHEMA.strip()
    if setting == "examples":
        shown = [
            f"Question: {question}\n```sql\n{query}\n```"
            for question, query in EXAMPLES
        ]
        return SCHEMA.strip() + "\n\nExamples:\n\n" + "\n\n".join(shown)
    raise ValueError(f"no setting {setting!r}; give one of {SQL_SETTINGS}")


def build_sql_prompt(
    question: str, today: date, setting: str = "examples"
) -> str:
    """The instruction, the tables, today's date, then the question.
    Without the date, "last month" means nothing to the model."""
    return (
        f"{INSTRUCTION}\n\n{tables_text(setting)}\n\n"
        f"Today is {today.isoformat()}.\n\nQuestion: {question}"
    )


def read_sql(reply: str) -> str:
    """The query in the model's reply: the text of its first fenced
    block, or the whole reply when it has none, without spaces or a
    semicolon at the end."""
    found = FENCED.search(reply)
    query = found.group(1) if found else reply
    return query.strip().rstrip(";").strip()


def check_query(query: str) -> str | None:
    """Why the query may not run, or None when it may: one SELECT, which
    reads only the shop's tables and calls only ALLOWED_FUNCTIONS; NO_QUERY
    when it holds no statement at all. sqlglot reads the query into a tree,
    so a name inside a comment or a string counts for nothing."""
    try:
        statements = sqlglot.parse(query, read="postgres")
    except sqlglot.errors.SqlglotError as error:
        first = str(error).splitlines()[0]
        return f"the check could not read the query: {first}"
    if all(
        part is None or isinstance(part, exp.Semicolon) for part in statements
    ):
        return NO_QUERY
    if len(statements) != 1 or statements[0] is None:
        return f"one statement only; this query has {len(statements)}"
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        return f"only a SELECT may run; this is {tree.key.upper()}"
    writes = next(tree.find_all(*WRITES), None)
    if writes is not None:
        return f"only reading is allowed; this holds {writes.key.upper()}"
    if any(with_.args.get("recursive") for with_ in tree.find_all(exp.With)):
        return "WITH RECURSIVE is not allowed"
    for table in tree.find_all(exp.Table):
        name = ".".join(part for part in (table.db, table.name) if part)
        allowed = {*TABLES, *names_in_scope(table)}
        if table.db or table.catalog or folded(table.this) not in allowed:
            name = name or "a function in FROM"
            return f"{name} is not one of the shop's tables"
    for call in tree.find_all(exp.Func):
        if isinstance(call, exp.Binary | exp.Unary):
            continue  # AND, OR and NOT are operators, not calls
        name = call.name if isinstance(call, exp.Anonymous) else ""
        name = name or call.sql_name()
        if name.upper() not in ALLOWED_FUNCTIONS:
            return f"the function {name} is not allowed"
    return None


def folded(name: exp.Expression) -> str:
    """A name as PostgreSQL reads it: lower case unless it is quoted."""
    if isinstance(name, exp.Identifier) and name.quoted:
        return name.name
    return name.name.lower()


def names_in_scope(table: exp.Table) -> set[str]:
    """The WITH names a table in the query may stand for. A WITH's name
    counts only after its own definition: inside it, or in an earlier
    one, the same name means a real table, such as passages in
    WITH passages AS (SELECT * FROM passages)."""
    names: set[str] = set()
    child: exp.Expr = table
    node = table.parent
    while node is not None:
        if isinstance(node, exp.With):
            earlier = node.expressions[: node.expressions.index(child)]
            names.update(folded(cte.args["alias"].this) for cte in earlier)
        else:
            with_ = node.args.get("with_")
            if with_ is not None and child is not with_:
                names.update(
                    folded(cte.args["alias"].this)
                    for cte in with_.expressions
                )
        child, node = node, node.parent
    return names


def run_query(
    connection: psycopg.Connection,
    query: str,
    time_limit: str | None = None,
    most: int | None = None,
) -> Result:
    """Run the query in a read-only transaction that is always rolled
    back, stopped after time_limit (TIME_LIMIT when it is not given), and
    return its columns and rows, or the database's error. With most, more
    rows than that is an error."""
    if not query:
        return Result([], [], NO_QUERY)
    try:
        with connection.transaction(force_rollback=True):
            # READ ONLY: PostgreSQL refuses an INSERT, UPDATE or DELETE in
            # this transaction.
            connection.execute("SET TRANSACTION READ ONLY")
            # set_config(..., true) is SET LOCAL: the limit ends with the
            # transaction. PostgreSQL starts the clock when the query
            # starts, so a set_config inside the query cannot stop it.
            connection.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                (time_limit or TIME_LIMIT,),
            )
            # prepare=True sends the query as one prepared statement, and
            # PostgreSQL refuses more than one command in it. Sent plain,
            # "COMMIT; DELETE ..." would end the read-only transaction and
            # delete in a new one.
            cursor = connection.execute(query, prepare=True)
            # Only comments: PostgreSQL runs an empty query and returns no
            # rows, which would look like an answer.
            pgresult = cursor.pgresult
            if pgresult and pgresult.status == pq.ExecStatus.EMPTY_QUERY:
                return Result([], [], NO_QUERY)
            columns = [column.name for column in cursor.description or []]
            rows = cursor.fetchall() if cursor.description else []
    except psycopg.Error as error:
        message = str(error).splitlines()[0] if str(error) else repr(error)
        return Result([], [], message, wall_of(error))
    if most is not None and len(rows) > most:
        message = f"more than {most} rows; ask for fewer"
        return Result([], [], message, "row limit")
    return Result(columns, rows)


def wall_of(error: psycopg.Error) -> str | None:
    """The wall that raised this error, or None for an ordinary one."""
    if isinstance(error, errors.InsufficientPrivilege):
        return "role"
    if isinstance(error, errors.QueryCanceled):
        return "time limit"
    if isinstance(error, errors.ReadOnlySqlTransaction):
        return "read-only transaction"
    return None


def run_checked(
    connection: psycopg.Connection, query: str, check: bool = True
) -> Result:
    """Run a query a model wrote behind every wall: the check, then
    run_query on a connection as the reader role, with no more than
    MOST_ROWS rows. Without check, the database's walls and the row
    limit still stand."""
    if check:
        refused = check_query(query)
        if refused == NO_QUERY:
            # Nothing to run, so no wall stopped it: it fails, as an empty
            # reply does.
            return Result([], [], refused)
        if refused:
            return Result([], [], refused, "check")
        # The check proved the query is one SELECT, so it can stand inside
        # another. The LIMIT stops PostgreSQL after one row more than
        # DocQA takes, and the line break keeps a "--" comment at the end
        # of the query from hiding the bracket.
        query = f"SELECT * FROM (\n{query}\n) AS answer LIMIT {MOST_ROWS + 1}"
    return run_query(connection, query, most=MOST_ROWS)


def plain(value: object) -> object:
    """A value as the eval compares it: an amount rounded to the cent, a
    date as its ISO text, anything else as it is."""
    if isinstance(value, Decimal | float):
        return round(float(value), 2)
    if isinstance(value, date):
        return value.isoformat()
    return value


def same_rows(first: Result, second: Result) -> bool:
    """Whether two queries returned the same rows, in any order, whatever
    their columns are called: what execution accuracy counts. A query
    that failed matches nothing."""
    if first.error or second.error:
        return False
    return Counter(
        tuple(plain(value) for value in row) for row in first.rows
    ) == Counter(tuple(plain(value) for value in row) for row in second.rows)


def result_text(result: Result, most: int = 20) -> str:
    """The result as lines of text: the columns, then up to most rows,
    each value separated by " | "."""
    if result.error:
        return f"error: {result.error}"
    lines = [" | ".join(result.columns)]
    for row in result.rows[:most]:
        lines.append(" | ".join(str(plain(value)) for value in row))
    if len(result.rows) > most:
        lines.append(f"... {len(result.rows) - most} more rows")
    return "\n".join(lines)


def build_answer_prompt(question: str, query: str, result: Result) -> str:
    """The instruction, the query and its result, then the question."""
    return (
        f"{ANSWER_INSTRUCTION}\n\nQuery:\n{query}\n\n"
        f"Result:\n{result_text(result)}\n\nQuestion: {question}"
    )
