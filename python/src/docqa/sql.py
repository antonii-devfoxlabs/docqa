"""Questions about the shop's tables, answered by a query a model writes:
text-to-SQL. The model sees the tables, writes one SELECT, PostgreSQL runs
it, and the model answers from the rows."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import psycopg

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
class Result:
    """What a query returned: its columns' names and its rows, or the
    database's error message when it failed."""

    columns: list[str]
    rows: list[tuple[object, ...]]
    error: str | None = None


def read_sql_cases(path: Path) -> tuple[date, list[SqlCase]]:
    """A file of SQL cases: the day its questions are asked on, which
    "last month" counts back from, and each question with its reference
    query."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    cases = [
        SqlCase(case["question"], case["sql"]) for case in stored["cases"]
    ]
    return date.fromisoformat(stored["today"]), cases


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


def run_query(connection: psycopg.Connection, query: str) -> Result:
    """Run the query in a read-only transaction that is always rolled
    back, and return its columns and rows, or the database's error."""
    if not query:
        return Result([], [], "the model wrote no query")
    try:
        # READ ONLY: PostgreSQL refuses an INSERT, UPDATE or DELETE in
        # this transaction. It is the first wall, not a safe one: lesson
        # 2.11.2 shows what gets past it.
        with connection.transaction(force_rollback=True):
            connection.execute("SET TRANSACTION READ ONLY")
            # prepare=True sends the query as one prepared statement, and
            # PostgreSQL refuses more than one command in it. Sent plain,
            # "COMMIT; DELETE ..." would end the read-only transaction and
            # delete in a new one.
            cursor = connection.execute(query, prepare=True)
            columns = [column.name for column in cursor.description or []]
            rows = cursor.fetchall() if cursor.description else []
    except psycopg.Error as error:
        message = str(error).splitlines()[0] if str(error) else repr(error)
        return Result([], [], message)
    return Result(columns, rows)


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
