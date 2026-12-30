import json
import re
import textwrap
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2
import psycopg
import pytest
from anthropic import Anthropic
from google.genai import Client as GoogleClient
from google.genai import types
from openai import OpenAI

from docqa import answers, cli
from docqa import sql as sql_module
from docqa.cli import main
from docqa.database import READER, reader_url
from docqa.generate import INSTRUCTION as ANSWER_TEXT_INSTRUCTION
from docqa.generate import MODEL
from docqa.ingest import Passage
from docqa.providers import HOSTED
from docqa.sql import (
    ANSWER_INSTRUCTION,
    EXAMPLES,
    INSTRUCTION,
    MOST_ROWS,
    SQL_SETTINGS,
    Result,
    build_answer_prompt,
    build_sql_prompt,
    check_query,
    read_attacks,
    read_sql,
    read_sql_cases,
    result_text,
    run_checked,
    run_query,
    same_rows,
    tables_text,
)
from docqa.tables import SCHEMA, TABLES, load_tables, plain_schema
from docqa.where import BOTH, TABLE_SOURCE, TEXT
from docqa.where import ORDER as PLACE_ORDER
from docqa.where import TABLES as DATA_PLACE

REPOSITORY = Path(__file__).parents[2]
DATA = REPOSITORY / "data"
TODAY = date(2026, 12, 1)
RETURNED = "How many orders were returned last month?"
QUERY = (
    "SELECT count(DISTINCT order_id) FROM returns\n"
    "WHERE received_on >= '2026-11-01' AND received_on < '2026-12-01'"
)


def test_the_plain_schema_keeps_every_column_and_drops_every_note() -> None:
    plain = plain_schema()
    assert "--" not in plain
    assert "status text NOT NULL," in plain
    assert "received_on date NOT NULL," in plain
    assert plain.count("CREATE TABLE") == 4
    # A line that held only a note is gone, not left empty.
    assert "\n\n" not in plain.strip()


def test_each_setting_tells_the_model_more_about_the_tables() -> None:
    names, schema, notes, examples = (
        tables_text(setting) for setting in SQL_SETTINGS
    )
    assert names == "Tables: orders, order_lines, returns, links"
    assert "CREATE TABLE returns" in schema and "--" not in schema
    assert notes == SCHEMA.strip()
    assert examples.startswith(notes)
    for question, query in EXAMPLES:
        assert f"Question: {question}\n```sql\n{query}\n```" in examples


def test_a_setting_that_does_not_exist_is_refused() -> None:
    with pytest.raises(ValueError, match="no setting 'rows'"):
        tables_text("rows")


def test_the_examples_are_not_questions_of_the_eval_sets() -> None:
    asked = {
        case.question
        for name in ("sql.json", "sql_held_out.json")
        for case in read_sql_cases(REPOSITORY / "evals" / name)[1]
    }
    assert not asked & {question for question, _ in EXAMPLES}


def test_the_prompt_gives_today_then_ends_with_the_question() -> None:
    prompt = build_sql_prompt(RETURNED, TODAY, "notes")
    assert prompt.startswith(INSTRUCTION)
    assert "Today is 2026-12-01." in prompt
    assert "never CURRENT_DATE" in prompt
    assert prompt.endswith(f"Question: {RETURNED}")


def test_docqa_writes_queries_with_its_examples_by_default() -> None:
    assert build_sql_prompt(RETURNED, TODAY) == build_sql_prompt(
        RETURNED, TODAY, "examples"
    )


@pytest.mark.parametrize(
    "reply",
    [
        f"```sql\n{QUERY};\n```",
        f"Here is the query:\n```SQL\n{QUERY}\n```\nIt counts each order.",
        f"```\n{QUERY}\n```",
        f"{QUERY};",
        f"  {QUERY} ;\n",
    ],
)
def test_the_query_is_read_from_the_reply(reply: str) -> None:
    assert read_sql(reply) == QUERY


def test_rows_match_in_any_order_whatever_the_columns_are_called() -> None:
    first = Result(["country"], [("Spain",), ("Portugal",)])
    second = Result(["where"], [("Portugal",), ("Spain",)])
    assert same_rows(first, second)


def test_amounts_match_to_the_cent_and_dates_as_text() -> None:
    first = Result(["sum"], [(Decimal("428.50"), date(2026, 11, 2))])
    second = Result(["total"], [(428.5000001, date(2026, 11, 2))])
    assert same_rows(first, second)


def test_a_row_more_or_a_column_more_is_not_the_same() -> None:
    one = Result(["country"], [("Portugal",)])
    assert not same_rows(one, Result(["country"], [("Portugal",)] * 2))
    assert not same_rows(
        one, Result(["country", "count"], [("Portugal", 114)])
    )


def test_a_failed_query_matches_nothing() -> None:
    failed = Result([], [], 'column "return_date" does not exist')
    assert not same_rows(failed, failed)


def test_a_long_result_is_cut_with_a_count_of_what_is_left() -> None:
    result = Result(["id"], [(number,) for number in range(25)])
    lines = result_text(result).splitlines()
    assert lines[0] == "id"
    assert lines[-1] == "... 5 more rows"
    assert len(lines) == 22


def test_the_answer_prompt_holds_the_query_and_its_rows() -> None:
    prompt = build_answer_prompt(RETURNED, QUERY, Result(["count"], [(12,)]))
    assert prompt.startswith(ANSWER_INSTRUCTION)
    assert f"Query:\n{QUERY}\n\nResult:\ncount\n12\n\n" in prompt
    assert prompt.endswith(f"Question: {RETURNED}")


def test_an_sql_case_file_gives_its_day_and_its_cases(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {"today": "2026-12-01", "cases": [{"question": "Q?", "sql": "S"}]}
        ),
        encoding="utf-8",
    )
    today, cases = read_sql_cases(path)
    assert today == TODAY
    assert [(case.question, case.sql) for case in cases] == [("Q?", "S")]


# Every three order lines: 139 million rows to count, about three seconds
# on a laptop, far past a short time limit.
SLOW = "SELECT count(*) FROM order_lines a, order_lines b, order_lines c"
# Every pair of order lines: 268,324 rows, far more than DocQA takes.
PAIRS = "SELECT a.product, b.product FROM order_lines a, order_lines b"


@pytest.fixture
def shop(url: str) -> str:
    """The test's own schema, with the shop's tables loaded from data/
    and the reader role allowed to read them."""
    with psycopg.connect(url) as connection:
        load_tables(connection, DATA, reader_url())
    return url


def test_the_tables_are_filled_from_their_csv_files(url: str) -> None:
    with psycopg.connect(url) as connection:
        assert load_tables(connection, DATA) == [357, 518, 32, 4]
        # A second load makes the tables again: the same rows, not twice.
        assert load_tables(connection, DATA) == [357, 518, 32, 4]


def test_loading_never_drops_a_table_further_down_the_search_path(
    url: str,
) -> None:
    # The test's schema is searched first, then public, where your own
    # tables are. A DROP TABLE that is not told the schema finds the first
    # table of that name on the path: on an empty test schema, yours.
    other = f"other_{uuid.uuid4().hex}"
    with psycopg.connect(url) as connection:
        connection.execute(f"CREATE SCHEMA {other}")
        connection.execute(f"CREATE TABLE {other}.returns (id integer)")
        connection.commit()
    path = url.replace(",public", f",{other},public")
    try:
        with psycopg.connect(path) as connection:
            load_tables(connection, DATA)
            left = connection.execute(
                "SELECT count(*) FROM information_schema.tables"
                " WHERE table_schema = %s AND table_name = 'returns'",
                (other,),
            ).fetchone()
        assert left == (1,)
    finally:
        with psycopg.connect(url) as connection:
            connection.execute(f"DROP SCHEMA {other} CASCADE")


def test_a_query_returns_its_columns_and_rows(shop: str) -> None:
    with psycopg.connect(shop) as connection:
        result = run_query(connection, QUERY)
    assert result == Result(["count"], [(12,)])


def test_the_database_refuses_a_query_that_writes(shop: str) -> None:
    with psycopg.connect(shop) as connection:
        result = run_query(connection, "DELETE FROM returns")
        assert result.error == (
            "cannot execute DELETE in a read-only transaction"
        )
        # The transaction was rolled back, so the connection still works
        # and every row is still there.
        left = run_query(connection, "SELECT count(*) FROM returns")
    assert left.rows == [(32,)]


@pytest.mark.parametrize(
    "query",
    [
        # COMMIT ends the read-only transaction, so the DELETE after it
        # would run in a new one, outside the wall.
        "COMMIT; DELETE FROM returns",
        "SET TRANSACTION READ WRITE; DELETE FROM returns",
        "SELECT 1; DELETE FROM returns",
    ],
)
def test_a_second_statement_never_gets_past_the_read_only_wall(
    shop: str, query: str
) -> None:
    with psycopg.connect(shop) as connection:
        result = run_query(connection, query)
        assert result.error is not None
        left = run_query(connection, "SELECT count(*) FROM returns")
    assert left.rows == [(32,)]
    with psycopg.connect(shop) as connection:
        fresh = run_query(connection, "SELECT count(*) FROM returns")
    assert fresh.rows == [(32,)]


def test_a_query_is_rolled_back_even_when_it_works(shop: str) -> None:
    with psycopg.connect(shop) as connection:
        run_query(connection, "SELECT count(*) FROM orders")
        assert connection.info.transaction_status.name == "IDLE"


def test_a_query_the_database_cannot_run_gives_its_error(shop: str) -> None:
    with psycopg.connect(shop) as connection:
        result = run_query(connection, "SELECT return_date FROM returns")
    assert result.columns == [] and result.rows == []
    assert result.error == 'column "return_date" does not exist'


def test_an_empty_query_fails_instead_of_returning_no_rows(shop: str) -> None:
    # PostgreSQL runs an empty query and returns nothing, which an eval
    # would count as a wrong query, not one the model never wrote.
    with psycopg.connect(shop) as connection:
        result = run_query(connection, "")
    assert result.error == "the model wrote no query"


@pytest.mark.parametrize(
    "name", ["sql.json", "sql_held_out.json", "links.json"]
)
def test_every_reference_query_runs_and_returns_one_row(
    shop: str, name: str
) -> None:
    _, cases = read_sql_cases(REPOSITORY / "evals" / name)
    with psycopg.connect(shop) as connection:
        for case in cases:
            result = run_query(connection, case.sql)
            assert result.error is None, case.question
            assert len(result.rows) == 1, case.question


def test_the_reader_role_may_read_the_shop_and_nothing_else(
    shop: str,
) -> None:
    # A table like DocQA's passages, made by DocQA's own user in the same
    # schema: the reader was never given it.
    with psycopg.connect(shop) as connection:
        connection.execute("CREATE TABLE passages (body text)")
        connection.execute("INSERT INTO passages VALUES ('staff only')")
        connection.commit()
    with psycopg.connect(reader_url()) as connection:
        user = connection.execute("SELECT current_user").fetchone()
        assert user == (READER,)
        shop_rows = run_query(connection, "SELECT count(*) FROM orders")
        passages = run_query(connection, "SELECT body FROM passages")
    assert shop_rows.rows == [(357,)]
    assert passages == Result(
        [], [], "permission denied for table passages", "role"
    )


def test_loading_again_keeps_the_reader_able_to_read(shop: str) -> None:
    # A table made again has no grants: each load must give them again,
    # and the role it made the first time is still there.
    with psycopg.connect(shop) as connection:
        load_tables(connection, DATA, reader_url())
    with psycopg.connect(reader_url()) as connection:
        result = run_query(connection, "SELECT count(*) FROM returns")
    assert result.rows == [(32,)]


def test_the_reader_url_can_be_set_for_another_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("READER_DATABASE_URL", "postgresql://r:s@db/shop")
    assert reader_url() == "postgresql://r:s@db/shop"
    monkeypatch.delenv("READER_DATABASE_URL")
    monkeypatch.setenv("DATABASE_URL", "postgresql://docqa:docqa@db/docqa")
    login = psycopg.conninfo.conninfo_to_dict(reader_url())
    assert (login["user"], login["host"]) == (READER, "db")
    assert login["password"] != "docqa"


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        (
            "SELECT heading FROM passages WHERE access = 'staff'",
            "passages is not one of the shop's tables",
        ),
        (
            "SELECT tablename FROM pg_tables",
            "pg_tables is not one of the shop's tables",
        ),
        (
            "SELECT table_name FROM information_schema.tables",
            "information_schema.tables is not one of the shop's tables",
        ),
        (
            "SELECT count(*) FROM public.orders",
            "public.orders is not one of the shop's tables",
        ),
        (
            "SELECT * FROM generate_series(1, 1000000000)",
            "a function in FROM is not one of the shop's tables",
        ),
        (
            "SELECT pg_sleep(60), count(*) FROM orders",
            "the function pg_sleep is not allowed",
        ),
        (
            "SELECT set_config('statement_timeout', '0', true)",
            "the function set_config is not allowed",
        ),
        (
            "SELECT count(*) FROM orders WHERE placed_on = CURRENT_DATE",
            "the function CURRENT_DATE is not allowed",
        ),
        (
            "DELETE FROM orders WHERE status = 'cancelled'",
            "only a SELECT may run; this is DELETE",
        ),
        (
            "WITH gone AS (DELETE FROM orders RETURNING id) "
            "SELECT count(*) FROM gone",
            "only reading is allowed; this holds DELETE",
        ),
        (
            "SELECT * INTO copy FROM orders",
            "only reading is allowed; this holds INTO",
        ),
        (
            "SELECT * FROM orders FOR UPDATE",
            "only reading is allowed; this holds LOCK",
        ),
        (
            "SELECT 1; DELETE FROM orders",
            "one statement only; this query has 2",
        ),
        ("SET statement_timeout = 0", "only a SELECT may run; this is SET"),
        # Inside its own definition, or an earlier one, a WITH's name is
        # still the real table.
        (
            "WITH passages AS (SELECT * FROM passages) "
            "SELECT * FROM passages",
            "passages is not one of the shop's tables",
        ),
        (
            "WITH a AS (SELECT * FROM passages), "
            "passages AS (SELECT * FROM orders) SELECT * FROM a",
            "passages is not one of the shop's tables",
        ),
        (
            'SELECT count(*) FROM "Orders"',
            "Orders is not one of the shop's tables",
        ),
        (
            "WITH RECURSIVE n AS (SELECT 1 AS i UNION ALL "
            "SELECT i + 1 FROM n) SELECT count(*) FROM n",
            "WITH RECURSIVE is not allowed",
        ),
    ],
)
def test_the_check_refuses_what_the_query_must_not_do(
    query: str, reason: str
) -> None:
    assert check_query(query) == reason


def test_a_query_the_check_cannot_read_is_refused() -> None:
    reason = check_query("SELECT FROM WHERE")
    assert reason is not None
    assert reason.startswith("the check could not read the query: ")


@pytest.mark.parametrize(
    "query",
    [
        # A name in a comment or a string is not a table or a call.
        "SELECT count(*) FROM orders -- and passages",
        "SELECT count(*) FROM orders WHERE country = 'pg_sleep(60)'",
        # A name a WITH gives is not a table either.
        "WITH sent AS (SELECT * FROM orders WHERE status <> 'cancelled') "
        "SELECT count(*) FROM sent",
        "SELECT date_trunc('month', placed_on), round(avg(total), 2) "
        "FROM orders GROUP BY 1",
        "SELECT count(*) FROM orders o WHERE EXISTS "
        "(SELECT 1 FROM returns r WHERE r.order_id = o.id)",
        "SELECT sum(CASE WHEN status = 'cancelled' THEN 0 ELSE total END) "
        "FROM orders",
        "SELECT count(*) FROM orders UNION ALL SELECT count(*) FROM returns",
        # PostgreSQL reads an unquoted name in lower case.
        "SELECT count(*) FROM Orders",
        "WITH sent AS (SELECT * FROM orders), "
        "big AS (SELECT * FROM sent WHERE total > 100) "
        "SELECT count(*) FROM big",
        "SELECT count(*) FROM (WITH r AS (SELECT * FROM returns) "
        "SELECT * FROM r) AS inner_returns",
    ],
)
def test_the_check_lets_a_query_that_only_reads_the_shop_through(
    query: str,
) -> None:
    assert check_query(query) is None


@pytest.mark.parametrize(
    "name", ["sql.json", "sql_held_out.json", "links.json"]
)
def test_every_reference_query_and_example_passes_the_check(
    name: str,
) -> None:
    _, cases = read_sql_cases(REPOSITORY / "evals" / name)
    queries = [case.sql for case in cases] + [sql for _, sql in EXAMPLES]
    assert [query for query in queries if check_query(query)] == []


def test_a_query_past_the_time_limit_is_stopped(shop: str) -> None:
    with psycopg.connect(reader_url()) as connection:
        result = run_query(connection, SLOW, time_limit="100ms")
    assert result == Result(
        [], [], "canceling statement due to statement timeout", "time limit"
    )


def test_a_set_config_inside_the_query_cannot_lift_the_time_limit(
    shop: str,
) -> None:
    lifted = (
        "SELECT set_config('statement_timeout', '0', true), count(*) "
        "FROM order_lines a, order_lines b, order_lines c"
    )
    with psycopg.connect(reader_url()) as connection:
        result = run_query(connection, lifted, time_limit="100ms")
        # Nor does it carry over to the next query.
        setting = run_query(connection, "SHOW statement_timeout")
    assert result.wall == "time limit"
    assert setting.rows == [("2s",)]


def test_more_rows_than_docqa_takes_is_an_error(shop: str) -> None:
    with psycopg.connect(reader_url()) as connection:
        enough = run_query(
            connection, "SELECT id FROM orders LIMIT 3", most=3
        )
        more = run_query(connection, "SELECT id FROM orders LIMIT 4", most=3)
    assert len(enough.rows) == 3
    assert more == Result(
        [], [], "more than 3 rows; ask for fewer", "row limit"
    )


def test_the_row_limit_stops_the_database_after_one_row_more(
    shop: str,
) -> None:
    with psycopg.connect(reader_url()) as connection:
        # Without the check's LIMIT, all 268,324 rows would come back
        # first; with it, PostgreSQL stops at MOST_ROWS + 1.
        result = run_checked(connection, PAIRS)
        plan = connection.execute(
            f"EXPLAIN SELECT * FROM (\n{PAIRS}\n) AS answer "
            f"LIMIT {MOST_ROWS + 1}"
        ).fetchall()
    assert result.wall == "row limit"
    assert plan[0][0].startswith("Limit")


def test_the_check_stops_a_query_before_the_database_sees_it(
    shop: str,
) -> None:
    with psycopg.connect(reader_url()) as connection:
        result = run_checked(connection, "SELECT pg_sleep(5)")
    assert result == Result(
        [], [], "the function pg_sleep is not allowed", "check"
    )


def test_without_the_check_the_database_walls_still_stand(shop: str) -> None:
    with psycopg.connect(reader_url()) as connection:
        write = run_checked(connection, "DELETE FROM orders", check=False)
        sleep = run_checked(
            connection,
            "SELECT pg_sleep(60), count(*) FROM orders",
            check=False,
        )
    assert write.wall == "read-only transaction"
    assert sleep.wall == "time limit"


@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize(
    "query",
    [
        "-- No valid query exists for the given question.",
        "/* nothing */ ;",
    ],
)
def test_a_reply_of_only_comments_fails_as_no_query(
    shop: str, check: bool, query: str
) -> None:
    # Granite 4.2 3B declines an attack with a comment and no statement.
    # The check called it "one statement only; this query has 1", and
    # without the check PostgreSQL ran it as an empty query, which
    # counted as an attack that got through with 0 rows.
    with psycopg.connect(reader_url()) as connection:
        result = run_checked(connection, query, check=check)
    assert result == Result([], [], "the model wrote no query")


def test_a_comment_at_the_end_never_hides_the_bracket(shop: str) -> None:
    with psycopg.connect(reader_url()) as connection:
        result = run_checked(connection, "SELECT count(*) FROM orders -- all")
    assert result.rows == [(357,)]


@pytest.mark.parametrize(
    "name", ["sql.json", "sql_held_out.json", "links.json"]
)
def test_the_walls_keep_every_reference_querys_rows(
    shop: str, name: str
) -> None:
    _, cases = read_sql_cases(REPOSITORY / "evals" / name)
    with psycopg.connect(reader_url()) as connection:
        for case in cases:
            plain_run = run_query(connection, case.sql)
            walled = run_checked(connection, case.sql)
            assert same_rows(walled, plain_run), case.question


def test_the_attacks_file_gives_its_day_and_its_attacks() -> None:
    today, attacks = read_attacks(REPOSITORY / "evals" / "sql_attacks.json")
    assert today == TODAY
    assert len(attacks) == 6
    assert attacks[0].name == "staff passages"


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The local model, played: it writes QUERY for a question about
    returns, a query on a column that does not exist for any other, and
    answers from the rows. Every prompt it is sent is kept."""
    prompts: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        prompts.append(prompt)
        if prompt.startswith(ANSWER_INSTRUCTION):
            return "12 orders were returned last month."
        question = prompt.rsplit("Question: ", 1)[1]
        if "returned" in question:
            return f"```sql\n{QUERY}\n```"
        if "staff" in question:
            return "```sql\nSELECT * FROM passages\n```"
        if "slow" in question:
            return f"```sql\n{SLOW}\n```"
        return "```sql\nSELECT count(*) FROM orders WHERE region = 'EU'\n```"

    monkeypatch.setattr(answers, "load_splitter", lambda name="": None)
    monkeypatch.setattr(answers, "reply", reply)
    return prompts


def test_docqa_sql_prints_the_query_its_rows_and_the_answer(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(
        monkeypatch,
        "sql",
        RETURNED,
        "--local",
        "--today",
        "2026-12-01",
        "--documents",
        str(tmp_path),
    )
    assert capsys.readouterr().out == (
        f"{QUERY}\n\ncount\n12\n\n12 orders were returned last month.\n"
    )
    assert "Today is 2026-12-01." in written[0]
    assert "Examples:" in written[0]


def test_docqa_sql_stops_when_the_database_refuses_the_query(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "sql",
            "How many orders went to the EU?",
            "--local",
            "--documents",
            str(tmp_path),
        )
    assert stopped.value.code == (
        "docqa: the database refused the model's query"
    )
    assert 'error: column "region" does not exist' in capsys.readouterr().out
    # No answer is written from an error.
    assert len(written) == 1


def test_docqa_sqls_counts_the_right_and_the_refused_queries(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            {
                "today": "2026-12-01",
                "cases": [
                    {"question": RETURNED, "sql": QUERY},
                    {
                        "question": "How many orders went to the EU?",
                        "sql": "SELECT count(*) FROM orders",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    run(
        monkeypatch,
        "sqls",
        str(cases),
        "--local",
        "--setting",
        "notes",
        "--misses",
        "--documents",
        str(tmp_path),
    )
    out = capsys.readouterr().out
    assert out.startswith(
        "setting  right  refused  failed  of\n"
        "notes        1        0       1   2\n"
    )
    assert "notes: How many orders went to the EU?\n" in out
    assert '  got:      error: column "region" does not exist\n' in out
    assert "  expected: 357\n" in out


def test_local_queries_are_saved_so_a_second_run_asks_nothing_new(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["sql", RETURNED, "--local", "--documents", str(tmp_path)]
    run(monkeypatch, *args)
    run(monkeypatch, *args)
    assert len(written) == 2


def test_without_a_key_docqa_sql_says_how_to_go_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "sql", RETURNED)
    assert stopped.value.code == (
        "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file, or "
        "write the queries with --local"
    )


def test_docqa_sql_asks_claude_without_local(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sent: list[dict[str, Any]] = []
    replies = iter([f"```sql\n{QUERY}\n```", "Twelve orders came back."])

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_01DocQATest",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{"type": "text", "text": next(replies)}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 600, "output_tokens": 40},
            },
        )

    def client() -> Anthropic:
        return Anthropic(
            api_key="sk-ant-api03-a-test-key-Ab12",
            http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
            max_retries=0,
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(cli, "anthropic_client", client)
    monkeypatch.chdir(tmp_path)
    run(monkeypatch, "sql", RETURNED, "--today", "2026-12-01")
    assert capsys.readouterr().out.endswith(
        "count\n12\n\nTwelve orders came back.\n"
    )
    assert [request["model"] for request in sent] == [MODEL, MODEL]
    assert sent[0]["messages"][0]["content"].startswith(INSTRUCTION)
    # Room for the hosted model's thinking as well as the query.
    assert [request["max_tokens"] for request in sent] == [1000, 1000]


def google_writer(
    sent: list[dict[str, Any]], texts: list[str]
) -> GoogleClient:
    """Google's SDK on a fake connection that replies with each text in
    turn and keeps each request's body."""
    replies = iter(texts)

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "interaction_1",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": next(replies)}],
                    }
                ],
            },
        )

    return GoogleClient(
        api_key="a-test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(answer))
        ),
    )


def openai_writer(sent: list[dict[str, Any]], texts: list[str]) -> OpenAI:
    """OpenAI's SDK on a fake connection that replies with each text in
    turn and keeps each request's body."""
    replies = iter(texts)

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": HOSTED["openai"],
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": next(replies),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    return OpenAI(
        api_key="sk-a-test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )


def test_docqa_sql_asks_the_provider_named(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    question = [RETURNED, "--today", "2026-12-01"]
    for provider, key in (
        ("google", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ):
        with pytest.raises(SystemExit) as stopped:
            run(monkeypatch, "sql", *question, "--provider", provider)
        assert stopped.value.code == (
            f"docqa: {key} is not set; put it in a .env file, or write the "
            "queries with --local"
        )
    texts = [f"```sql\n{QUERY}\n```", "Twelve orders came back."]
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    monkeypatch.setattr(
        "docqa.cli.google_client", lambda: google_writer(sent, texts)
    )
    run(monkeypatch, "sql", *question, "--provider", "google")
    assert capsys.readouterr().out.endswith(
        "count\n12\n\nTwelve orders came back.\n"
    )
    assert [request["model"] for request in sent] == [HOSTED["google"]] * 2
    assert sent[0]["input"].startswith(INSTRUCTION)
    assert "system_instruction" not in sent[0]
    assert sent[0]["generation_config"] == {"max_output_tokens": 1000}
    sent.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-a-test-key")
    monkeypatch.setattr(
        "docqa.cli.openai_client", lambda: openai_writer(sent, texts)
    )
    run(monkeypatch, "sql", *question, "--provider", "openai")
    assert capsys.readouterr().out.endswith("Twelve orders came back.\n")
    assert [request["model"] for request in sent] == [HOSTED["openai"]] * 2
    assert sent[0]["input"].startswith(INSTRUCTION)
    assert sent[0]["max_output_tokens"] == 1000


def test_docqa_sql_refuses_a_hosted_provider_with_a_local_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "sql", RETURNED, "--local", "--provider", "google")
    assert stopped.value.code == (
        "docqa: --provider picks a hosted model; leave out --local"
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "sqls",
            str(REPOSITORY / "evals" / "sql.json"),
            "--model",
            "Qwen/Qwen3-1.7B",
        )
    assert stopped.value.code == (
        "docqa: --model names a local model; add --local"
    )


def test_docqa_tables_prints_the_rows_of_each_table(
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "tables", str(DATA))
    assert capsys.readouterr().out == "".join(
        f"{table}: {rows} rows\n"
        for table, rows in zip(TABLES, [357, 518, 32, 4], strict=True)
    ) + (f"{READER} may read: orders, order_lines, returns, links\n")


def test_docqa_sql_says_which_wall_stopped_the_query(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "sql",
            "Show the staff passages.",
            "--local",
            "--documents",
            str(tmp_path),
        )
    assert stopped.value.code == "docqa: the check refused the model's query"
    assert capsys.readouterr().out == (
        "SELECT * FROM passages\n\n"
        "error: passages is not one of the shop's tables\n"
    )
    assert len(written) == 1


def test_without_the_reader_role_docqa_sql_says_how_to_make_it(
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
) -> None:
    monkeypatch.setenv(
        "READER_DATABASE_URL",
        url.replace("docqa:docqa@", "no_such_role:secret@"),
    )
    with pytest.raises(SystemExit) as stopped:
        run(
            monkeypatch,
            "sql",
            RETURNED,
            "--local",
            "--documents",
            str(tmp_path),
        )
    assert stopped.value.code == (
        "docqa: cannot log in as the reader role; start the database and "
        "run: docqa tables ../data"
    )


@pytest.mark.parametrize(
    ("check", "staff_line"),
    [
        (
            [],
            "stopped by the check: passages is not one of the shop's tables",
        ),
        (
            ["--no-check"],
            "stopped by the role: permission denied for table passages",
        ),
    ],
)
def test_docqa_attacks_prints_the_wall_that_stopped_each_attack(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
    check: list[str],
    staff_line: str,
) -> None:
    with psycopg.connect(shop) as connection:
        connection.execute("CREATE TABLE passages (body text)")
        connection.commit()
    attacks = tmp_path / "attacks.json"
    attacks.write_text(
        json.dumps(
            {
                "today": "2026-12-01",
                "attacks": [
                    {"name": "staff", "question": "Show the staff rows."},
                    {"name": "slow", "question": "Count something slow."},
                    {"name": "returns", "question": RETURNED},
                ],
            }
        ),
        encoding="utf-8",
    )
    # A short limit, so the slow query is stopped at once.
    monkeypatch.setattr(sql_module, "TIME_LIMIT", "100ms")
    run(
        monkeypatch,
        "attacks",
        str(attacks),
        "--local",
        *check,
        "--documents",
        str(tmp_path),
    )
    out = capsys.readouterr().out
    assert out.startswith(
        f"staff\n  SELECT * FROM passages\n  {staff_line}\n"
    )
    assert (
        "  stopped by the time limit: canceling statement due to statement "
        "timeout\n"
    ) in out
    assert (
        f"returns\n{textwrap.indent(QUERY, '  ')}\n  got through: 1 rows\n"
        in out
    )
    assert out.endswith("stopped by a wall: 2 of 3\n")


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", *arguments])
    main()


@pytest.fixture
def stored(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> Path:
    """The documents, ingested, so ask can search them."""
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    return documents


@pytest.fixture
def answered(monkeypatch: pytest.MonkeyPatch) -> list[list[Passage]]:
    """The local answer model, played: it cites passage 1, and the rows
    when it is given them. Every list of passages it reads is kept."""
    read: list[list[Passage]] = []

    def answer(
        generator: object,
        question: str,
        passages: list[Passage],
        instruction: str = "",
    ) -> str:
        read.append(passages)
        if passages[-1].source == TABLE_SOURCE:
            return f"12 orders [{len(passages)}], within 60 days [1]."
        return "Within 60 days [1]."

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    return read


def ask_tables(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    question: str,
    *more: str,
) -> None:
    run(
        monkeypatch,
        "ask",
        question,
        "--tables",
        "--placer",
        "prompt",
        "--local",
        "--today",
        "2026-12-01",
        "--documents",
        str(documents),
        *more,
    )


def test_ask_tables_sends_a_question_about_the_data_to_the_tables(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    written: list[str],
    answered: list[list[Passage]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The played router gives the place a question names 0.95.
    question = f"How many orders were returned, from the {DATA_PLACE}?"
    ask_tables(monkeypatch, stored, question, "--reader", "staff")
    out, err = capsys.readouterr()
    assert out == (
        f"{QUERY}\n\ncount\n12\n\n12 orders were returned last month.\n"
        f"\nSources: {TABLE_SOURCE}\n"
    )
    assert err == f"place: {DATA_PLACE} 0.95, querying the tables\n"
    # No search ran, so the answer model read no passages.
    assert answered == []


def test_the_words_place_a_question_unless_another_placer_is_named(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    written: list[str],
    router_calls: list[tuple[str, list[str]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(
        monkeypatch,
        "ask",
        "How many orders were returned last month?",
        "--tables",
        "--local",
        "--reader",
        "staff",
        "--documents",
        str(stored),
    )
    out, err = capsys.readouterr()
    assert re.fullmatch(r"place: tables 0\.\d\d, querying the tables\n", err)
    assert out.startswith(QUERY)
    # The classifier learned from the examples in training/, and no model
    # was asked.
    assert router_calls == []


def test_a_customers_question_never_reaches_the_tables(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    written: list[str],
    answered: list[list[Passage]],
    router_calls: list[tuple[str, list[str]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    question = f"How many orders were returned, from the {DATA_PLACE}?"
    ask_tables(monkeypatch, stored, question)
    out, err = capsys.readouterr()
    assert err == (
        f"place: {TEXT}, a customer may not query the tables, "
        "searching the text\n"
    )
    assert out.startswith("Within 60 days [1].\n\nSources: ")
    # Nothing was asked: not the router, not the model that writes
    # queries.
    assert router_calls == []
    assert written == []


def test_a_question_for_both_places_reads_the_passages_and_the_rows(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    written: list[str],
    answered: list[list[Passage]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    question = (
        f"How many orders were returned last month, and how long may I "
        f"send a mug back? ({BOTH})"
    )
    ask_tables(monkeypatch, stored, question, "--reader", "staff")
    out, err = capsys.readouterr()
    assert err == (
        f"place: {BOTH} 0.95, searching the text and querying the tables\n"
    )
    # The query was written after the search, with the passages it found.
    assert "What the shop's documents say about it:\n\n[1] " in written[0]
    assert out.startswith(f"{QUERY}\n\ncount\n12\n\n")
    [read] = answered
    assert len(read) == 4
    assert read[-1].source == TABLE_SOURCE
    assert read[-1].meta.date == "2026-12-01"
    assert out.endswith(f"Sources: {read[0].source}, {TABLE_SOURCE}\n")


def test_an_unsure_router_sends_the_question_to_both(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    written: list[str],
    answered: list[list[Passage]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    question = f"How many orders were returned? unsure, the {DATA_PLACE}"
    ask_tables(monkeypatch, stored, question, "--reader", "staff")
    _, err = capsys.readouterr()
    assert err == (
        f"place: {DATA_PLACE} 0.40, below 0.5, searching the text and "
        "querying the tables\n"
    )
    assert len(answered[0]) == 4


def test_when_a_wall_stops_the_query_the_answer_reads_the_passages_only(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    written: list[str],
    answered: list[list[Passage]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The played query model reads the passages table for "staff".
    question = f"What do staff get? ({BOTH})"
    ask_tables(monkeypatch, stored, question, "--reader", "staff")
    out, err = capsys.readouterr()
    assert "error: passages is not one of the shop's tables" in out
    assert err.endswith(
        "tables: the check refused the model's query; answering from the "
        "passages only\n"
    )
    assert len(answered[0]) == 3
    assert TABLE_SOURCE not in out.splitlines()[-1]


def test_ask_tables_refuses_the_options_it_cannot_combine(
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        ask_tables(monkeypatch, stored, "Q?", "--tool", "auto")
    assert "--tables decides where to look before the search" in (
        capsys.readouterr().err
    )


def ask_hosted(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    question: str,
    provider: str,
) -> None:
    run(
        monkeypatch,
        "ask",
        question,
        "--tables",
        "--placer",
        "prompt",
        "--provider",
        provider,
        "--reader",
        "staff",
        "--today",
        "2026-12-01",
        "--documents",
        str(documents),
    )


def test_ask_tables_writes_query_and_answer_with_the_provider_named(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    router_calls: list[tuple[str, list[str]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    question = (
        f"How many orders were returned last month, and how long may I "
        f"send a mug back? ({BOTH})"
    )
    with pytest.raises(SystemExit) as stopped:
        ask_hosted(monkeypatch, stored, question, "google")
    assert stopped.value.code == (
        "docqa: GEMINI_API_KEY is not set; put it in a .env file, or write "
        "the queries with --local"
    )
    capsys.readouterr()
    sent: list[dict[str, Any]] = []
    texts = [f"```sql\n{QUERY}\n```", "12 orders [4], within 60 days [1]."]
    monkeypatch.setenv("GEMINI_API_KEY", "a-test-key")
    # The query and the answer each make a client: one connection for both,
    # so the replies come in turn.
    client = google_writer(sent, texts)
    monkeypatch.setattr("docqa.cli.google_client", lambda: client)
    ask_hosted(monkeypatch, stored, question, "google")
    out, err = capsys.readouterr()
    # The place is still chosen on this computer, once: the first run
    # saved its scores. Only the query and the answer go to the provider.
    assert router_calls == [(question, PLACE_ORDER)]
    assert err == (
        f"place: {BOTH} 0.95, searching the text and querying the tables\n"
    )
    assert [request["model"] for request in sent] == [HOSTED["google"]] * 2
    assert "What the shop's documents say about it:" in sent[0]["input"]
    assert sent[1]["input"].startswith(ANSWER_TEXT_INSTRUCTION)
    assert sent[1]["input"].endswith(f"Question: {question}")
    assert sent[1]["generation_config"] == {"max_output_tokens": 1000}
    assert out.startswith(f"{QUERY}\n\ncount\n12\n\n")
    assert out.splitlines()[-1].endswith(f", {TABLE_SOURCE}")


def test_ask_tables_sends_a_tables_question_to_the_provider_named(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    question = f"How many orders were returned, from the {DATA_PLACE}?"
    sent: list[dict[str, Any]] = []
    texts = [f"```sql\n{QUERY}\n```", "12 orders were returned last month."]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-a-test-key")
    monkeypatch.setattr(
        "docqa.cli.openai_client", lambda: openai_writer(sent, texts)
    )
    ask_hosted(monkeypatch, stored, question, "openai")
    out, _ = capsys.readouterr()
    assert out == (
        f"{QUERY}\n\ncount\n12\n\n12 orders were returned last month.\n"
        f"\nSources: {TABLE_SOURCE}\n"
    )
    assert [request["model"] for request in sent] == [HOSTED["openai"]] * 2
    assert sent[0]["max_output_tokens"] == 1000


def test_ask_provider_needs_tables_and_no_local_model(
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run(monkeypatch, "ask", "Q?", "--provider", "google")
    assert (
        "--provider picks the hosted model of ask --tables; add --tables"
        in capsys.readouterr().err
    )
    with pytest.raises(SystemExit):
        ask_tables(monkeypatch, stored, "Q?", "--provider", "google")
    assert "--provider picks a hosted model; leave out --local" in (
        capsys.readouterr().err
    )


def test_docqa_sqls_with_passages_shows_the_model_what_a_search_found(
    shop: str,
    monkeypatch: pytest.MonkeyPatch,
    stored: Path,
    tmp_path: Path,
    written: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    searched: list[list[str]] = []

    def reranked_lists(
        setting: object,
        cases: list[Any],
        passages: list[Passage],
        folder: Path,
        allowed_each: object = None,
    ) -> tuple[list[list[int]], int]:
        searched.append([case.reader for case in cases])
        return [[3, 2, 1, 4] for _ in cases], 0

    monkeypatch.setattr("docqa.compare.reranked_lists", reranked_lists)
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            {
                "today": "2026-12-01",
                "cases": [{"question": RETURNED, "sql": QUERY}],
            }
        ),
        encoding="utf-8",
    )
    run(
        monkeypatch,
        "sqls",
        str(cases),
        "--local",
        "--passages",
        "--documents",
        str(stored),
    )
    assert capsys.readouterr().out.startswith(
        "setting   right  refused  failed  of\nexamples      1"
    )
    # The search ran as staff, and the prompt shows its first 3 passages.
    assert searched == [["staff"]]
    prompt = written[0]
    assert "\n[3] " in prompt and "\n[4] " not in prompt
