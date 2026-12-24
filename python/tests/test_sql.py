import json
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
from docqa.cli import main
from docqa.generate import MODEL
from docqa.providers import HOSTED
from docqa.sql import (
    ANSWER_INSTRUCTION,
    EXAMPLES,
    INSTRUCTION,
    SQL_SETTINGS,
    Result,
    build_answer_prompt,
    build_sql_prompt,
    read_sql,
    read_sql_cases,
    result_text,
    run_query,
    same_rows,
    tables_text,
)
from docqa.tables import SCHEMA, TABLES, load_tables, plain_schema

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
    assert plain.count("CREATE TABLE") == 3
    # A line that held only a note is gone, not left empty.
    assert "\n\n" not in plain.strip()


def test_each_setting_tells_the_model_more_about_the_tables() -> None:
    names, schema, notes, examples = (
        tables_text(setting) for setting in SQL_SETTINGS
    )
    assert names == "Tables: orders, order_lines, returns"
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


@pytest.fixture
def shop(url: str) -> str:
    """The test's own schema, with the shop's tables loaded from data/."""
    with psycopg.connect(url) as connection:
        load_tables(connection, DATA)
    return url


def test_the_tables_are_filled_from_their_csv_files(url: str) -> None:
    with psycopg.connect(url) as connection:
        assert load_tables(connection, DATA) == [357, 518, 32]
        # A second load makes the tables again: the same rows, not twice.
        assert load_tables(connection, DATA) == [357, 518, 32]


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


@pytest.mark.parametrize("name", ["sql.json", "sql_held_out.json"])
def test_every_reference_query_runs_and_returns_one_row(
    shop: str, name: str
) -> None:
    _, cases = read_sql_cases(REPOSITORY / "evals" / name)
    with psycopg.connect(shop) as connection:
        for case in cases:
            result = run_query(connection, case.sql)
            assert result.error is None, case.question
            assert len(result.rows) == 1, case.question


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
        if "returned" in prompt.rsplit("Question: ", 1)[1]:
            return f"```sql\n{QUERY}\n```"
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
        "setting  right  failed  of\nnotes        1       1   2\n"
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
    monkeypatch.setattr(cli, "Anthropic", client)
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
        "google.genai.Client", lambda: google_writer(sent, texts)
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
    monkeypatch.setattr("openai.OpenAI", lambda: openai_writer(sent, texts))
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
        for table, rows in zip(TABLES, [357, 518, 32], strict=True)
    )


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", *arguments])
    main()
