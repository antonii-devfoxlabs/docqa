import json
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from docqa import route
from docqa.ingest import Metadata, Passage
from docqa.sql import Result, build_sql_prompt
from docqa.where import (
    BOTH,
    DATA_PART,
    ORDER,
    PLACER,
    PLACES,
    SURE,
    TABLE_SOURCE,
    TABLES,
    TEXT,
    VERSION,
    Place,
    build_prompt,
    build_query_prompt,
    choose,
    data_only,
    place_scores,
    places_for,
    read_questions_of,
    scores_path,
    table_passage,
)

REPOSITORY = Path(__file__).parents[2]
TODAY = date(2026, 12, 1)


def passage(source: str, heading: str, text: str) -> Passage:
    return Passage(
        source=source,
        heading=heading,
        text=text,
        meta=Metadata(title="A title", date="", author="", access="public"),
    )


def test_staff_may_use_every_place_and_a_customer_the_text_only() -> None:
    assert places_for("staff") == [TABLES, TEXT, BOTH]
    assert places_for("customer") == [TEXT]
    # A reader DocQA does not know is not let into the tables either.
    assert places_for("visitor") == [TEXT]


def test_the_places_are_three_different_words() -> None:
    # route.first_tokens refuses labels that share a first token: Qwen3's
    # tokenizer reads each of these three as one token of its own.
    assert (
        sorted(PLACES) == [BOTH, TABLES, TEXT] == ["both", "tables", "text"]
    )
    assert ORDER == [TABLES, TEXT, BOTH]


def test_the_prompt_has_a_line_per_place_then_the_question() -> None:
    prompt = build_prompt("How many orders?", [TEXT, TABLES, BOTH])
    for place, condition in PLACES.items():
        assert f"- {place}: {condition}." in prompt
    # The lines come in the order asked for: the order changes what a
    # small model answers.
    assert prompt.index("- text:") < prompt.index("- tables:")
    assert prompt.endswith("\n\nQuestion: How many orders?")


def test_choose_keeps_a_sure_place() -> None:
    scores = {TEXT: 0.02, TABLES: 0.95, BOTH: 0.03}
    assert choose(scores) == Place(TABLES, 0.95, TABLES)


def test_below_sure_the_question_goes_to_both() -> None:
    scores = {TEXT: 0.35, TABLES: 0.45, BOTH: 0.2}
    assert choose(scores) == Place(TABLES, 0.45, BOTH)
    assert choose(scores, sure=0.4) == Place(TABLES, 0.45, TABLES)
    assert SURE == 0.5


def test_with_the_text_alone_there_is_no_both_to_fall_back_on() -> None:
    assert choose({TEXT: 1.0}) == Place(TEXT, 1.0, TEXT)


def test_one_place_needs_no_model(
    tmp_path: Path, router_calls: list[tuple[str, list[str]]]
) -> None:
    scores, count = place_scores(tmp_path, ["How many orders?"], [TEXT])
    assert scores == [{TEXT: 1.0}]
    assert count == 0
    assert router_calls == []
    assert not scores_path(tmp_path, PLACER).exists()


def test_place_scores_are_saved_and_used_again(
    tmp_path: Path, router_calls: list[tuple[str, list[str]]]
) -> None:
    places = [TEXT, TABLES, BOTH]
    # The played model gives a place the question names 0.95.
    questions = [f"Which {TABLES} hold the orders?", "How do I clean a mug?"]
    scores, count = place_scores(tmp_path, questions, places)
    assert count == 2
    assert max(scores[0], key=scores[0].__getitem__) == TABLES
    assert sum(scores[0].values()) == pytest.approx(1)
    again, count = place_scores(tmp_path, questions, places)
    assert (again, count) == (scores, 0)
    assert len(router_calls) == 2
    saved = json.loads(scores_path(tmp_path, PLACER).read_text())
    assert saved["made_by"] == {
        "version": VERSION,
        "placer": PLACER,
        "dtype": "bfloat16",
    }


def test_the_placer_is_loaded_with_two_bytes_a_weight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    router_calls: list[tuple[str, list[str]]],
) -> None:
    # Four bytes a weight put a 4 B placer at 16 GB, past a 16 GB Mac.
    loaded: list[tuple[str, str]] = []

    def load_router(name: str = "", dtype: str = "float32") -> None:
        loaded.append((name, dtype))

    monkeypatch.setattr(route, "load_router", load_router)
    place_scores(tmp_path, ["Q?"], [TEXT, TABLES, BOTH], "another/model")
    assert loaded == [("another/model", "bfloat16")]
    # The router of the documents' parts keeps its own weights.
    route.routed_scores(tmp_path, [("Q?", ["orders", route.NONE])])
    assert loaded[-1] == (route.ROUTER, "float32")


def test_place_scores_are_worked_out_again_for_another_model(
    tmp_path: Path, router_calls: list[tuple[str, list[str]]]
) -> None:
    places = [TEXT, TABLES, BOTH]
    place_scores(tmp_path, ["Q?"], places)
    _, count = place_scores(tmp_path, ["Q?"], places, "another/model")
    assert count == 1
    assert scores_path(tmp_path, "another/model").name == (
        "another--model.json"
    )


def test_a_routing_prompt_and_a_place_prompt_never_share_a_file(
    tmp_path: Path,
) -> None:
    assert scores_path(tmp_path, PLACER) != route.scores_path(
        tmp_path, route.ROUTER
    )


def test_without_passages_the_query_prompt_is_docqa_sqls() -> None:
    assert build_query_prompt("Q?", TODAY, []) == build_sql_prompt(
        "Q?", TODAY
    )


def test_the_query_prompt_shows_the_passages_before_the_question() -> None:
    found = [
        passage("shipping.html", "Customs", "Orders to Norway may pay."),
    ]
    prompt = build_query_prompt("How many orders pay customs?", TODAY, found)
    plain = build_sql_prompt("How many orders pay customs?", TODAY)
    head = plain.rsplit("\n\nQuestion: ", 1)[0]
    assert prompt.startswith(head)
    assert prompt.endswith(
        "\n\nWhat the shop's documents say about it:\n\n"
        "[1] shipping.html, A title\nCustoms\nOrders to Norway may pay."
        f"\n\n{DATA_PART}\n\nQuestion: How many orders pay customs?"
    )
    # The passages come after the examples, so a query still learns the
    # tables from them first.
    assert prompt.index("Examples:") < prompt.index("What the shop's")


def test_the_rows_become_one_more_passage_dated_today() -> None:
    rows = table_passage(
        "SELECT count(*) FROM orders", Result(["count"], [(357,)]), TODAY
    )
    assert rows.source == TABLE_SOURCE
    assert rows.meta.date == "2026-12-01"
    assert rows.text == (
        "Query:\nSELECT count(*) FROM orders\n\nResult:\ncount\n357"
    )


@pytest.mark.parametrize(
    ("name", "place"),
    [
        ("questions.json", TEXT),
        ("several.json", TEXT),
        ("sql.json", TABLES),
        ("sql_held_out.json", TABLES),
        ("links.json", TABLES),
        ("both.json", BOTH),
    ],
)
def test_a_files_cases_tell_their_place(name: str, place: str) -> None:
    asked = read_questions_of(REPOSITORY / "evals" / name)
    assert asked
    assert {found for found, _ in asked} == {place}


def test_a_case_may_name_its_own_place() -> None:
    asked = read_questions_of(REPOSITORY / "evals" / "short.json")
    assert Counter(place for place, _ in asked) == {TEXT: 28, TABLES: 18}
    # A search, not a question: that is what the file is for.
    assert not any("?" in question for _, question in asked)


def test_every_case_needing_both_names_its_query_and_its_passages() -> None:
    stored = json.loads((REPOSITORY / "evals" / "both.json").read_text())
    assert stored["today"] == "2026-12-01"
    for case in stored["cases"]:
        assert case["reader"] == "staff"
        assert case["sql"].startswith("SELECT ")
        assert case["passages"]


def test_a_column_the_model_only_typed_is_dropped() -> None:
    query = (
        "SELECT count(*) AS cancelled_orders, '13:00' AS cancellation_until"
        "\nFROM orders\nWHERE status = 'cancelled'"
    )
    assert data_only(query) == (
        "SELECT\n  COUNT(*) AS cancelled_orders\nFROM orders\nWHERE\n"
        "  status = 'cancelled'"
    )


def test_a_query_with_only_data_comes_back_as_it_was() -> None:
    query = "SELECT count(*) FROM orders WHERE status = 'cancelled'"
    assert data_only(query) is query


@pytest.mark.parametrize(
    "query",
    [
        # Every column typed: nothing would be left, so the check judges.
        "SELECT 'no' AS must_send_back",
        # Not one SELECT: the check refuses it as it is.
        "DELETE FROM orders",
        # sqlglot cannot read it: the check says so.
        "SELECT count(* FROM orders",
    ],
)
def test_data_only_leaves_what_it_cannot_clean_to_the_check(
    query: str,
) -> None:
    assert data_only(query) == query


def test_a_number_the_model_typed_is_kept() -> None:
    # A number can be part of the answer, such as a count of 1 per row;
    # only text is dropped.
    query = "SELECT country, 1 AS one FROM orders"
    assert data_only(query) == query
