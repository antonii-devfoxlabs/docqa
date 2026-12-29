import hashlib
import json
import sys
import threading
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy
import psycopg
import pytest
from helpers import FakeReranker, read_all
from sentence_transformers import SentenceTransformer

from docqa import cli as cli_module
from docqa import embed as embed_module
from docqa.cli import main
from docqa.database import (
    build_next,
    count_by_source,
    create_tables,
    database_url,
    nearest_parents_in,
    save_children,
    save_passages,
    switch_tables,
    vectors_model,
)
from docqa.embed import MODEL
from docqa.evaluate import load_results, load_weights
from docqa.ingest import Metadata, Passage
from docqa.parents import nearest_parents
from docqa.readers import READERS
from docqa.server import ServedModel
from docqa.similarity import normalize

PUBLIC = Metadata("Returns policy", "2026-12-01", "", "public")
NO_DATE = Metadata("Lamp shades", "", "", "public")
STAFF = Metadata("Staff handbook", "2026-11-03", "", "staff")
EVERY_GROUP = ["public", "staff"]


def random_vector(seed: str) -> list[float]:
    """384 numbers at length 1, the same for the same seed."""
    number = int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16)
    rows = numpy.random.default_rng(number).standard_normal(384)
    return normalize([float(value) for value in rows])


class FakeModel:
    """Stands in for the embedding model with 384 numbers per text, as
    many as the children table holds, so no test downloads the model."""

    prompts: dict[str, str] = {}

    def encode_document(self, texts: list[str]) -> list[list[Any]]:
        return [random_vector(text) for text in texts]

    def encode_query(self, texts: list[str]) -> list[list[Any]]:
        return [random_vector(text) for text in texts]


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, FakeModel()),
    )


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
    fake_model: None,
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
    assert output.splitlines()[-3:] == [
        "saved 134 passages in PostgreSQL",
        "saved 184 child vectors in PostgreSQL",
        "switched: searches read the new tables; the old ones are kept",
    ]


def test_db_says_when_the_database_does_not_answer(
    fake_model: None, documents: Path, monkeypatch: pytest.MonkeyPatch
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


def three_parents() -> list[Passage]:
    return [
        Passage("returns-policy.md", "Unused items", "60 days.", PUBLIC),
        Passage("staff-handbook.md", "Refunds", "Ask a lead.", STAFF),
        Passage("lamp-shades.md", "Bulbs", "LED only.", NO_DATE),
    ]


def test_each_child_is_a_row_with_its_vector_and_its_parents_file(
    url: str,
) -> None:
    vectors = [random_vector(str(number)) for number in range(3)]
    query = """
        SELECT id, parent, source, access, embedding FROM children
        ORDER BY id
    """
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_children(
            connection, vectors, [1, 2, 2], three_parents(), model="test"
        )
        rows = connection.execute(query).fetchall()
    assert [row[:4] for row in rows] == [
        (1, 1, "returns-policy.md", "public"),
        (2, 2, "staff-handbook.md", "staff"),
        (3, 2, "staff-handbook.md", "staff"),
    ]
    assert numpy.allclose(rows[0][4].to_list(), vectors[0], atol=1e-7)


def test_a_vector_of_another_length_is_refused(url: str) -> None:
    with psycopg.connect(url) as connection:
        create_tables(connection)
        with pytest.raises(psycopg.errors.DataException) as refused:
            save_children(
                connection, [[1.0, 0.0]], [1], three_parents(), model="test"
            )
    assert "expected 384 dimensions, not 2" in str(refused.value)


def test_the_database_finds_the_parents_that_nearest_parents_finds(
    url: str,
) -> None:
    parents = [number % 3 + 1 for number in range(60)]
    vectors = [random_vector(f"child {number}") for number in range(60)]
    question = random_vector("question")
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_children(
            connection, vectors, parents, three_parents(), model="test"
        )
        found = nearest_parents_in(
            connection, question, k=3, groups=EVERY_GROUP
        )
    expected = nearest_parents(question, vectors, parents, k=3)
    assert [parent for parent, _ in found] == [
        parent for parent, _ in expected
    ]
    for (_, score), (_, cosine) in zip(found, expected, strict=True):
        assert score == pytest.approx(cosine, abs=1e-6)


def test_a_parent_counts_once_however_many_children_are_close(
    url: str,
) -> None:
    question = random_vector("question")
    near = [value * 0.99 for value in question]
    vectors = [near, near, random_vector("far")]
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_children(
            connection, vectors, [1, 1, 3], three_parents(), model="test"
        )
        found = nearest_parents_in(
            connection, question, k=3, groups=EVERY_GROUP
        )
    assert [parent for parent, _ in found] == [1, 3]


def test_a_customer_never_gets_a_staff_passage(url: str) -> None:
    question = random_vector("question")
    vectors = [random_vector("far"), question, random_vector("other")]
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_children(
            connection, vectors, [1, 2, 3], three_parents(), model="test"
        )
        staff = nearest_parents_in(
            connection, question, k=1, groups=READERS["staff"]
        )
        customer = nearest_parents_in(
            connection, question, k=3, groups=READERS["customer"]
        )
    assert staff[0][0] == 2
    assert sorted(parent for parent, _ in customer) == [1, 3]


def test_the_filter_runs_before_the_limit(url: str) -> None:
    # Every child of the staff passage is closer than any public child,
    # so a filter after the LIMIT would leave nothing.
    question = random_vector("question")
    near = [value * 0.99 for value in question]
    vectors = [near, near, near, random_vector("a"), random_vector("b")]
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_children(
            connection,
            vectors,
            [2, 2, 2, 1, 3],
            three_parents(),
            model="test",
        )
        found = nearest_parents_in(
            connection, question, k=2, groups=READERS["customer"]
        )
    assert sorted(parent for parent, _ in found) == [1, 3]


def test_sources_keep_only_the_passages_from_those_files(url: str) -> None:
    question = random_vector("question")
    vectors = [question, random_vector("a"), random_vector("b")]
    with psycopg.connect(url) as connection:
        create_tables(connection)
        save_children(
            connection, vectors, [1, 2, 3], three_parents(), model="test"
        )
        found = nearest_parents_in(
            connection,
            question,
            k=3,
            groups=EVERY_GROUP,
            sources=["lamp-shades.md", "staff-handbook.md"],
        )
    assert sorted(parent for parent, _ in found) == [2, 3]


def test_a_search_must_say_who_is_asking(url: str) -> None:
    question = random_vector("question")
    with psycopg.connect(url) as connection:
        create_tables(connection)
        with pytest.raises(TypeError) as refused:
            nearest_parents_in(connection, question, k=3)  # type: ignore[call-arg]
    assert "required keyword-only argument: 'groups'" in str(refused.value)


def test_search_in_the_database_prints_what_search_by_meaning_prints(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = str(documents)
    for arguments in [
        ["ingest", folder],
        ["db", "--documents", folder],
        ["search", "a broken mug", "--meaning", "--documents", folder],
    ]:
        monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
        main()
    by_meaning = capsys.readouterr().out.splitlines()[-3:]
    arguments = ["search", "a broken mug", "--database", "--documents"]
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments, folder])
    main()
    assert capsys.readouterr().out.splitlines() == by_meaning


def test_search_shows_a_customer_no_staff_passage(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = str(documents)
    for arguments in [["ingest", folder], ["db", "--documents", folder]]:
        monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
        main()
    capsys.readouterr()
    question = "what do staff do about refunds"
    for reader in [[], ["--reader", "customer"]]:
        arguments = ["search", question, "--database", *reader]
        monkeypatch.setattr(
            sys, "argv", ["docqa", *arguments, "--documents", folder]
        )
        main()
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 3
        assert all("  public  " in line for line in lines)


def test_staff_see_staff_passages(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = str(documents)
    for arguments in [["ingest", folder], ["db", "--documents", folder]]:
        monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
        main()
    capsys.readouterr()
    arguments = [
        *["search", "refunds", "--database", "--reader", "staff"],
        *["--source", "staff-handbook.md", "--documents", folder],
    ]
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert all("staff-handbook.md" in line for line in lines)


def test_search_in_the_database_before_db_says_what_to_run(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    main()
    # Only the test's own schema: once you have run docqa db, the public
    # schema holds your children table, which would answer instead.
    monkeypatch.setenv("DATABASE_URL", url.removesuffix(",public"))
    arguments = ["search", "mug", "--database", "--documents"]
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments, str(documents)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == (
        "docqa: no vectors in the database yet; run: docqa db"
    )


def test_an_unknown_source_is_refused_with_the_known_ones(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    main()
    arguments = ["search", "mug", "--source", "returns.md", "--documents"]
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments, str(documents)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value).startswith(
        "docqa: no passages from returns.md; the sources are: "
    )
    assert "returns-policy.md" in str(stopped.value)


def test_a_customer_asking_only_staff_files_is_refused(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    main()
    arguments = ["search", "holidays", "--source", "staff-handbook.md"]
    monkeypatch.setattr(
        sys, "argv", ["docqa", *arguments, "--documents", str(documents)]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == (
        "docqa: a customer may read none of these passages"
    )


def sources_in(connection: psycopg.Connection, table: str) -> list[str]:
    query = f"SELECT DISTINCT source FROM {table} ORDER BY source"
    return [source for (source,) in connection.execute(query)]


def build(connection: psycopg.Connection, source: str) -> None:
    """Build the next tables from three passages of one file."""
    passages = [Passage(source, "A", "One.", PUBLIC)] * 3
    vectors = [random_vector(f"{source} {number}") for number in range(3)]
    build_next(connection, passages, vectors, [1, 2, 3], model="test")


def test_a_build_beside_leaves_the_live_tables_as_they_were(
    url: str,
) -> None:
    with psycopg.connect(url) as connection:
        build(connection, "old.md")
        switch_tables(connection)
        build(connection, "new.md")
        assert sources_in(connection, "children") == ["old.md"]
        assert sources_in(connection, "children_next") == ["new.md"]


def test_a_switch_puts_the_new_tables_live_and_keeps_the_old_ones(
    url: str,
) -> None:
    with psycopg.connect(url) as connection:
        build(connection, "old.md")
        switch_tables(connection)
        build(connection, "new.md")
        switch_tables(connection)
        for table in ["passages", "children"]:
            assert sources_in(connection, table) == ["new.md"]
            assert sources_in(connection, f"{table}_previous") == ["old.md"]


def test_every_switch_renames_the_indexes_with_their_tables(
    url: str,
) -> None:
    # Indexes keep their names when a table is renamed. Without renaming
    # them too, the second build would find "passages_next_source" taken
    # by the live table's index, and its new table would get none.
    with psycopg.connect(url) as connection:
        for source in ["first.md", "second.md", "third.md"]:
            build(connection, source)
            switch_tables(connection)
        names = connection.execute(
            "SELECT tablename, indexname FROM pg_indexes"
            " WHERE schemaname = current_schema()"
            " ORDER BY tablename, indexname"
        ).fetchall()
    assert names == [
        ("children", "children_pkey"),
        ("children_previous", "children_previous_pkey"),
        ("passages", "passages_pkey"),
        ("passages", "passages_source"),
        ("passages_previous", "passages_previous_pkey"),
        ("passages_previous", "passages_previous_source"),
    ]


def test_switching_back_swaps_the_live_and_previous_tables(url: str) -> None:
    with psycopg.connect(url) as connection:
        for source in ["old.md", "new.md"]:
            build(connection, source)
            switch_tables(connection)
        switch_tables(connection, back=True)
        assert sources_in(connection, "children") == ["old.md"]
        assert sources_in(connection, "children_previous") == ["new.md"]
        switch_tables(connection, back=True)
        assert sources_in(connection, "children") == ["new.md"]


def test_a_switch_with_no_next_tables_changes_nothing(url: str) -> None:
    with psycopg.connect(url) as connection:
        build(connection, "old.md")
        switch_tables(connection)
        with pytest.raises(psycopg.errors.UndefinedTable):
            switch_tables(connection)
        assert sources_in(connection, "children") == ["old.md"]


def test_a_table_held_by_a_search_makes_the_switch_give_up_cleanly(
    url: str,
) -> None:
    with psycopg.connect(url) as connection, psycopg.connect(url) as other:
        build(connection, "old.md")
        switch_tables(connection)
        build(connection, "new.md")
        connection.commit()
        # Not committed: the other connection keeps its lock on children
        # until its transaction ends.
        other.execute("SELECT count(*) FROM children")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            switch_tables(connection, lock_timeout="100ms", attempts=2)
        other.commit()
        assert sources_in(connection, "children") == ["old.md"]
        assert sources_in(connection, "children_next") == ["new.md"]
        switch_tables(connection)
        assert sources_in(connection, "children") == ["new.md"]


def test_searches_never_fail_while_db_builds_and_switches(url: str) -> None:
    question = random_vector("question")
    with psycopg.connect(url) as connection:
        build(connection, "first.md")
        switch_tables(connection)
        connection.commit()
    errors: list[str] = []
    answered = 0
    done = threading.Event()

    def search_until_done() -> None:
        nonlocal answered
        # autocommit: each search is a transaction of its own and holds
        # its lock only while it runs, as one docqa search does.
        with psycopg.connect(url, autocommit=True) as reader:
            while not done.is_set():
                try:
                    found = nearest_parents_in(
                        reader, question, k=3, groups=EVERY_GROUP
                    )
                    assert len(found) == 3
                    answered += 1
                except (psycopg.Error, AssertionError) as error:
                    errors.append(repr(error))

    searcher = threading.Thread(target=search_until_done)
    searcher.start()
    try:
        with psycopg.connect(url) as connection:
            for number in range(5):
                build(connection, f"build-{number}.md")
                connection.commit()
                switch_tables(connection)
    finally:
        done.set()
        searcher.join()
    assert errors == []
    assert answered > 0


def test_db_replaces_a_table_made_before_a_new_column(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with psycopg.connect(url) as connection:
        # children as lesson 2.5.5 made it, before the source column.
        connection.execute(
            "CREATE TABLE children (id integer PRIMARY KEY,"
            " parent integer NOT NULL, access text NOT NULL,"
            " embedding vector(384) NOT NULL)"
        )
    folder = str(documents)
    for arguments in [["ingest", folder], ["db", "--documents", folder]]:
        monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
        main()
    capsys.readouterr()
    with psycopg.connect(url) as connection:
        assert len(sources_in(connection, "children")) == 13
        columns = connection.execute(
            "SELECT column_name FROM information_schema.columns"
            " WHERE table_schema = current_schema()"
            " AND table_name = 'children_previous' ORDER BY column_name"
        ).fetchall()
    assert columns == [("access",), ("embedding",), ("id",), ("parent",)]


def test_switch_back_with_nothing_to_go_back_to_says_so(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with psycopg.connect(url) as connection:
        build(connection, "only.md")
        switch_tables(connection)
    monkeypatch.setattr(sys, "argv", ["docqa", "db", "--switch-back"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == "docqa: no previous tables to switch back to"


def write_cases(folder: Path) -> Path:
    """Two cases: one the fake model's search finds, one it misses."""
    items = [
        {
            "question": "How long can I send a mug back?",
            "kind": "reworded",
            "passages": [
                {"source": "returns-policy.md", "heading": "Unused items"}
            ],
            "must": ["yes"],
        },
        {
            "question": "Do you deliver to Brazil?",
            "kind": "plain",
            "passages": [
                {
                    "source": "shipping.html",
                    "heading": "Where the shop delivers",
                }
            ],
            "must": ["yes"],
        },
    ]
    path = folder / "cases.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


def ingest_and_save(documents: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for arguments in (
        ["docqa", "ingest", str(documents)],
        ["docqa", "db", "--documents", str(documents)],
    ):
        monkeypatch.setattr(sys, "argv", arguments)
        main()


def found_by_search(question: str, documents: Path) -> list[str]:
    """The headings DocQA's search finds for the question with the fake
    model, as the eval sees them."""
    with psycopg.connect(database_url()) as connection:
        vector = random_vector(question)
        ranked = nearest_parents_in(connection, vector, groups=["public"])
    passages = read_all(documents)
    return [passages[number - 1].heading for number, _ in ranked]


def test_eval_search_only_prints_each_case_and_the_count(
    url: str,
    fake_model: None,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_and_save(documents, monkeypatch)
    capsys.readouterr()
    cases = write_cases(tmp_path)
    arguments = ["docqa", "eval", str(cases), "--search-only"]
    monkeypatch.setattr(
        sys, "argv", [*arguments, "--documents", str(documents)]
    )
    main()
    lines = capsys.readouterr().out.splitlines()
    expected = []
    hits = {}
    for question, heading in [
        ("How long can I send a mug back?", "Unused items"),
        ("Do you deliver to Brazil?", "Where the shop delivers"),
    ]:
        hit = heading in found_by_search(question, documents)
        hits[question] = int(hit)
        expected.append(f"{'found ' if hit else 'missed'}  {question}")
    total = sum(hits.values())
    assert lines == [
        *expected,
        f"search found the passage: {total} of 2",
        f"  plain        {hits['Do you deliver to Brazil?']:>2} of 1",
        f"  reworded     {hits['How long can I send a mug back?']:>2} of 1",
    ]


def test_eval_ranks_prints_each_place_and_the_scores(
    url: str,
    fake_model: None,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_and_save(documents, monkeypatch)
    capsys.readouterr()
    cases = write_cases(tmp_path)
    arguments = ["docqa", "eval", str(cases), "--search-only", "--ranks"]
    monkeypatch.setattr(
        sys, "argv", [*arguments, "--documents", str(documents)]
    )
    main()
    lines = capsys.readouterr().out.splitlines()
    places = []
    expected = ["rank  question"]
    for question, heading in [
        ("How long can I send a mug back?", "Unused items"),
        ("Do you deliver to Brazil?", "Where the shop delivers"),
    ]:
        # --ranks reads ten deep, so search the same ten here.
        with psycopg.connect(database_url()) as connection:
            ranked = nearest_parents_in(
                connection, random_vector(question), 10, groups=["public"]
            )
        passages = read_all(documents)
        headings = [passages[number - 1].heading for number, _ in ranked]
        place = headings.index(heading) + 1 if heading in headings else 0
        places.append(place)
        expected.append(f"{place or '-':>4}  {question}")
    assert lines[:3] == expected
    found = sum(1 for place in places if 1 <= place <= 3)
    assert lines[3] == f"search found the passage: {found} of 2"
    assert lines[6] == "                @1    @3    @5   @10"
    recall_at_10 = sum(1 for place in places if place) / 2
    assert lines[7].startswith("recall    ")
    assert lines[7].endswith(f"{recall_at_10:>6.2f}")
    assert lines[8].startswith("precision ")
    assert lines[9].startswith("nDCG      ")
    mrr = sum(1 / place for place in places if place) / 2
    assert lines[10] == f"MRR         {mrr:>6.2f}  (first 10 results)"


def test_eval_rerank_sorts_the_first_thirty_again(
    url: str,
    fake_model: None,
    fake_reranker: FakeReranker,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_and_save(documents, monkeypatch)
    capsys.readouterr()
    cases = write_cases(tmp_path)
    arguments = ["docqa", "eval", str(cases), "--search-only", "--ranks"]
    monkeypatch.setattr(
        sys,
        "argv",
        [*arguments, "--rerank", "--documents", str(documents)],
    )
    main()
    lines = capsys.readouterr().out.splitlines()
    # The reranker read 30 passages for each of the two cases.
    assert len(fake_reranker.read) == 60
    passages = read_all(documents)
    expected = ["rank  question"]
    for question, heading in [
        ("How long can I send a mug back?", "Unused items"),
        ("Do you deliver to Brazil?", "Where the shop delivers"),
    ]:
        with psycopg.connect(database_url()) as connection:
            ranked = nearest_parents_in(
                connection, random_vector(question), 30, groups=["public"]
            )
        read = [passages[number - 1] for number, _ in ranked]
        scores = FakeReranker().predict(
            [(question, f"{found.heading}\n{found.text}") for found in read]
        )
        order = sorted(range(len(read)), key=lambda index: -scores[index])
        headings = [read[index].heading for index in order[:10]]
        place = headings.index(heading) + 1 if heading in headings else 0
        expected.append(f"{place or '-':>4}  {question}")
    assert lines[:3] == expected


def test_eval_rerank_reads_each_pair_once_across_runs(
    url: str,
    fake_model: None,
    fake_reranker: FakeReranker,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_and_save(documents, monkeypatch)
    capsys.readouterr()
    cases = write_cases(tmp_path)
    arguments = ["docqa", "eval", str(cases), "--search-only", "--rerank"]
    monkeypatch.setattr(
        sys, "argv", [*arguments, "--documents", str(documents)]
    )
    main()
    first = capsys.readouterr().out
    assert len(fake_reranker.read) == 60

    # A second run, as with another model, takes every score from the
    # file the first one saved, finds the same passages, and never loads
    # the reranker.
    def no_reranker(name: str = "") -> None:
        raise AssertionError("the reranker was loaded")

    monkeypatch.setattr("docqa.cli.load_reranker", no_reranker)
    main()
    assert len(fake_reranker.read) == 60
    assert capsys.readouterr().out == first


def test_eval_runs_each_case_given_the_passage_and_through_search(
    url: str,
    fake_model: None,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_and_save(documents, monkeypatch)
    capsys.readouterr()
    cases = write_cases(tmp_path)

    answers_in = {
        "How long can I send a mug back?": "Unused items",
        "Do you deliver to Brazil?": "Where the shop delivers",
    }

    def answer(
        generator: object,
        question: str,
        passages: list[Any],
        instruction: str = "",
    ) -> str:
        # Right only when the passage that answers it is there.
        headings = [passage.heading for passage in passages]
        return "Yes [1]." if answers_in[question] in headings else "No idea."

    monkeypatch.setattr("docqa.cli.generate_local", answer)
    arguments = ["docqa", "eval", str(cases), "--local"]
    monkeypatch.setattr(
        sys, "argv", [*arguments, "--documents", str(documents)]
    )
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "search  given  whole  question"
    found_count = 0
    for line, (question, heading) in zip(
        lines[1:3],
        [
            ("How long can I send a mug back?", "Unused items"),
            ("Do you deliver to Brazil?", "Where the shop delivers"),
        ],
        strict=True,
    ):
        hit = heading in found_by_search(question, documents)
        found_count += hit
        whole = "right" if hit else "wrong"
        assert (
            line
            == f"{'found ' if hit else 'missed'}  right  {whole}  " + question
        )
    assert lines[3] == f"search found the passage: {found_count} of 2"
    assert lines[6:] == [
        "model right, given the passage: 2 of 2",
        f"whole pipeline right: {found_count} of 2",
        f"works {found_count}, model failed 0, "
        f"search missed {2 - found_count}, right without it 0",
        "answered by Qwen/Qwen3-1.7B",
    ]


def test_docqa_db_saves_which_model_made_the_vectors(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest_and_save(documents, monkeypatch)
    with psycopg.connect(database_url()) as connection:
        assert vectors_model(connection) == MODEL


def test_vectors_model_of_an_empty_table_is_none(url: str) -> None:
    with psycopg.connect(database_url()) as connection:
        create_tables(connection)
        assert vectors_model(connection) is None


def test_search_and_eval_stop_on_another_models_vectors(
    url: str,
    fake_model: None,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The vectors docqa db saved before DocQA moved to another model: a
    # question embedded by the new model would find nothing true in them.
    ingest_and_save(documents, monkeypatch)
    with psycopg.connect(database_url()) as connection:
        connection.execute("UPDATE children SET model = 'old-model'")
    message = f"docqa: the database holds vectors of old-model, not {MODEL}; "
    message += "run: docqa db"
    cases = write_cases(tmp_path)
    folder = ["--documents", str(documents)]
    for arguments in [
        ["eval", str(cases), "--search-only"],
        ["search", "Do you deliver to Brazil?", "--database"],
    ]:
        monkeypatch.setattr(sys, "argv", ["docqa", *arguments, *folder])
        with pytest.raises(SystemExit) as stopped:
            main()
        assert str(stopped.value) == message


def test_search_stops_on_vectors_saved_before_the_model_column(
    url: str,
    fake_model: None,
    documents: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A children table docqa db built before it saved the model: the
    # vectors may be Granite's, so they are not searched.
    ingest_and_save(documents, monkeypatch)
    with psycopg.connect(database_url()) as connection:
        connection.execute("ALTER TABLE children DROP COLUMN model")
    arguments = ["search", "Do you deliver to Brazil?", "--database"]
    folder = ["--documents", str(documents)]
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments, *folder])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert str(stopped.value) == (
        "docqa: the database holds vectors from before DocQA saved which "
        "model made them; run: docqa db"
    )


def test_eval_server_saves_the_served_model_s_answers(
    url: str,
    fake_model: None,
    documents: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest_and_save(documents, monkeypatch)
    capsys.readouterr()
    served = ServedModel("ggml-org/Qwen3-1.7B-GGUF", "Q4_K_M", 4096)
    monkeypatch.setattr(cli_module, "served_model", lambda client: served)
    prompts: list[str] = []

    def ask(client: Any, model: ServedModel, prompt: str, tokens: int) -> str:
        assert (model, tokens) == (served, 150)
        prompts.append(prompt)
        return "Yes [1]." if "mug" in prompt.split("Question:")[-1] else "No."

    monkeypatch.setattr(cli_module, "ask_server", ask)
    saved = tmp_path / "run.json"
    address = "http://127.0.0.1:9931"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *("docqa", "eval", str(write_cases(tmp_path))),
            *("--server", address, "--save", str(saved)),
            *("--documents", str(documents)),
        ],
    )
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == [
        f"answered by ggml-org/Qwen3-1.7B-GGUF, Q4_K_M, at {address}",
        f"saved to {saved}",
    ]
    # Two cases, each answered from its own passages and from search's.
    assert len(prompts) == 4
    model, results = load_results(saved)
    assert (model, load_weights(saved)) == (served.name, "Q4_K_M")
    assert [result.given for result in results] == [True, False]
