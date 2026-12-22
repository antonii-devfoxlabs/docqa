import json
from pathlib import Path

import pytest

from docqa import rewrite
from docqa.rewrite import (
    CHANGES,
    INSTRUCTIONS,
    VERSION,
    build_prompt,
    is_marker,
    search_texts,
    versions,
    written_path,
    written_texts,
)


def test_the_three_changes_in_order() -> None:
    assert CHANGES == ("rewrite", "multi-query", "hypothetical")


def test_prompt_is_the_instruction_then_the_question() -> None:
    prompt = build_prompt("rewrite", "Can it come on Saturday?")
    assert prompt == (
        f"{INSTRUCTIONS['rewrite']}\n\nQuestion: Can it come on Saturday?"
    )


def test_versions_drops_numbers_and_empty_lines() -> None:
    # What Qwen3 1.7B wrote for one of DocQA's questions: numbered lines,
    # two spaces at their ends, and empty lines between them.
    written = (
        "1. Does it turn on Saturday?  \n\n"
        "2. Will it power on on Saturday?  \n"
        "3. Does it operate on Saturday?"
    )
    assert versions(written) == [
        "Does it turn on Saturday?",
        "Will it power on on Saturday?",
        "Does it operate on Saturday?",
    ]


def test_versions_drops_dashes_and_brackets() -> None:
    assert versions("- Is it free?\n2) Does it cost?") == [
        "Is it free?",
        "Does it cost?",
    ]


def test_versions_keeps_a_question_that_starts_with_a_number() -> None:
    assert versions("60 watt bulbs under a shade?") == [
        "60 watt bulbs under a shade?"
    ]


def test_versions_keeps_at_most_three() -> None:
    assert versions("A?\nB?\nC?\nD?") == ["A?", "B?", "C?"]


@pytest.mark.parametrize(
    ("word", "marker"),
    [("1.", True), ("12)", True), ("-", True), ("60", False), (".", False)],
)
def test_is_marker(word: str, marker: bool) -> None:
    assert is_marker(word) is marker


def test_rewrite_searches_the_rewritten_question_alone() -> None:
    assert search_texts("rewrite", "Can it come?", "Can my order come?") == (
        ["Can my order come?"],
        False,
    )


def test_multi_query_searches_the_question_first_then_each_version() -> None:
    texts, as_passage = search_texts("multi-query", "Q?", "1. A?\n2. B?")
    assert texts == ["Q?", "A?", "B?"]
    assert not as_passage


def test_hypothetical_answer_is_searched_as_a_passage() -> None:
    assert search_texts("hypothetical", "Q?", "We ship on weekdays.") == (
        ["We ship on weekdays."],
        True,
    )


def test_written_texts_saves_and_reuses(
    tmp_path: Path, writer_calls: list[tuple[str, str]]
) -> None:
    questions = ["Can it come on Saturday?", "gift card expiry"]
    texts, count = written_texts(tmp_path, "rewrite", questions)
    assert texts == [f"{question} (rewritten)" for question in questions]
    assert count == 2
    # The second run writes nothing: both texts were saved.
    again, count = written_texts(tmp_path, "rewrite", questions)
    assert again == texts
    assert count == 0
    assert len(writer_calls) == 2
    saved = json.loads(
        written_path(tmp_path, "rewrite", rewrite.REWRITER).read_text()
    )
    assert saved["made_by"] == {
        "version": VERSION,
        "generator": rewrite.REWRITER,
    }


def test_written_texts_keeps_each_kind_apart(
    tmp_path: Path, writer_calls: list[tuple[str, str]]
) -> None:
    written_texts(tmp_path, "rewrite", ["Q?"])
    [answer], count = written_texts(tmp_path, "hypothetical", ["Q?"])
    assert answer == "An answer to: Q?"
    assert count == 1
    assert writer_calls == [("rewrite", "Q?"), ("hypothetical", "Q?")]


def test_written_texts_writes_again_after_a_new_version(
    tmp_path: Path,
    writer_calls: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written_texts(tmp_path, "rewrite", ["Q?"])
    monkeypatch.setattr(rewrite, "VERSION", VERSION + 1)
    _, count = written_texts(tmp_path, "rewrite", ["Q?"])
    assert count == 1
    assert len(writer_calls) == 2


def test_written_texts_keeps_texts_of_other_questions(
    tmp_path: Path, writer_calls: list[tuple[str, str]]
) -> None:
    # docqa search asks one question, docqa compare 225: a search must not
    # throw away what compare saved.
    written_texts(tmp_path, "rewrite", ["A?", "B?"])
    written_texts(tmp_path, "rewrite", ["C?"])
    _, count = written_texts(tmp_path, "rewrite", ["A?", "B?"])
    assert count == 0
