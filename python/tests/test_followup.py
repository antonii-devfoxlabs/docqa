import json
from pathlib import Path

import pytest

from docqa.followup import (
    INSTRUCTION,
    KEEP,
    TURNS,
    VERSION,
    build_messages,
    joined,
    keeps_words,
    last_turns,
    read_history,
    save_turn,
    standalone,
    standalone_path,
    standalone_questions,
)

MUG = [
    {"role": "user", "content": "How long do I have to return a mug?"},
    {"role": "assistant", "content": "Within 60 days of delivery. [1]"},
]
TEAPOT = [
    {"role": "user", "content": "And a teapot?"},
    {"role": "assistant", "content": "A teapot too: 60 days. [1]"},
]


def turn(number: int) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": f"Question {number}?"},
        {"role": "assistant", "content": f"Answer {number}."},
    ]


def test_last_turns_keeps_whole_turns_oldest_first() -> None:
    history = turn(1) + turn(2) + turn(3) + turn(4)
    assert TURNS == 3
    assert last_turns(history) == turn(2) + turn(3) + turn(4)
    assert last_turns(history, 1) == turn(4)
    assert last_turns(history, 0) == []


def test_messages_are_the_turns_the_question_then_the_instruction() -> None:
    assert build_messages(MUG + TEAPOT, "And if it is from the sale?") == [
        *MUG,
        *TEAPOT,
        {"role": "user", "content": "And if it is from the sale?"},
        {"role": "user", "content": INSTRUCTION},
    ]


def test_messages_leave_out_turns_older_than_the_last_three() -> None:
    messages = build_messages(turn(1) + turn(2) + turn(3) + turn(4), "Next?")
    assert messages[0] == turn(2)[0]
    assert len(messages) == 2 * TURNS + 2


def test_standalone_asks_the_model_and_keeps_its_first_line(
    followup_calls: list[list[dict[str, str]]],
) -> None:
    written = standalone(None, MUG, "And a teapot?")  # type: ignore[arg-type]
    assert written == (
        "And a teapot? (about: How long do I have to return a mug?)"
    )
    assert len(followup_calls) == 1


def test_standalone_with_no_history_asks_no_model(
    followup_calls: list[list[dict[str, str]]],
) -> None:
    question = "How long does a gift card last?"
    assert standalone(None, [], question) == question  # type: ignore[arg-type]
    assert followup_calls == []


def test_standalone_keeps_the_question_when_the_model_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "docqa.followup.reply_to", lambda generator, messages, tokens: "\n\n"
    )
    assert standalone(None, MUG, "And a teapot?") == "And a teapot?"  # type: ignore[arg-type]


def test_keeps_words_needs_half_of_the_typed_words() -> None:
    assert KEEP == 0.5
    assert keeps_words("And a teapot?", "How long to return a teapot?")
    # "take" is lost, "tea" and "bags" are kept: 2 of 3.
    assert keeps_words("Does it take tea bags?", "Does it hold tea bags?")
    # "Can I return an item I bought in the sale?" lost every word.
    assert not keeps_words(
        "Can I return an item I bought in the sale?",
        "How long does delivery take to Spain?",
    )
    # Nothing but stop words: nothing to lose.
    assert keeps_words("And if it is?", "What is it?")


def test_standalone_keeps_the_question_when_the_rewrite_drops_its_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "docqa.followup.reply_to",
        lambda generator, messages, tokens: (
            "How long does delivery take to Spain?"
        ),
    )
    question = "Can I return an item I bought in the sale?"
    assert standalone(None, MUG, question) == question  # type: ignore[arg-type]


def test_joined_puts_the_earlier_questions_before_the_new_one() -> None:
    assert joined(MUG + TEAPOT, "And if it is from the sale?") == (
        "How long do I have to return a mug?\n"
        "And a teapot?\n"
        "And if it is from the sale?"
    )
    assert joined([], "And a teapot?") == "And a teapot?"


def test_standalone_questions_are_saved_and_used_again(
    tmp_path: Path, followup_calls: list[list[dict[str, str]]]
) -> None:
    conversations = [
        (MUG, "And a teapot?"),
        ([], "How long does a gift card last?"),
    ]
    first, written = standalone_questions(tmp_path, conversations)
    assert written == 1
    assert first[1] == "How long does a gift card last?"
    again, written = standalone_questions(tmp_path, conversations)
    assert (again, written) == (first, 0)
    assert len(followup_calls) == 1
    saved = json.loads(
        standalone_path(tmp_path, "Qwen/Qwen3-1.7B").read_text()
    )
    assert saved["made_by"] == {
        "version": VERSION,
        "generator": "Qwen/Qwen3-1.7B",
    }


def test_standalone_questions_written_again_for_another_version(
    tmp_path: Path, followup_calls: list[list[dict[str, str]]]
) -> None:
    standalone_questions(tmp_path, [(MUG, "And a teapot?")])
    path = standalone_path(tmp_path, "Qwen/Qwen3-1.7B")
    stored = json.loads(path.read_text())
    stored["made_by"]["version"] = VERSION - 1
    path.write_text(json.dumps(stored))
    _, written = standalone_questions(tmp_path, [(MUG, "And a teapot?")])
    assert written == 1


def test_read_history_of_a_missing_file_is_empty(tmp_path: Path) -> None:
    assert read_history(tmp_path / "chat.json") == []


def test_read_history_refuses_what_is_not_a_list_of_messages(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chat.json"
    for text in ['{"role": "user"}', '[{"role": "system", "content": "x"}]']:
        path.write_text(text)
        with pytest.raises(ValueError, match="not a list of messages"):
            read_history(path)


def test_save_turn_adds_the_question_and_the_answer(tmp_path: Path) -> None:
    path = tmp_path / "chat.json"
    save_turn(path, [], "How long do I have to return a mug?", "60 days.")
    save_turn(path, read_history(path), "And a teapot?", "60 days too.")
    assert read_history(path) == [
        {"role": "user", "content": "How long do I have to return a mug?"},
        {"role": "assistant", "content": "60 days."},
        {"role": "user", "content": "And a teapot?"},
        {"role": "assistant", "content": "60 days too."},
    ]
    assert not path.with_name("chat.json.partial").exists()
