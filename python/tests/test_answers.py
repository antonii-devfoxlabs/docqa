import json
from pathlib import Path

import pytest

from docqa import answers
from docqa.answers import (
    DECLINE,
    PARTS,
    STRICT,
    SYSTEM,
    WAY_OUT,
    Answerer,
    Counts,
    build_messages,
    count,
    declined,
)
from docqa.evaluate import Case
from docqa.generate import INSTRUCTION, build_prompt
from docqa.ingest import Metadata, Passage

META = Metadata("Returns policy", "2026-12-01", "", "public")
FOUND = [
    Passage("returns-policy.md", "Unused items", "Within 60 days.", META),
]


def case(question: str, must: list[str]) -> Case:
    return Case(question, "plain", "customer", [], must)


def test_docqa_sends_the_same_prompt_as_docqa_ask() -> None:
    system, message = build_messages("docqa", "How long?", FOUND)
    assert system == ""
    assert message == build_prompt("How long?", FOUND)


def test_none_sends_the_passages_and_the_question_only() -> None:
    system, message = build_messages("none", "How long?", FOUND)
    assert system == ""
    assert message.startswith("[1] returns-policy.md, Returns policy")
    assert message.endswith("Question: How long?")


def test_no_way_out_leaves_out_only_the_way_out() -> None:
    _, message = build_messages("no-way-out", "How long?", FOUND)
    assert DECLINE not in message
    assert "write the number of its passage" in message


def test_strict_keeps_the_way_out_and_forbids_conclusions() -> None:
    _, message = build_messages("strict", "How long?", FOUND)
    assert message.startswith(STRICT)
    assert "do not draw any conclusion" in STRICT
    assert STRICT.endswith(
        INSTRUCTION.removeprefix(
            "Answer the question from the passages below."
        )
    )


def test_system_moves_the_rules_out_of_the_message() -> None:
    system, message = build_messages("system", "How long?", FOUND)
    assert system == SYSTEM
    assert "passages in the message" in system
    assert "below" not in system
    assert message == build_messages("none", "How long?", FOUND)[1]


def test_declined_finds_only_the_exact_words() -> None:
    assert declined("I don't know.")
    assert not declined("The passages do not say.")


def test_count_counts_right_answers_and_refusals() -> None:
    cases = [case("How long?", ["60 days"]), case("Brazil?", ["Europe"])]
    counts = count(["Within 60 days [1].", "I don't know."], cases)
    assert counts == Counts(questions=2, right=1, declined=1)


def test_count_leaves_right_out_when_a_case_has_no_patterns() -> None:
    cases = [case("Coffee beans?", []), case("Candles?", [])]
    counts = count(["I don't know.", "Yes [1]."], cases)
    assert counts == Counts(questions=2, right=None, declined=1)


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """No model is loaded: the answer names the system prompt's first
    word. Every (system, message) the model was asked is kept."""
    calls: list[tuple[str, str]] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        calls.append((system, prompt))
        return f"Answer after {system.split(' ')[0] or 'nothing'}."

    monkeypatch.setattr(answers, "load_splitter", lambda name="": None)
    monkeypatch.setattr(answers, "reply", reply)
    return calls


def test_answers_are_written_once_and_saved(
    tmp_path: Path, written: list[tuple[str, str]]
) -> None:
    first = Answerer(tmp_path)
    assert first.answer("Rules.", "Question: A?") == "Answer after Rules.."
    assert first.answer("Rules.", "Question: A?") == "Answer after Rules.."
    first.save()
    second = Answerer(tmp_path)
    assert second.answer("Rules.", "Question: A?") == "Answer after Rules.."
    assert written == [("Rules.", "Question: A?")]


def test_another_system_prompt_is_another_answer(
    tmp_path: Path, written: list[tuple[str, str]]
) -> None:
    answerer = Answerer(tmp_path)
    answerer.answer("Rules.", "Question: A?")
    answerer.answer("", "Rules.\n\nQuestion: A?")
    assert len(written) == 2


def test_answers_from_another_version_are_written_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    written: list[tuple[str, str]],
) -> None:
    first = Answerer(tmp_path)
    first.answer("", "Question: A?")
    first.save()
    monkeypatch.setattr(answers, "VERSION", answers.VERSION + 1)
    Answerer(tmp_path).answer("", "Question: A?")
    assert len(written) == 2


def test_nothing_new_writes_no_file(tmp_path: Path) -> None:
    Answerer(tmp_path).save()
    assert not (tmp_path / ".docqa").exists()


def test_saved_answers_name_their_model(
    tmp_path: Path, written: list[tuple[str, str]]
) -> None:
    answerer = Answerer(tmp_path, "Qwen/Qwen3-1.7B")
    answerer.answer("", "Question: A?")
    answerer.save()
    saved = tmp_path / ".docqa" / "answers" / "Qwen--Qwen3-1.7B.json"
    stored = json.loads(saved.read_text(encoding="utf-8"))
    assert stored["made_by"]["generator"] == "Qwen/Qwen3-1.7B"


def test_unload_saves_and_lets_go_of_the_model(
    tmp_path: Path,
    written: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(answers, "load_splitter", lambda name="": ("t", "m"))
    answerer = Answerer(tmp_path, "Qwen/Qwen3-1.7B")
    answerer.answer("", "Question: A?")
    assert answerer.generator is not None
    answerer.unload()
    assert answerer.generator is None
    saved = tmp_path / ".docqa" / "answers" / "Qwen--Qwen3-1.7B.json"
    assert saved.is_file()
    # A later question loads the model again.
    answerer.answer("", "Question: B?")
    assert answerer.generator is not None
    assert len(written) == 2


def test_parts_swaps_the_way_out_for_one_per_part() -> None:
    _, message = build_messages("parts", "How long?", FOUND)
    assert WAY_OUT not in message
    assert PARTS in message
    assert message.replace(PARTS, WAY_OUT) == build_prompt("How long?", FOUND)
