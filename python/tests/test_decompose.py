from pathlib import Path

from docqa.decompose import (
    MOST,
    NEXT,
    SPLIT,
    STEPS,
    VERSION,
    Writer,
    decomposed,
    multi_step,
    next_prompt,
    next_search,
    smaller_questions,
    split_prompt,
    take_turns,
    written_path,
)
from docqa.ingest import Metadata, Passage


def passage(source: str, heading: str) -> Passage:
    return Passage(
        source,
        heading,
        f"Text of {heading}.",
        Metadata("T", "", "", "public"),
    )


def test_split_prompt_is_the_instruction_then_the_question() -> None:
    assert split_prompt("Q?") == f"{SPLIT}\n\nQuestion: Q?"


def test_smaller_questions_one_per_line() -> None:
    text = "Can I return a teapot?\n\nHow long does a gift card last?"
    assert smaller_questions(text, "Q?") == [
        "Can I return a teapot?",
        "How long does a gift card last?",
    ]


def test_smaller_questions_splits_two_on_one_line() -> None:
    text = "Is that a fault? How long do I have to return it?"
    assert smaller_questions(text, "Q?") == [
        "Is that a fault?",
        "How long do I have to return it?",
    ]


def test_smaller_questions_drops_numbers_dashes_and_repeats() -> None:
    text = "1. When is the chat open?\n- When is the chat open?\n2) Phone?"
    assert smaller_questions(text, "Q?") == [
        "When is the chat open?",
        "Phone?",
    ]


def test_smaller_questions_keeps_at_most_three() -> None:
    text = "\n".join(f"Question {number}?" for number in range(5))
    assert len(smaller_questions(text, "Q?")) == MOST == 3


def test_smaller_questions_falls_back_to_the_question() -> None:
    assert smaller_questions("\n \n", "Q?") == ["Q?"]


def test_next_prompt_numbers_the_passages_found() -> None:
    prompt = next_prompt(
        "Q?", [passage("a.md", "One"), passage("b.md", "Two")]
    )
    assert prompt == (
        f"{NEXT}\n\nQuestion: Q?\n\n[1] a.md, One\nText of One.\n\n"
        "[2] b.md, Two\nText of Two."
    )


def test_next_search_is_the_first_line_written() -> None:
    assert next_search("\nCan I return a teapot?\nMore.") == (
        "Can I return a teapot?"
    )
    assert next_search("  ") == ""


def test_next_search_drops_the_label_the_model_copies() -> None:
    # Real answers of Qwen3 1.7B on DocQA's several-documents cases.
    assert next_search("**Question:** Can I buy a new strainer?") == (
        "Can I buy a new strainer?"
    )
    assert next_search("Question: How long is a parcel kept?") == (
        "How long is a parcel kept?"
    )
    assert next_search("**Question:**\nWhat does gift wrap cost?") == (
        "What does gift wrap cost?"
    )


def test_take_turns_gives_each_list_its_best_first() -> None:
    first = [(1, 0.9), (2, 0.8), (3, 0.7)]
    second = [(7, 0.4), (8, 0.3)]
    assert take_turns([first, second]) == [
        (1, 0.9),
        (7, 0.4),
        (2, 0.8),
        (8, 0.3),
        (3, 0.7),
    ]


def test_take_turns_skips_a_passage_already_taken() -> None:
    assert take_turns([[(1, 0.9), (2, 0.5)], [(1, 0.6), (4, 0.2)]]) == [
        (1, 0.9),
        (2, 0.5),
        (4, 0.2),
    ]


def test_take_turns_of_one_list_is_that_list() -> None:
    assert take_turns([[(5, 0.5), (6, 0.1)]]) == [(5, 0.5), (6, 0.1)]


def found_for(text: str) -> list[tuple[int, float]]:
    """A search that finds two passages named by the text's length, so
    each text gets its own list."""
    return [(len(text), 0.9), (len(text) + 100, 0.1)]


def test_decomposed_searches_each_smaller_question(tmp_path: Path) -> None:
    searched: list[str] = []

    def search(text: str) -> list[tuple[int, float]]:
        searched.append(text)
        return found_for(text)

    texts, taken = decomposed(Writer(tmp_path), "Chat and phone?", search)
    assert texts == searched == ["Chat?", "Phone?"]
    assert [number for number, _ in taken] == [5, 6, 105, 106]


def test_decomposed_leaves_a_question_with_one_part(tmp_path: Path) -> None:
    texts, taken = decomposed(Writer(tmp_path), "Chat?", found_for)
    assert texts == ["Chat?"]
    assert taken == found_for("Chat?")


def test_multi_step_reads_then_searches_again(
    tmp_path: Path, splitter_calls: list[tuple[str, str]]
) -> None:
    passages = [passage("a.md", f"Heading {number}") for number in range(200)]
    texts, taken = multi_step(Writer(tmp_path), "Q?", found_for, passages)
    assert len(texts) == STEPS == 2
    assert texts == ["Q?", "Q? (the rest)"]
    assert splitter_calls == [("next", "Q?")]
    assert [number for number, _ in taken] == [2, 13, 102, 113]


def test_multi_step_stops_at_a_search_already_made(
    tmp_path: Path,
) -> None:
    writer = Writer(tmp_path)
    passages = [passage("a.md", f"Heading {number}") for number in range(200)]
    texts, _ = multi_step(writer, "Q?", found_for, passages, steps=1)
    assert texts == ["Q?"]


def test_writer_saves_and_reuses(
    tmp_path: Path, splitter_calls: list[tuple[str, str]]
) -> None:
    writer = Writer(tmp_path)
    assert writer.split("Chat and phone?") == ["Chat?", "Phone?"]
    writer.save()
    again = Writer(tmp_path)
    assert again.split("Chat and phone?") == ["Chat?", "Phone?"]
    assert again.written == 0
    assert splitter_calls == [("split", "Chat and phone?")]


def test_writer_writes_again_after_a_new_version(
    tmp_path: Path, splitter_calls: list[tuple[str, str]]
) -> None:
    writer = Writer(tmp_path)
    writer.split("Chat?")
    writer.save()
    path = written_path(tmp_path, "Qwen/Qwen3-1.7B")
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            f'"version": {VERSION}', f'"version": {VERSION + 1}'
        ),
        encoding="utf-8",
    )
    Writer(tmp_path).split("Chat?")
    assert len(splitter_calls) == 2


def test_writer_saves_nothing_when_nothing_is_new(tmp_path: Path) -> None:
    Writer(tmp_path).save()
    assert not written_path(tmp_path, "Qwen/Qwen3-1.7B").exists()
