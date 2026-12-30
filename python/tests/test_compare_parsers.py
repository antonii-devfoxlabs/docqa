"""The checks on what a parser saved: made by hand here, then the saved
files. No parser runs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "trials"))

import ask_parsed
import compare_parsers
from compare_parsers import SAVED, Check, passes

PAGE = """# Prices

## **Mugs**

|**Item**|**48 to 499**|
|---|---|
|Large mug|4.30|
|Small mug|3.10|

## Delivery

One delivery costs
190 euros.
"""


def check(kind: str, *words: str) -> Check:
    return Check("prices.pdf", kind, list(words))


def test_a_row_needs_its_words_on_one_line_in_order() -> None:
    assert passes(check("row", "Large mug", "4.30"), PAGE)
    assert not passes(check("row", "Large mug", "3.10"), PAGE)
    assert not passes(check("row", "4.30", "Large mug"), PAGE)


def test_a_row_does_not_count_one_word_twice() -> None:
    assert not passes(check("row", "4.30", "4.30"), PAGE)


def test_under_looks_only_below_its_own_heading() -> None:
    assert passes(check("under", "Mugs", "Large mug"), PAGE)
    assert not passes(check("under", "Delivery", "Large mug"), PAGE)
    assert not passes(check("under", "Prices", "Large mug"), PAGE)


def test_a_sentence_may_go_over_two_lines() -> None:
    assert passes(check("sentence", "One delivery costs 190 euros."), PAGE)


def test_absent_fails_when_the_words_are_there() -> None:
    assert not passes(check("absent", "Delivery"), PAGE)
    assert passes(check("absent", "Page 2 of 3"), PAGE)


def test_an_empty_text_fails_absent() -> None:
    assert not passes(check("absent", "Page 2 of 3"), "")
    assert not passes(check("absent", "Page 2 of 3"), " \n\n")


def test_a_file_that_was_not_read_fails_every_check() -> None:
    checks = [Check("notes.xyz", "absent", ["Page 2"])]
    assert compare_parsers.failed("docqa", checks) == checks


def test_every_check_is_about_a_file_that_is_there() -> None:
    for one in compare_parsers.load_checks():
        assert (compare_parsers.REPOSITORY / one.file).is_file()
        assert one.kind in {"row", "under", "sentence", "absent"}
        assert len(one.words) == 2 or one.kind != "under"


def test_docqas_own_files_are_what_its_reader_makes_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = "evals/parsers/kilnworth-prices-2027.pdf"
    kept = compare_parsers.saved_text("docqa", file)
    monkeypatch.setattr(compare_parsers, "SAVED", tmp_path)
    compare_parsers.save_own([file])
    assert compare_parsers.saved_text("docqa", file) == kept


def test_the_repaired_price_list_passes_every_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = SAVED / "repaired" / "kilnworth-prices-2027.pdf.md"
    checks = compare_parsers.load_checks()
    assert compare_parsers.check_file(path, checks) == []
    assert "11 of 11" in capsys.readouterr().out


def test_a_file_without_checks_is_an_error() -> None:
    with pytest.raises(SystemExit, match=r"no checks for notes\.pdf"):
        compare_parsers.check_file(Path("notes.pdf.md"), [])


def test_the_saved_answers_belong_to_the_questions() -> None:
    rows = json.loads(ask_parsed.ANSWERS.read_text("utf-8"))
    asked = {(r["model"], r["parser"], r["question"]) for r in rows}
    assert asked == {
        (model, parser, question)
        for model in ask_parsed.MODELS
        for parser in ask_parsed.PARSERS
        for question in ask_parsed.QUESTIONS
    }


def test_a_price_in_the_wrong_answer_is_not_right() -> None:
    question = "What does a large mug cost if we order 48 to 499?"
    assert ask_parsed.right({"question": question, "answer": "4.30 euros"})
    assert not ask_parsed.right({"question": question, "answer": "16.10"})
