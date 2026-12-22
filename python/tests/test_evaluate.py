import json
from pathlib import Path

from helpers import read_all

from docqa.evaluate import (
    Case,
    labelled,
    load_cases,
    right,
    search_found,
    verdict,
)
from docqa.ingest import Metadata, Passage

REPOSITORY = Path(__file__).parents[2]
META = Metadata("Returns policy", "2026-12-01", "", "public")
UNUSED = Passage("returns-policy.md", "Unused items", "60 days.", META)
SALE = Passage("returns-policy.md", "Sale items", "30 days.", META)
BROKEN = Passage("returns-policy.md", "Broken items", "14 days.", META)
CASE = Case(
    question="How long can I send a mug back?",
    reader="customer",
    passages=[("returns-policy.md", "Unused items")],
    must=["60 days"],
)


def test_a_case_is_read_with_its_passages_as_file_and_heading(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.json"
    item = {
        "question": "How many days of holiday do I get?",
        "reader": "staff",
        "passages": [{"source": "staff-handbook.md", "heading": "Holidays"}],
        "must": ["25 days"],
    }
    path.write_text(json.dumps([item]), encoding="utf-8")
    assert load_cases(path) == [
        Case(
            question="How many days of holiday do I get?",
            reader="staff",
            passages=[("staff-handbook.md", "Holidays")],
            must=["25 days"],
        )
    ]


def test_a_case_without_a_reader_is_asked_by_a_customer(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.json"
    item = {"question": "Q?", "passages": [], "must": []}
    path.write_text(json.dumps([item]), encoding="utf-8")
    assert load_cases(path)[0].reader == "customer"


def test_labelled_gives_the_passages_the_case_names() -> None:
    assert labelled([SALE, UNUSED, BROKEN], CASE) == [UNUSED]


def test_search_found_it_when_any_result_is_a_named_passage() -> None:
    assert search_found(CASE, [SALE, UNUSED, BROKEN])


def test_search_missed_it_when_no_result_is_a_named_passage() -> None:
    assert not search_found(CASE, [SALE, BROKEN])


def test_a_passage_from_another_file_with_the_same_heading_is_a_miss() -> (
    None
):
    other = Passage("harbour-range.md", "Unused items", "60 days.", META)
    assert not search_found(CASE, [other])


def test_an_answer_is_right_when_it_matches_every_pattern() -> None:
    case = Case("Q?", "customer", [], ["LED", "10 ?(W|watts)"])
    assert right("Use an LED bulb of up to 10 watts [1].", case)
    assert not right("Use an LED bulb [1].", case)


def test_patterns_ignore_case() -> None:
    case = Case("Q?", "customer", [], ["\\byes\\b"])
    assert right("Yes, it is safe in the dishwasher [1].", case)


def test_each_verdict_names_the_half_that_failed() -> None:
    assert verdict(True, True) == "works"
    assert verdict(True, False) == "model failed"
    assert verdict(False, False) == "search missed"
    assert verdict(False, True) == "right without it"


def test_every_case_in_the_question_file_names_real_passages() -> None:
    passages = read_all(REPOSITORY / "documents")
    for case in load_cases(REPOSITORY / "evals" / "questions.json"):
        assert len(labelled(passages, case)) == len(case.passages), (
            case.question
        )
