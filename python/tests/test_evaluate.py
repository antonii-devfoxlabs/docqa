import hashlib
import json
import math
from pathlib import Path

from helpers import read_all

from docqa.evaluate import (
    KINDS,
    SEVERAL,
    Case,
    Label,
    RankScores,
    kind_counts,
    labelled,
    load_cases,
    matches,
    ndcg_at,
    near_copies,
    outdated,
    precision_at,
    problems,
    rank_scores,
    ranks,
    recall_at,
    reciprocal_rank,
    right,
    search_found,
    verdict,
    word_overlap,
)
from docqa.ingest import Metadata, Passage, without_duplicates

REPOSITORY = Path(__file__).parents[2]
EVALS = REPOSITORY / "evals"
META = Metadata("Returns policy", "2026-12-01", "", "public")
STAFF = Metadata("Staff handbook", "2025-02-10", "", "staff")
UNUSED = Passage("returns-policy.md", "Unused items", "60 days.", META)
SALE = Passage("returns-policy.md", "Sale items", "30 days.", META)
BROKEN = Passage("returns-policy.md", "Broken items", "14 days.", META)
HOLIDAYS = Passage("staff-handbook.md", "Holidays", "25 days.", STAFF)
TALK = "Live from the workshop: your questions"
GLAZE = Passage("workshop-live-qa.md", TALK, "It is free of\nlead.", META)
KILN = Passage("workshop-live-qa.md", TALK, "It gets to 1,240 C.", META)
STORE = [SALE, UNUSED, BROKEN, HOLIDAYS, GLAZE, KILN]


def label(source: str, heading: str, quote: str = "") -> Label:
    return Label(source=source, heading=heading, quote=quote)


def case(
    question: str,
    passages: list[Label],
    kind: str = "plain",
    reader: str = "customer",
) -> Case:
    return Case(question, kind, reader, passages, must=[])


CASE = case(
    "How long can I send a mug back?",
    [label("returns-policy.md", "Unused items")],
    kind="reworded",
)


def test_a_case_is_read_with_its_kind_and_labels(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    item = {
        "question": "Is the blue glaze safe to drink from?",
        "kind": "transcript",
        "reader": "staff",
        "passages": [
            {
                "source": "workshop-live-qa.md",
                "heading": TALK,
                "quote": "lead",
            }
        ],
        "must": ["lead"],
    }
    path.write_text(json.dumps([item]), encoding="utf-8")
    assert load_cases(path) == [
        Case(
            question="Is the blue glaze safe to drink from?",
            kind="transcript",
            reader="staff",
            passages=[label("workshop-live-qa.md", TALK, "lead")],
            must=["lead"],
        )
    ]


def test_a_label_without_a_quote_gets_an_empty_one(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    item = {
        "question": "Q?",
        "kind": "plain",
        "passages": [{"source": "returns-policy.md", "heading": "Sale"}],
        "must": [],
    }
    path.write_text(json.dumps([item]), encoding="utf-8")
    [loaded] = load_cases(path)
    assert loaded.reader == "customer"
    assert loaded.passages == [label("returns-policy.md", "Sale", "")]


def test_a_quote_picks_one_passage_under_a_shared_heading() -> None:
    glaze = label("workshop-live-qa.md", TALK, "free of lead")
    assert matches(GLAZE, glaze)
    assert not matches(KILN, glaze)


def test_a_label_without_a_quote_matches_every_passage_of_its_heading() -> (
    None
):
    talk = label("workshop-live-qa.md", TALK)
    assert matches(GLAZE, talk)
    assert matches(KILN, talk)


def test_a_quote_matches_across_a_line_break_in_the_file() -> None:
    assert matches(GLAZE, label("workshop-live-qa.md", TALK, "free of lead"))


def test_labelled_gives_the_passages_the_case_names() -> None:
    assert labelled(STORE, CASE) == [UNUSED]


def test_search_found_it_when_any_result_is_a_named_passage() -> None:
    assert search_found(CASE, [SALE, UNUSED, BROKEN])


def test_search_missed_it_when_no_result_is_a_named_passage() -> None:
    assert not search_found(CASE, [SALE, BROKEN])


EXTRA = [
    Passage("returns-policy.md", f"Other {number}", "No.", META)
    for number in range(8)
]
# Two passages answer it: the sale items rule and the broken items rule.
TWO = case(
    "A sale mug arrived broken. Can I send it back?",
    [
        label("returns-policy.md", "Sale items"),
        label("returns-policy.md", "Broken items"),
    ],
)
# Search put the two labelled passages third and fourth.
THIRD_AND_FOURTH = [UNUSED, EXTRA[0], SALE, BROKEN, *EXTRA[1:7]]


def test_ranks_are_the_places_of_the_labelled_passages_from_1() -> None:
    assert ranks(TWO, THIRD_AND_FOURTH) == [3, 4]
    assert ranks(CASE, [SALE, BROKEN]) == []


def test_recall_counts_the_labels_found_in_the_first_k() -> None:
    assert recall_at(TWO, THIRD_AND_FOURTH, 1) == 0.0
    assert recall_at(TWO, THIRD_AND_FOURTH, 3) == 0.5
    assert recall_at(TWO, THIRD_AND_FOURTH, 10) == 1.0


def test_precision_counts_the_right_results_among_the_first_k() -> None:
    assert precision_at(TWO, THIRD_AND_FOURTH, 3) == 1 / 3
    assert precision_at(TWO, THIRD_AND_FOURTH, 4) == 0.5
    assert precision_at(TWO, THIRD_AND_FOURTH, 10) == 0.2


def test_precision_divides_by_k_when_search_returns_fewer() -> None:
    assert precision_at(CASE, [UNUSED], 3) == 1 / 3


def test_reciprocal_rank_is_one_over_the_first_place_or_zero() -> None:
    assert reciprocal_rank(CASE, [UNUSED, SALE]) == 1.0
    assert reciprocal_rank(TWO, THIRD_AND_FOURTH) == 1 / 3
    assert reciprocal_rank(CASE, [SALE, BROKEN]) == 0.0


def test_ndcg_is_one_for_every_label_at_the_top() -> None:
    assert ndcg_at(TWO, [SALE, BROKEN, UNUSED], 3) == 1.0
    assert ndcg_at(TWO, [BROKEN, SALE, UNUSED], 3) == 1.0


def test_ndcg_discounts_a_label_by_the_log_of_its_place() -> None:
    # (1/log2(4) + 1/log2(5)) / (1/log2(2) + 1/log2(3))
    assert round(ndcg_at(TWO, THIRD_AND_FOURTH, 10), 4) == 0.5706
    # Only the third place is in the first 3: 0.5 / 1.6309.
    assert round(ndcg_at(TWO, THIRD_AND_FOURTH, 3), 4) == 0.3066


def test_ndcg_with_one_label_wants_it_first() -> None:
    assert ndcg_at(CASE, [UNUSED, SALE, BROKEN], 3) == 1.0
    assert ndcg_at(CASE, [SALE, BROKEN, UNUSED], 3) == 0.5
    assert ndcg_at(CASE, [SALE, BROKEN], 3) == 0.0


def test_rank_scores_average_every_case_once() -> None:
    scores = rank_scores(
        [(CASE, [SALE, UNUSED, BROKEN]), (TWO, THIRD_AND_FOURTH)],
        cutoffs=(1, 3),
    )
    assert scores == RankScores(
        recall={1: 0.0, 3: 0.75},
        precision={1: 0.0, 3: 1 / 3},
        ndcg={
            1: 0.0,
            # The first case: its label second. The second: one label
            # third, out of two.
            3: (1 / math.log2(3) + 0.5 / (1 + 1 / math.log2(3))) / 2,
        },
        mrr=(1 / 2 + 1 / 3) / 2,
    )


def test_rank_scores_of_no_cases_are_zero() -> None:
    assert rank_scores([], cutoffs=(1,)) == RankScores(
        recall={1: 0.0}, precision={1: 0.0}, ndcg={1: 0.0}, mrr=0.0
    )


def test_a_passage_from_another_file_with_the_same_heading_is_a_miss() -> (
    None
):
    other = Passage("harbour-range.md", "Unused items", "60 days.", META)
    assert not search_found(CASE, [other])


def test_a_well_labelled_case_has_no_problems() -> None:
    glaze = case("Safe?", [label("workshop-live-qa.md", TALK, "lead")])
    assert problems([CASE, glaze], STORE) == []


def test_problems_names_a_label_that_matches_no_passage() -> None:
    wrong = case("Q?", [label("returns-policy.md", "Unused")])
    assert problems([wrong], STORE) == [
        "no passage returns-policy.md, Unused for: Q?"
    ]


def test_problems_asks_for_a_quote_when_a_label_matches_two() -> None:
    talk = case("Safe?", [label("workshop-live-qa.md", TALK)])
    assert problems([talk], STORE) == [
        f"2 passages match workshop-live-qa.md, {TALK}; "
        "add a quote for: Safe?"
    ]


def test_problems_names_a_label_its_reader_may_not_read() -> None:
    holidays = case("Holidays?", [label("staff-handbook.md", "Holidays")])
    assert problems([holidays], STORE) == [
        "a customer may not read staff-handbook.md, Holidays: Holidays?"
    ]
    as_staff = case(
        "Holidays?", [label("staff-handbook.md", "Holidays")], reader="staff"
    )
    assert problems([as_staff], STORE) == []


def test_problems_names_an_unknown_kind_and_reader_and_no_label() -> None:
    assert problems([case("A?", [], kind="tricky")], STORE) == [
        "no kind tricky: A?",
        "no passages named for: A?",
    ]
    assert problems([case("B?", [], reader="stockist")], STORE) == [
        "no reader stockist: B?"
    ]


def test_problems_names_a_question_asked_twice() -> None:
    assert problems([CASE, CASE], STORE) == [
        "asked twice: How long can I send a mug back?"
    ]


def test_kind_counts_shows_a_kind_with_no_case_as_zero() -> None:
    counts = kind_counts([CASE, CASE])
    assert list(counts) == list(KINDS)
    assert counts["reworded"] == 2
    assert counts["plain"] == 0


def test_an_answer_is_right_when_it_matches_every_pattern() -> None:
    led = Case("Q?", "plain", "customer", [], ["LED", "10 ?(W|watts)"])
    assert right("Use an LED bulb of up to 10 watts [1].", led)
    assert not right("Use an LED bulb [1].", led)


def test_patterns_ignore_case() -> None:
    dishwasher = Case("Q?", "plain", "customer", [], ["\\byes\\b"])
    assert right("Yes, it is safe in the dishwasher [1].", dishwasher)


def test_an_answer_from_the_old_page_is_outdated() -> None:
    returns = Case("Q?", "conflict", "customer", [], ["60 days"], ["30 days"])
    assert outdated("You have 30 days [1].", returns)
    assert not outdated("You have 60 days [1].", returns)
    # Right beats old: both facts in one answer still give the new one.
    assert not outdated("Once 30 days, now 60 days [1].", returns)
    assert not outdated("I don't know.", returns)
    # A case with no old patterns has no old answer.
    plain = Case("Q?", "plain", "customer", [], ["60 days"])
    assert plain.old == []
    assert not outdated("You have 30 days [1].", plain)


def test_a_case_reads_its_old_patterns_when_it_has_them(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.json"
    item = {"question": "Q?", "kind": "conflict", "passages": []}
    path.write_text(
        json.dumps(
            [
                {**item, "must": ["60 days"], "old": ["30 days"]},
                {**item, "must": ["60 days"]},
            ]
        )
    )
    first, second = load_cases(path)
    assert first.old == ["30 days"]
    assert second.old == []


def test_each_verdict_names_the_half_that_failed() -> None:
    assert verdict(True, True) == "works"
    assert verdict(True, False) == "model failed"
    assert verdict(False, False) == "search missed"
    assert verdict(False, True) == "right without it"


def test_word_overlap_is_shared_words_over_all_words() -> None:
    # Without stop words: {long, take, make, one, teapot} and
    # {long, take, make, teapot} share four of five.
    first = "How long does it take to make one teapot?"
    second = "How long does it take to make a teapot?"
    assert word_overlap(first, second) == 0.8
    assert word_overlap("Is it?", "Can I?") == 0.0


def tuning_and_held(
    questions: list[str],
) -> tuple[list[Case], list[Case]]:
    label_ = [label("returns-policy.md", "Unused items")]
    return [case(questions[0], label_)], [
        case(question, label_) for question in questions[1:]
    ]


def test_near_copies_catches_a_pair_by_words_alone() -> None:
    tuning, held = tuning_and_held(
        [
            "How long does it take to make one teapot?",
            "How long does it take to make a teapot?",
        ]
    )
    vectors = {
        tuning[0].question: [1.0, 0.0],
        held[0].question: [0.0, 1.0],
    }
    [copy] = near_copies(tuning, held, vectors)
    assert (copy.words, copy.meaning) == (0.8, 0.0)


def test_near_copies_catches_a_pair_by_meaning_alone() -> None:
    tuning, held = tuning_and_held(
        ["Can the lamp shades be used outside?", "Is a shade fine outdoors?"]
    )
    vectors = {
        tuning[0].question: [1.0, 0.0],
        held[0].question: [0.96, 0.28],
    }
    [copy] = near_copies(tuning, held, vectors)
    assert copy.words == 0.0
    assert round(copy.meaning, 2) == 0.96


def test_near_copies_lets_different_questions_pass() -> None:
    tuning, held = tuning_and_held(
        ["How long can I send a mug back?", "Who pays the postage?"]
    )
    vectors = {
        tuning[0].question: [1.0, 0.0],
        held[0].question: [0.8, 0.6],
    }
    assert near_copies(tuning, held, vectors) == []


def test_near_copies_leaves_the_same_question_to_the_twice_check() -> None:
    question = "Who pays the postage?"
    tuning, held = tuning_and_held([question, question])
    assert near_copies(tuning, held, {question: [1.0, 0.0]}) == []


# The real set: both files, against the real documents.


def real_passages() -> list[Passage]:
    passages, _ = without_duplicates(read_all(REPOSITORY / "documents"))
    return passages


def test_every_case_in_both_files_has_no_problems() -> None:
    passages = real_passages()
    for name in ["questions.json", "held_out.json"]:
        assert problems(load_cases(EVALS / name), passages) == [], name


def test_the_several_documents_cases_have_no_problems() -> None:
    cases = load_cases(EVALS / "several.json")
    assert problems(cases, real_passages()) == []
    assert {case.kind for case in cases} == {SEVERAL}
    # Every case needs more than one passage, every one of them.
    assert all(len(case.passages) > 1 for case in cases)


def test_several_documents_is_a_kind_of_its_own() -> None:
    assert SEVERAL not in KINDS
    several = case("C?", [CASE.passages[0]], kind=SEVERAL)
    assert not any("no kind" in found for found in problems([several], STORE))


def test_every_kind_has_cases_in_both_files() -> None:
    for name in ["questions.json", "held_out.json"]:
        counts = kind_counts(load_cases(EVALS / name))
        assert all(counts[kind] > 0 for kind in KINDS), name


def test_no_question_is_in_both_files() -> None:
    main = {case.question for case in load_cases(EVALS / "questions.json")}
    held_out = load_cases(EVALS / "held_out.json")
    assert [case.question for case in held_out if case.question in main] == []


def test_the_held_out_part_is_unchanged() -> None:
    # The held-out cases are run, never tuned on. Changing one means
    # changing this fingerprint on purpose, in the same commit.
    data = (EVALS / "held_out.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == HELD_OUT_FINGERPRINT


HELD_OUT_FINGERPRINT = (
    "9cf4fe8f3535a5e416aa6c1f9d92631e239dce38b7ac18b636125926232a7736"
)
