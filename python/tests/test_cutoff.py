from pathlib import Path

from docqa.cutoff import FLOOR, MOST, SHARE, cut, cut_scores
from docqa.evaluate import Case, Label, load_cases, load_unanswerable
from docqa.ingest import Metadata, Passage

EVALS = Path(__file__).parents[2] / "evals"


def test_cut_keeps_passages_near_the_best_one() -> None:
    ranked = [(4, 0.9), (7, 0.5), (2, 0.04), (9, 0.01)]
    # 0.05 of the best, 0.9, is 0.045: 0.04 is below it.
    assert cut(ranked, most=5, share=0.05, floor=0.001) == [
        (4, 0.9),
        (7, 0.5),
    ]


def test_cut_keeps_every_passage_of_a_low_but_even_list() -> None:
    # Brazil's shape: every score is low, but the right passage is close
    # to the best one, so the share keeps it.
    ranked = [(96, 0.0042), (88, 0.0034), (94, 0.0012)]
    assert cut(ranked, most=5, share=0.05, floor=0.001) == ranked


def test_cut_keeps_nothing_when_the_best_is_below_the_floor() -> None:
    assert cut([(1, 0.0008), (2, 0.0004)], floor=0.001) == []


def test_cut_keeps_a_score_equal_to_the_floor_and_the_share() -> None:
    ranked = [(1, 0.02), (2, 0.001)]
    assert cut(ranked, most=5, share=0.05, floor=0.001) == ranked


def test_cut_keeps_at_most_most() -> None:
    ranked = [(number, 0.9) for number in range(1, 9)]
    assert len(cut(ranked, most=5)) == 5


def test_cut_of_nothing_is_nothing() -> None:
    assert cut([]) == []


def test_docqa_numbers_are_the_ones_set_on_the_tuning_cases() -> None:
    assert (MOST, SHARE, FLOOR) == (5, 0.05, 0.001)


def passage(heading: str) -> Passage:
    return Passage(
        "a.md", heading, "Some text.", Metadata("A", "", "", "public")
    )


def test_cut_scores_counts_found_passages_and_empty_questions() -> None:
    passages = [passage("One"), passage("Two")]
    asked = Case("Q?", "plain", "customer", [Label("a.md", "Two", "")], [])
    other = Case("R?", "plain", "customer", [Label("a.md", "One", "")], [])
    scores = cut_scores(
        "floor 0.001",
        [(asked, [(2, 0.9), (1, 0.1)]), (other, [])],
        [[], [(1, 0.5)], []],
        passages,
    )
    assert scores.found == 1
    assert scores.passages == 1.0
    assert scores.answered_none == ["R?"]
    assert scores.unanswered_none == 2


def test_unanswerable_questions_load_with_no_passages(tmp_path: Path) -> None:
    path = tmp_path / "no_answer.json"
    path.write_text(
        '[{"question": "Do you sell coffee beans?"},'
        ' {"question": "Holiday pay?", "reader": "staff"}]'
    )
    loaded = load_unanswerable(path)
    assert [case.question for case in loaded] == [
        "Do you sell coffee beans?",
        "Holiday pay?",
    ]
    assert [case.reader for case in loaded] == ["customer", "staff"]
    assert all(not case.passages and not case.must for case in loaded)


def test_docqa_questions_with_no_answer_are_no_labelled_case() -> None:
    unanswerable = [
        case.question for case in load_unanswerable(EVALS / "no_answer.json")
    ]
    labelled = {
        case.question
        for name in ("questions.json", "synthetic.json", "held_out.json")
        for case in load_cases(EVALS / name)
    }
    assert len(unanswerable) == 20
    assert len(set(unanswerable)) == len(unanswerable)
    assert not set(unanswerable) & labelled
