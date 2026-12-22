import json
import math
from pathlib import Path
from typing import cast

import pytest
from sentence_transformers import SentenceTransformer

from docqa import embed
from docqa.compare import Setting
from docqa.evaluate import Case, Label, load_cases
from docqa.ingest import Metadata, Passage
from docqa.misses import CAUSES, Cause, cause_counts, find_misses, load_causes

EVALS = Path(__file__).parents[2] / "evals"
PUBLIC = Metadata("Shipping", "", "", "public")
STAFF = Metadata("Staff handbook", "", "", "staff")


def write_causes(path: Path, records: list[dict[str, object]]) -> Path:
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_load_causes_reads_each_record_by_question(tmp_path: Path) -> None:
    path = write_causes(
        tmp_path / "causes.json",
        [
            {
                "question": "Do you deliver to Brazil?",
                "causes": ["passage"],
                "note": "The passage names regions, not countries.",
            }
        ],
    )
    causes = load_causes(path)
    assert list(causes) == ["Do you deliver to Brazil?"]
    assert causes["Do you deliver to Brazil?"].causes == ["passage"]


@pytest.mark.parametrize(
    ("causes", "message"),
    [
        (["typo"], "no cause typo (the causes are: label, question"),
        ([], "no cause for: Brazil?"),
    ],
)
def test_load_causes_refuses_a_cause_it_does_not_know(
    tmp_path: Path, causes: list[str], message: str
) -> None:
    path = write_causes(
        tmp_path / "causes.json",
        [{"question": "Brazil?", "causes": causes, "note": ""}],
    )
    with pytest.raises(ValueError, match=message.replace("(", r"\(")):
        load_causes(path)


def test_load_causes_refuses_a_question_written_down_twice(
    tmp_path: Path,
) -> None:
    record: dict[str, object] = {
        "question": "Brazil?",
        "causes": ["passage"],
        "note": "",
    }
    path = write_causes(tmp_path / "causes.json", [record, record])
    with pytest.raises(ValueError, match="written down twice: Brazil"):
        load_causes(path)


def test_cause_counts_counts_a_miss_once_for_each_cause() -> None:
    causes = [
        Cause("a", ["passage"], ""),
        Cause("b", ["question", "passage"], ""),
        Cause("c", ["model"], ""),
        Cause("d", ["model"], ""),
    ]
    # Most first; passage and model tie, so CAUSES decides: passage first.
    assert cause_counts(causes) == {"passage": 2, "model": 2, "question": 1}


def test_cause_counts_of_nothing_is_empty() -> None:
    assert cause_counts([]) == {}


def test_docqa_causes_name_cases_you_tune_on_only() -> None:
    causes = load_causes(EVALS / "causes.json")
    tuning = {
        case.question
        for name in ("questions.json", "synthetic.json")
        for case in load_cases(EVALS / name)
    }
    held_out = {case.question for case in load_cases(EVALS / "held_out.json")}
    assert set(causes) <= tuning
    # Reading a held-out miss would make it a case you tune on.
    assert not set(causes) & held_out
    assert all(cause.note for cause in causes.values())
    assert all(
        name in CAUSES for cause in causes.values() for name in cause.causes
    )


class AngleModel:
    """Stands in for an embedding model: each text gets a vector at its own
    angle from the question's, so the closer the angle, the higher the
    cosine. The angle is read from the text's heading."""

    prompts: dict[str, str] = {}

    def __init__(self, angles: dict[str, float]) -> None:
        self.angles = angles

    def vector(self, degrees: float) -> list[float]:
        radians = math.radians(degrees)
        return [math.cos(radians), math.sin(radians)]

    def encode_document(self, texts: list[str]) -> list[list[float]]:
        return [
            self.vector(self.angles[text.split("\n")[0]]) for text in texts
        ]

    def encode_query(self, texts: list[str]) -> list[list[float]]:
        return [self.vector(0.0) for _ in texts]


def five_passages() -> list[Passage]:
    return [
        Passage("shipping.html", heading, f"Text of {heading}.", PUBLIC)
        for heading in ["Charges", "Times", "Pickup", "Address", "Countries"]
    ]


def case(question: str, heading: str, reader: str = "customer") -> Case:
    return Case(
        question, "plain", reader, [Label("shipping.html", heading, "")], []
    )


@pytest.fixture
def angles(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    """The angle of each heading's vector from the question's: Charges is
    closest, Countries furthest."""
    found = {
        "Charges": 10.0,
        "Times": 20.0,
        "Pickup": 30.0,
        "Address": 40.0,
        "Countries": 50.0,
        "Holidays": 5.0,
    }
    monkeypatch.setattr(
        embed,
        "load_model",
        lambda name="": cast(SentenceTransformer, AngleModel(found)),
    )
    return found


WHOLE = Setting("whole", "whole passages", "passages", "angle-model")


@pytest.mark.usefixtures("angles")
def test_find_misses_leaves_out_a_case_found_in_the_first_three(
    tmp_path: Path,
) -> None:
    cases = [case("How much?", "Pickup")]
    assert find_misses(WHOLE, cases, five_passages(), tmp_path) == []


@pytest.mark.usefixtures("angles")
def test_a_miss_says_where_its_passage_came_and_what_came_first(
    tmp_path: Path,
) -> None:
    [miss] = find_misses(
        WHOLE, [case("Brazil?", "Countries")], five_passages(), tmp_path
    )
    assert miss.place == 5
    assert [hit.passage.heading for hit in miss.results] == [
        "Charges",
        "Times",
        "Pickup",
    ]
    assert miss.results[0].score == pytest.approx(math.cos(math.radians(10)))
    assert miss.labelled.passage.heading == "Countries"
    assert miss.labelled.place == 5
    assert miss.labelled.score == pytest.approx(math.cos(math.radians(50)))


@pytest.mark.usefixtures("angles")
def test_a_customer_miss_never_counts_a_staff_passage(tmp_path: Path) -> None:
    # Holidays is the closest of all, but a customer may not read it: it
    # takes no place in the customer's list.
    passages = [
        *five_passages(),
        Passage("staff-handbook.md", "Holidays", "Text.", STAFF),
    ]
    [customer] = find_misses(
        WHOLE, [case("Brazil?", "Countries")], passages, tmp_path
    )
    assert customer.labelled.place == 5
    assert all(
        hit.passage.meta.access == "public" for hit in customer.results
    )
    [staff] = find_misses(
        WHOLE, [case("Brazil?", "Countries", "staff")], passages, tmp_path
    )
    assert staff.results[0].passage.heading == "Holidays"
    assert staff.labelled.place == 6
    assert staff.place == 6


def test_a_passage_past_the_first_ten_has_no_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    headings = [f"Part {number}" for number in range(1, 13)]
    found = {heading: 5.0 * number for number, heading in enumerate(headings)}
    monkeypatch.setattr(
        embed,
        "load_model",
        lambda name="": cast(SentenceTransformer, AngleModel(found)),
    )
    passages = [
        Passage("shipping.html", heading, f"Text of {heading}.", PUBLIC)
        for heading in headings
    ]
    [miss] = find_misses(
        WHOLE, [case("Brazil?", "Part 12")], passages, tmp_path
    )
    assert miss.place is None
    assert miss.labelled.place == 12
