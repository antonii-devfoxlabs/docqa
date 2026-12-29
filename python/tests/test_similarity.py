import math
import sys
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
from sentence_transformers import SentenceTransformer

from docqa import embed as embed_module
from docqa.cli import main
from docqa.similarity import (
    cosine,
    distance,
    dot,
    length,
    nearest,
    normalize,
)

QUESTION = [1.0, 0.0]  # the hand-made map: returns words, delivery words
LONG_RETURNS = [3.0, 0.0]  # the same direction, three times as long
MIXED = [1.0, 1.0]  # half returns, half delivery
DELIVERY = [0.0, 2.0]  # delivery only


def test_dot_multiplies_number_by_number_and_adds_up() -> None:
    assert dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 32.0


def test_length_is_the_square_root_of_the_dot_with_itself() -> None:
    assert length([3.0, 4.0]) == 5.0


def test_cosine_is_1_for_one_direction_whatever_the_lengths() -> None:
    assert cosine(QUESTION, LONG_RETURNS) == 1.0


def test_cosine_is_0_at_a_right_angle_and_minus_1_opposite() -> None:
    assert cosine(QUESTION, DELIVERY) == 0.0
    assert cosine(QUESTION, [-2.0, 0.0]) == -1.0


def test_distance_is_the_straight_line_between_the_points() -> None:
    assert distance([0.0, 0.0], [3.0, 4.0]) == 5.0
    assert distance(MIXED, MIXED) == 0.0


def test_vectors_of_two_lengths_cannot_be_measured() -> None:
    with pytest.raises(ValueError):
        dot([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        distance([1.0, 2.0], [1.0, 2.0, 3.0])


def test_the_three_measures_disagree_when_lengths_differ() -> None:
    passages = [LONG_RETURNS, MIXED, DELIVERY]
    by_cosine = [cosine(QUESTION, passage) for passage in passages]
    by_dot = [dot(QUESTION, passage) for passage in passages]
    by_distance = [distance(QUESTION, passage) for passage in passages]
    assert by_cosine.index(max(by_cosine)) == 0
    assert by_dot == [3.0, 1.0, 0.0]
    # The nearest point is the mixed passage, not the returns one.
    assert by_distance.index(min(by_distance)) == 1


def test_for_vectors_of_length_1_the_measures_agree() -> None:
    first = [0.6, 0.8]
    second = [1.0, 0.0]
    assert dot(first, second) == pytest.approx(cosine(first, second))
    assert distance(first, second) == pytest.approx(
        math.sqrt(2 - 2 * cosine(first, second))
    )


def test_normalize_keeps_the_direction_and_sets_length_1() -> None:
    assert normalize([3.0, 4.0]) == [0.6, 0.8]
    assert normalize(LONG_RETURNS) == QUESTION
    assert length(normalize(MIXED)) == pytest.approx(1.0)


def test_after_normalizing_the_three_measures_agree() -> None:
    # Before, the dot product put the long returns arrow far ahead and
    # the distance put the mixed passage first (the test above).
    passages = [
        normalize(vector) for vector in [LONG_RETURNS, MIXED, DELIVERY]
    ]
    by_cosine = [cosine(QUESTION, passage) for passage in passages]
    by_dot = [dot(QUESTION, passage) for passage in passages]
    by_distance = [distance(QUESTION, passage) for passage in passages]
    assert by_dot == pytest.approx(by_cosine)
    assert sorted(range(3), key=lambda i: -by_dot[i]) == [0, 1, 2]
    assert sorted(range(3), key=lambda i: by_distance[i]) == [0, 1, 2]


def test_nearest_ranks_vectors_of_length_1_by_cosine_best_first() -> None:
    vectors = [normalize(v) for v in [DELIVERY, MIXED, LONG_RETURNS]]
    found = nearest(QUESTION, vectors)
    assert [number for number, _ in found] == [3, 2, 1]
    assert found[0][1] == 1.0
    assert found[1][1] == pytest.approx(cosine(QUESTION, MIXED))


def test_nearest_keeps_k_and_breaks_ties_by_passage_number() -> None:
    vectors = [DELIVERY, QUESTION, [0.0, 1.0], QUESTION]
    assert nearest(QUESTION, vectors, k=2) == [(2, 1.0), (4, 1.0)]


def test_nearest_keeps_the_first_passages_of_a_tie_at_the_kth_place() -> None:
    vectors = [QUESTION, DELIVERY, QUESTION, QUESTION]
    assert nearest(QUESTION, vectors, k=2) == [(1, 1.0), (3, 1.0)]


def test_nearest_takes_a_numpy_matrix_as_well_as_a_list() -> None:
    vectors = [normalize(v) for v in [DELIVERY, MIXED, LONG_RETURNS]]
    matrix = numpy.array(vectors, dtype=numpy.float32)
    assert nearest(QUESTION, matrix) == nearest(QUESTION, vectors)


def test_nearest_finds_nothing_among_no_vectors() -> None:
    assert nearest(QUESTION, numpy.zeros((0, 2)), k=3) == []


def test_nearest_ranks_as_comparing_one_by_one_does() -> None:
    # Exact search: the matrix product must pick the same ten vectors, in
    # the same order, as a dot product with every vector in plain Python.
    generator = numpy.random.default_rng(7)
    rows = generator.standard_normal((500, 16))
    vectors = [normalize([float(x) for x in row]) for row in rows]
    question = vectors[0]
    one_by_one = sorted(
        range(1, 501), key=lambda n: (-dot(question, vectors[n - 1]), n)
    )
    found = nearest(question, vectors, k=10)
    assert [number for number, _ in found] == one_by_one[:10]


class MapModel:
    """Stands in for the embedding model: passage 83, "Unused items", and
    the mug question point one way, every other text the other way. It
    records how each text was embedded."""

    def __init__(self, prompts: dict[str, str] | None = None) -> None:
        self.prompts = prompts or {}
        self.questions: list[str] = []
        self.passages: list[str] = []

    def place(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0]
            if text.startswith(("Unused items", "How long can"))
            else [0.0, 1.0]
            for text in texts
        ]

    def encode_query(self, texts: list[str]) -> list[list[float]]:
        self.questions.extend(texts)
        return self.place(texts)

    def encode_document(self, texts: list[str]) -> list[list[float]]:
        self.passages.extend(texts)
        return self.place(texts)


def map_model(name: str = "") -> SentenceTransformer:
    return cast(SentenceTransformer, MapModel())


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_search_by_meaning_prints_the_scores(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    monkeypatch.setattr(embed_module, "load_model", map_model)
    question = "How long can I send a mug back?"
    folder = str(documents)
    run(monkeypatch, "search", question, "--meaning", "--documents", folder)
    assert capsys.readouterr().out == (
        " 83  1.000    public  2026-12-01  returns-policy.md, Unused items\n"
        "  1  0.000    public  2026-09-14  contact-and-hours.md,"
        " Contact and opening hours\n"
        "  2  0.000    public  2026-09-14  contact-and-hours.md,"
        " Email\n"
    )


def test_search_by_meaning_embeds_the_question_as_a_question(
    monkeypatch: pytest.MonkeyPatch, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    model = MapModel()
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, model),
    )
    question = "How long can I send a mug back?"
    folder = str(documents)
    run(monkeypatch, "search", question, "--meaning", "--documents", folder)
    assert model.questions == [question]
    assert len(model.passages) == 184
    assert question not in model.passages


def test_search_by_meaning_loads_docqa_model_or_the_one_named(
    monkeypatch: pytest.MonkeyPatch, documents: Path
) -> None:
    run(monkeypatch, "ingest", str(documents))
    loaded: list[str] = []

    def record(name: str = "") -> SentenceTransformer:
        loaded.append(name)
        return map_model()

    monkeypatch.setattr(embed_module, "load_model", record)
    folder = str(documents)
    run(monkeypatch, "search", "mug", "--meaning", "--documents", folder)
    other = "sentence-transformers/all-MiniLM-L6-v2"
    run(
        monkeypatch,
        "search",
        "mug",
        "--meaning",
        "--model",
        other,
        "--documents",
        folder,
    )
    assert loaded == [embed_module.MODEL, other]


def test_ask_by_meaning_sends_the_passages_found_by_meaning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_generate import fake_client

    run(monkeypatch, "ingest", str(documents))
    capsys.readouterr()
    sent: list[dict[str, Any]] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: fake_client(sent)
    )
    monkeypatch.setattr(embed_module, "load_model", map_model)
    question = "How long can I send a mug back?"
    folder = str(documents)
    run(monkeypatch, "ask", question, "--meaning", "--documents", folder)
    prompt = sent[0]["messages"][0]["content"]
    assert "[1] returns-policy.md, Returns policy, 2026-12-01" in prompt
    assert "Unused items\nYou can return an unused item" in prompt
