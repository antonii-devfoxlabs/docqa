import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from sentence_transformers import SentenceTransformer
from test_similarity import MapModel

from docqa import embed as embed_module
from docqa.cli import main
from docqa.plot import flatten, neighbours_kept, spread_kept, svg_map
from docqa.similarity import normalize

# Two groups of three vectors, far apart in four numbers.
TEAPOTS = [
    normalize([1.0, 0.1, 0.0, 0.0]),
    normalize([1.0, 0.0, 0.1, 0.0]),
    normalize([1.0, 0.0, 0.0, 0.1]),
]
RETURNS = [
    normalize([0.0, 0.1, 1.0, 1.0]),
    normalize([0.1, 0.0, 1.0, 1.0]),
    normalize([0.0, 0.0, 1.1, 1.0]),
]


def test_flatten_gives_two_numbers_for_every_vector() -> None:
    for method in ["pca", "tsne"]:
        points = flatten(TEAPOTS + RETURNS, method)
        assert len(points) == 6
        assert all(len(point) == 2 for point in points)
        assert all(isinstance(number, float) for number in points[0])


def test_pca_keeps_two_far_groups_apart() -> None:
    points = flatten(TEAPOTS + RETURNS, "pca")
    teapots = [x for x, _ in points[:3]]
    returns = [x for x, _ in points[3:]]
    assert max(teapots) < min(returns) or max(returns) < min(teapots)


def test_tsne_draws_the_same_map_every_run() -> None:
    assert flatten(TEAPOTS + RETURNS) == flatten(TEAPOTS + RETURNS)


def test_spread_kept_is_all_of_it_for_vectors_in_a_plane() -> None:
    flat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0]]
    assert spread_kept(flat) == pytest.approx(1.0)


def test_spread_kept_is_part_of_it_for_vectors_in_more_directions() -> None:
    assert 0 < spread_kept(TEAPOTS + RETURNS) < 1


def test_a_map_that_keeps_every_neighbour_scores_1() -> None:
    vectors = [normalize([1.0, step / 10]) for step in range(6)]
    assert neighbours_kept(vectors, vectors, k=2) == 1.0


def test_a_map_that_swaps_the_groups_neighbours_scores_lower() -> None:
    # On this map each teapot sits among the returns, and the other way.
    swapped = [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]] * 2
    vectors = TEAPOTS + RETURNS
    on_map = [swapped[0], swapped[2], swapped[4]]
    on_map += [swapped[1], swapped[3], swapped[5]]
    assert neighbours_kept(vectors, on_map, k=2) < 0.5


def test_svg_map_draws_a_dot_per_passage_and_a_ring_per_question() -> None:
    svg = svg_map(
        [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]],
        ["a.md", "b.md", "question"],
        ["1 a.md, Mugs", "2 b.md, Tea & milk", "Can I pay with PayPal?"],
    )
    assert svg.startswith("<svg ")
    assert svg.count('r="6" fill=') == 4  # two dots, two in the legend
    assert svg.count('stroke="black"') == 1
    assert "<title>2 b.md, Tea &amp; milk</title>" in svg
    assert ">Can I pay with PayPal?</text>" in svg
    assert ">question</text>" not in svg


def test_svg_map_puts_up_at_the_top() -> None:
    svg = svg_map([[0.0, 0.0], [0.0, 1.0]], ["a.md", "a.md"], ["low", "up"])
    assert 'cy="580.0" r="6" fill="#4e79a7"><title>low' in svg
    assert 'cy="20.0" r="6" fill="#4e79a7"><title>up' in svg


def mapping_model(name: str = "") -> SentenceTransformer:
    return cast(SentenceTransformer, MapModel())


def run_map(
    monkeypatch: pytest.MonkeyPatch, documents: Path, *options: str
) -> None:
    monkeypatch.setattr(embed_module, "load_model", mapping_model)
    monkeypatch.setattr(sys, "argv", ["docqa", "ingest", str(documents)])
    main()
    arguments = ["docqa", "map", "--documents", str(documents), *options]
    monkeypatch.setattr(sys, "argv", arguments)
    main()


def test_map_writes_the_picture_and_says_how_far_to_trust_it(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    picture = tmp_path / "map.svg"
    run_map(monkeypatch, documents, "--out", str(picture))
    printed = capsys.readouterr()
    lines = printed.out.splitlines()
    assert lines[-2] == f"{picture}: 108 passages, 0 questions, tsne"
    assert lines[-1].startswith("neighbours kept: ")
    assert printed.err == "embedded 108 passages\n"
    svg = picture.read_text(encoding="utf-8")
    assert svg.count("<title>") == 108
    assert "<title>74 returns-policy.md, Unused items</title>" in svg


def test_map_with_pca_also_says_how_much_spread_it_kept(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    picture = tmp_path / "map.svg"
    run_map(monkeypatch, documents, "--method", "pca", "--out", str(picture))
    lines = capsys.readouterr().out.splitlines()
    assert lines[-3] == f"{picture}: 108 passages, 0 questions, pca"
    assert lines[-2] == "spread kept: 100%"


def test_map_puts_each_question_on_it_with_its_nearest_passage(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    picture = tmp_path / "map.svg"
    question = "How long can I send a mug back?"
    run_map(
        monkeypatch,
        documents,
        "--question",
        question,
        "--question",
        "Can I pay with PayPal?",
        "--out",
        str(picture),
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[-6] == f"{picture}: 108 passages, 2 questions, tsne"
    assert lines[-4:-2] == [
        f"1.000  {question}",
        "       nearest: 74 returns-policy.md, Unused items",
    ]
    # MapModel points every other text the same way as passage 1.
    assert lines[-2:] == [
        "1.000  Can I pay with PayPal?",
        "       nearest: 1 contact-and-hours.md, Contact and opening hours",
    ]
    svg = picture.read_text(encoding="utf-8")
    assert svg.count('stroke="black"') == 2
    assert f">{question}</text>" in svg


def test_the_command_line_does_not_load_scikit_learn_until_map() -> None:
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, docqa.cli; print('sklearn' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout == "False\n"
