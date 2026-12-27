import json
import shutil
from pathlib import Path
from typing import Any, cast

import numpy
import pdfplumber
import pytest
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from test_pictures import WordModel, anthropic_client, word_vector

from docqa import embed as embed_module
from docqa import pages as pages_module
from docqa import pictures as pictures_module
from docqa.cli import main
from docqa.ingest import access_of, read_access
from docqa.pages import (
    PAGE_INSTRUCTION,
    PAGE_TOKENS,
    Page,
    PageCase,
    fuse_pages,
    layer_text,
    load_page_cases,
    max_sim,
    page_place,
    patch_file,
    patch_vectors,
    rank_patches,
    read_pages,
)
from docqa.pictures import Found, Picture, describe_anthropic
from docqa.providers import HOSTED
from docqa.search import words

REPOSITORY = Path(__file__).parents[2]
# Three of the PDFs in pages/: a staff slide deck, a public care guide and
# a public scan whose hidden text layer is wrong. Twenty-one pages.
SMALL = ("trading-review.pdf", "care-guide.pdf", "returns-form.pdf")


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the three PDFs, their pages drawn and read once for
    every test of this file."""
    folder = tmp_path_factory.mktemp("drawn")
    for name in (*SMALL, "access.toml"):
        shutil.copy(REPOSITORY / "pages" / name, folder / name)
    read_pages(folder)
    return folder


@pytest.fixture
def small(drawn: Path, tmp_path: Path) -> Path:
    """A copy of the drawn folder each test may change."""
    return shutil.copytree(drawn, tmp_path / "pages")


def name_rows(text: str) -> NDArray[numpy.float32]:
    """A row for each word of the text, each the word's word_vector: a
    late-interaction model's matrix, made without a model."""
    rows = [word_vector(word) for word in words(text)] or [word_vector("")]
    return numpy.array(rows, dtype=numpy.float32)


@pytest.fixture
def fake_patches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No late-interaction model is loaded: a page's picture becomes a row
    for each word of its file name ("care guide p06") and a question a
    row for each of its words. Returns the names of the pictures embedded,
    and the model each load asked for, in order."""
    embedded: list[str] = []

    def patch_model(name: str) -> tuple[Any, Any]:
        embedded.append(f"model {name}")

        def embed_pages(paths: list[Path]) -> list[NDArray[numpy.float32]]:
            embedded.extend(path.name for path in paths)
            return [name_rows(path.stem.replace("-", " ")) for path in paths]

        return embed_pages, name_rows

    monkeypatch.setattr("docqa.cli.patch_model", patch_model)
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, WordModel()),
    )
    return embedded


def test_read_pages_labels_each_page_with_its_access(drawn: Path) -> None:
    pages = read_pages(drawn)
    assert len(pages) == 21
    labels = [page.label for page in pages]
    assert labels[0] == "care-guide.pdf p. 1"
    assert "returns-form.pdf p. 1" in labels
    assert labels[-1] == "trading-review.pdf p. 12"
    by_label = {page.label: page for page in pages}
    assert by_label["trading-review.pdf p. 4"].access == "staff"
    assert by_label["care-guide.pdf p. 6"].access == "public"
    picture = by_label["trading-review.pdf p. 4"].image
    assert picture.name == "trading-review-p04.png"
    image = drawn / ".docqa" / "page-images" / picture.name
    assert image.is_file()
    # The slide's own words are in the page's text layer.
    assert (
        "Mugs came back most often"
        in by_label["trading-review.pdf p. 4"].text
    )


def test_pages_are_drawn_once_and_again_when_a_pdf_changes(
    small: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[str] = []
    draw = pages_module.draw_pages

    def counting(path: Path, images: Path) -> list[dict[str, str]]:
        drawn.append(path.name)
        return draw(path, images)

    monkeypatch.setattr(pages_module, "draw_pages", counting)
    read_pages(small)
    assert drawn == []
    # A new PDF is drawn; the others are read from pages.json.
    shutil.copy(REPOSITORY / "pages" / "harbour-leaflet.pdf", small)
    assert len(read_pages(small)) == 22
    assert drawn == ["harbour-leaflet.pdf"]
    # Drawn another way (no Tesseract now): every PDF is drawn again.
    monkeypatch.setattr(shutil, "which", lambda name: None)
    read_pages(small)
    assert sorted(drawn[1:]) == sorted([*SMALL, "harbour-leaflet.pdf"])


def test_the_parser_trusts_a_wrong_text_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    form = REPOSITORY / "pages" / "returns-form.pdf"
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pdfplumber.open(form) as pdf:
        text = layer_text(pdf.pages[0])
    # The scan's hidden layer was made by a poor OCR program: the parser
    # takes it as it is, and without Tesseract nothing reads the picture.
    assert "Retums forrn" in text
    assert "Returns form" not in text


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract is not installed"
)
def test_tesseract_reads_the_scan_as_a_picture_beside_its_layer() -> None:
    form = REPOSITORY / "pages" / "returns-form.pdf"
    with pdfplumber.open(form) as pdf:
        text = layer_text(pdf.pages[0])
    # Module 2 reads every picture on a page with OCR: the scan itself is
    # one, so its words come twice, once wrong and once from Tesseract.
    assert text.startswith("[Picture: Returns form")
    assert "Retums forrn" in text


def test_a_scan_gives_no_text_without_tesseract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    letter = REPOSITORY / "pages" / "kilnworth-letter.pdf"
    with pdfplumber.open(letter) as pdf:
        assert layer_text(pdf.pages[0]) == ""


def test_max_sim_adds_each_tokens_best_cosine() -> None:
    question = numpy.array([[1.0, 0.0], [0.0, 1.0]], dtype=numpy.float32)
    page = numpy.array(
        [[0.6, 0.8], [1.0, 0.0], [0.0, -1.0]], dtype=numpy.float32
    )
    # Token 1 is closest to patch 2 (1.0), token 2 to patch 1 (0.8).
    assert max_sim(question, page) == pytest.approx(1.8)


def picture(name: str, access: str) -> Picture:
    return Picture(name, access, name)


def page(name: str, access: str) -> Page:
    return Page(name, 1, access, "", picture(name, access))


def test_rank_patches_filters_by_access_before_it_ranks() -> None:
    pages = [page("staff.pdf", "staff"), page("public.pdf", "public")]
    vectors = {
        "staff.pdf": numpy.array([[1.0, 0.0]], dtype=numpy.float32),
        "public.pdf": numpy.array([[0.0, 1.0]], dtype=numpy.float32),
    }
    question = numpy.array([[1.0, 0.0]], dtype=numpy.float32)
    found = rank_patches(question, vectors, pages, ["public"])
    assert [item.picture.name for item in found] == ["public.pdf"]
    found = rank_patches(question, vectors, pages, ["public", "staff"])
    assert [item.picture.name for item in found] == [
        "staff.pdf",
        "public.pdf",
    ]


def test_patch_vectors_embed_only_new_pages(small: Path) -> None:
    pages = read_pages(small)
    embedded: list[str] = []

    def embed(paths: list[Path]) -> list[NDArray[numpy.float32]]:
        embedded.extend(path.name for path in paths)
        return [name_rows(path.stem) for path in paths]

    vectors = patch_vectors(small, pages, "m/one", embed)
    assert len(embedded) == 21
    assert vectors["care-guide-p01.png"].shape == (3, 64)
    saved = patch_file(small, "m/one")
    assert saved == small / ".docqa/page-images/patches/m--one.npz"
    # Read again: nothing is embedded a second time.
    again = patch_vectors(small, pages, "m/one", embed)
    assert len(embedded) == 21
    assert numpy.array_equal(
        again["care-guide-p01.png"], vectors["care-guide-p01.png"]
    )
    # Another model's vectors are its own.
    patch_vectors(small, pages[:2], "m/two", embed)
    assert len(embedded) == 23


def test_patch_vectors_made_another_way_are_made_again(
    small: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = read_pages(small)[:1]
    embedded: list[str] = []

    def embed(paths: list[Path]) -> list[NDArray[numpy.float32]]:
        embedded.extend(path.name for path in paths)
        return [name_rows(path.stem) for path in paths]

    patch_vectors(small, pages, "m", embed)
    monkeypatch.setattr(pages_module, "VERSION", 99)
    patch_vectors(small, pages, "m", embed)
    assert embedded == ["care-guide-p01.png", "care-guide-p01.png"]


def test_fuse_pages_merges_by_place_not_by_score() -> None:
    one, two = picture("one.png", "public"), picture("two.png", "public")
    fused = fuse_pages(
        [
            [Found(one, 90.0), Found(two, 80.0)],
            [Found(two, 0.9), Found(one, 0.1)],
        ]
    )
    # Each came first once and second once: a tie, kept in name order.
    assert [item.picture.name for item in fused] == ["one.png", "two.png"]
    assert fused[0].score == pytest.approx(fused[1].score)


def test_page_place_counts_from_one() -> None:
    pages = [page("a.pdf", "public"), page("b.pdf", "public")]
    case = PageCase("q", "layer", "customer", ["b.pdf p. 1"])
    found = [Found(item.image, 1.0) for item in pages]
    assert page_place(case, found, pages) == 2
    assert page_place(case, found[:1], pages) == 0


def test_the_page_cases_name_real_pages_a_reader_may_see() -> None:
    folder = REPOSITORY / "pages"
    public = read_access(folder)
    pages: dict[str, str] = {}
    for path in folder.glob("*.pdf"):
        with pdfplumber.open(path) as pdf:
            for number in range(1, len(pdf.pages) + 1):
                label = f"{path.name} p. {number}"
                pages[label] = access_of(path.name, public)
    assert len(pages) == 27
    cases = load_page_cases(REPOSITORY / "evals" / "pages.json")
    assert {case.kind for case in cases} == {"layer", "pixels"}
    assert {case.reader for case in cases} == {"customer", "staff"}
    for case in cases:
        assert case.pages, case.question
        for label in case.pages:
            assert label in pages, label
            if case.reader == "customer":
                assert pages[label] == "public", case.question


def test_docqa_page_hides_staff_pages_from_a_customer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
) -> None:
    arguments = ["docqa", "page", str(small), "trading review p04"]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    out = capsys.readouterr().out
    assert "trading-review" not in out
    assert out.endswith(
        "searched 9 pages by patches; 12 only staff may see\n"
    )
    assert fake_patches[0] == "model ModernVBERT/colmodernvbert-merged"
    monkeypatch.setattr("sys.argv", [*arguments, "--reader", "staff"])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("  trading-review.pdf p. 4 (staff)")
    assert lines[-1] == "searched 21 pages by patches; 0 only staff may see"
    assert len(lines) == 4
    # Every page was embedded once, on the first run.
    assert len(fake_patches) == 1 + 21 + 1


def test_docqa_page_by_text_reads_the_text_layer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
) -> None:
    question = "Which bulb fits the lamp shade?"
    arguments = ["docqa", "page", str(small), question, "--by", "text"]
    monkeypatch.setattr("sys.argv", [*arguments, "--top", "1"])
    main()
    # The page's words and the OCR of its sticker hold "bulb" and "lamp":
    # the score depends on Tesseract's reading, the page does not.
    first, last = capsys.readouterr().out.splitlines()
    assert first.endswith("  care-guide.pdf p. 6 (public)")
    assert last == "searched 9 pages by text; 12 only staff may see"
    # The text way loads no late-interaction model.
    assert fake_patches == []


def test_docqa_page_by_both_fuses_text_and_patches(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
) -> None:
    arguments = ["docqa", "page", str(small), "care guide p03"]
    monkeypatch.setattr("sys.argv", [*arguments, "--by", "both"])
    main()
    out = capsys.readouterr().out
    assert out.endswith("searched 9 pages by both; 12 only staff may see\n")
    assert fake_patches[0] == "model ModernVBERT/colmodernvbert-merged"


def test_docqa_page_refuses_options_of_another_way(
    monkeypatch: pytest.MonkeyPatch, small: Path, tmp_path: Path
) -> None:
    arguments = ["docqa", "page", str(small), "q"]
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--by", "text", "--model", "m/x"]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --model picks the model of an image way; leave it out "
        "with --by text"
    )
    monkeypatch.setattr("sys.argv", [*arguments, "--provider", "anthropic"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --provider picks a hosted describer; use it with "
        "--by descriptions"
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr("sys.argv", ["docqa", "page", str(empty), "q"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == f"docqa: {empty} holds no PDF files"


def test_docqa_pages_scores_each_kind_and_lists_misses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    tmp_path: Path,
    fake_patches: list[str],
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "care guide p06",
                    "kind": "pixels",
                    "pages": ["care-guide.pdf p. 6"],
                },
                {
                    "question": "trading review p09",
                    "kind": "layer",
                    "reader": "staff",
                    "pages": ["trading-review.pdf p. 9"],
                },
                {
                    "question": "trading review p09",
                    "kind": "layer",
                    "pages": ["care-guide.pdf p. 2"],
                },
            ]
        ),
        encoding="utf-8",
    )
    arguments = ["docqa", "pages", str(small), str(cases), "--misses"]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    out = capsys.readouterr().out
    assert out.startswith(
        "kind    cases  first  top 3    MRR\nlayer       2      1"
    )
    assert "\npixels      1      1      1   1.00\n" in out
    assert "\nall         3      2" in out
    assert (
        "layer: trading review p09\n  wanted care-guide.pdf p. 2: place"
        in out
    )
    assert "care guide p06\n" not in out


def test_docqa_pages_refuses_a_case_for_a_missing_page(
    monkeypatch: pytest.MonkeyPatch, small: Path, tmp_path: Path
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        '[{"question": "q", "kind": "layer", "pages": ["gone.pdf p. 1"]}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv", ["docqa", "pages", str(small), str(cases)]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        f"docqa: {cases} names a page that is not in {small}: gone.pdf p. 1"
    )


def test_page_descriptions_ask_the_page_instruction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
) -> None:
    asked: list[tuple[str, int]] = []

    def local_describer(
        name: str = "", instruction: str = "", tokens: int = 0
    ) -> pictures_module.Describer:
        asked.append((instruction, tokens))
        return lambda path: f"A page.\nWords: {path.stem.replace('-', ' ')}"

    monkeypatch.setattr(pictures_module, "local_describer", local_describer)
    arguments = ["docqa", "page", str(small), "care guide p02"]
    monkeypatch.setattr("sys.argv", [*arguments, "--by", "descriptions"])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "0.873  care-guide.pdf p. 2 (public)"
    assert lines[-1] == (
        "searched 9 pages by descriptions; 12 only staff may see"
    )
    assert asked == [(PAGE_INSTRUCTION, PAGE_TOKENS)]
    saved = small / ".docqa/page-images/.docqa/pictures/descriptions"
    [kept] = saved.iterdir()
    made_by = json.loads(kept.read_text(encoding="utf-8"))["made_by"]
    assert PAGE_INSTRUCTION in json.dumps(made_by)


def test_a_hosted_describer_sends_the_page_instruction(
    small: Path,
) -> None:
    sent: list[dict[str, Any]] = []
    describe = describe_anthropic(
        anthropic_client(sent), HOSTED["anthropic"], PAGE_INSTRUCTION
    )
    image = small / ".docqa" / "page-images" / "care-guide-p01.png"
    assert describe(image) == "A screenshot."
    content = sent[0]["messages"][0]["content"]
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[1] == {"type": "text", "text": PAGE_INSTRUCTION}
