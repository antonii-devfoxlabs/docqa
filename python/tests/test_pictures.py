import base64
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from anthropic import Anthropic
from google.genai import Client as GoogleClient
from google.genai import types
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from docqa import embed as embed_module
from docqa import pictures as pictures_module
from docqa.cli import main
from docqa.pictures import (
    CLIP,
    INSTRUCTION,
    SIGLIP,
    SIGLIP_TEXT,
    Found,
    Picture,
    PictureCase,
    describe_anthropic,
    describe_google,
    describe_openai,
    descriptions,
    first_place,
    fuse_found,
    load_picture_cases,
    model_file,
    picture_scores,
    rank,
    read_pictures,
    space_model,
    space_vectors,
)
from docqa.providers import HOSTED
from docqa.search import words
from docqa.similarity import normalize

REPOSITORY = Path(__file__).parents[2]
# A pixel of PNG, enough for the code that only reads a picture's bytes.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ"
    "/pLvAAAAAElFTkSuQmCC"
)


@pytest.fixture
def pictures(tmp_path: Path) -> Path:
    """A copy of pictures/ without saved descriptions or vectors."""
    return shutil.copytree(
        REPOSITORY / "pictures",
        tmp_path / "pictures",
        ignore=shutil.ignore_patterns(".docqa"),
    )


def word_vector(text: str) -> list[float]:
    """64 numbers at length 1 that count the text's words, each word in
    the slot its hash picks: texts that share words point the same way."""
    vector = [0.0] * 64
    for word in words(text):
        slot = int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)
        vector[slot % 64] += 1.0
    return normalize(vector) if any(vector) else [1.0] + [0.0] * 63


class WordModel:
    """Stands in for DocQA's embedding model with word_vector, so no test
    downloads it."""

    def encode_document(self, texts: list[str]) -> list[list[float]]:
        return [word_vector(text) for text in texts]

    def encode_query(self, texts: list[str]) -> list[list[float]]:
        return [word_vector(text) for text in texts]


# What the fake describer writes of a picture: the words of its name.
def name_words(path: Path) -> str:
    return path.stem.replace("-", " ")


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No model is loaded: the describer writes the picture's name in
    words, the shared space embeds a picture's name and a question with
    word_vector, and the embedding model is WordModel. Returns the names
    of the pictures described, in order."""
    described: list[str] = []

    def local_describer(
        name: str = "", instruction: str = "", tokens: int = 0
    ) -> pictures_module.Describer:
        def describe(path: Path) -> str:
            described.append(path.name)
            return f"A picture.\nWords: {name_words(path)}"

        return describe

    def space_model(name: str) -> tuple[Any, Any]:
        def embed_pictures(paths: list[Path]) -> list[list[float]]:
            return [word_vector(name_words(path)) for path in paths]

        return embed_pictures, word_vector

    monkeypatch.setattr(pictures_module, "local_describer", local_describer)
    monkeypatch.setattr("docqa.cli.space_model", space_model)
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, WordModel()),
    )
    return described


def test_read_pictures_gives_each_its_access_and_fingerprint(
    pictures: Path,
) -> None:
    found = {picture.name: picture for picture in read_pictures(pictures)}
    assert len(found) == 26
    assert "access.toml" not in found
    assert found["orders-page.png"].access == "public"
    # Not listed in access.toml: for staff only, as a document would be.
    assert found["stock-levels.png"].access == "staff"
    assert found["makers-page.png"].access == "staff"
    data = (pictures / "orders-page.png").read_bytes()
    assert found["orders-page.png"].fingerprint == (
        hashlib.sha256(data).hexdigest()
    )


def test_a_picture_with_another_name_keeps_its_fingerprint(
    tmp_path: Path,
) -> None:
    (tmp_path / "one.png").write_bytes(PIXEL)
    (tmp_path / "two.PNG").write_bytes(PIXEL)
    (tmp_path / "notes.txt").write_text("not a picture", encoding="utf-8")
    one, two = read_pictures(tmp_path)
    assert (one.name, two.name) == ("one.png", "two.PNG")
    assert one.fingerprint == two.fingerprint


def test_descriptions_are_saved_by_fingerprint_and_read_once(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.png").write_bytes(PIXEL)
    described: list[str] = []

    def describe(path: Path) -> str:
        described.append(path.name)
        return f"about {path.stem}"

    pictures = read_pictures(tmp_path)
    assert descriptions(tmp_path, pictures, "m/one", describe) == {
        "a.png": "about a"
    }
    saved = model_file(tmp_path, "descriptions", "m/one")
    assert saved == tmp_path / ".docqa/pictures/descriptions/m--one.json"
    assert saved.is_file()
    # Read again: nothing is described a second time.
    descriptions(tmp_path, pictures, "m/one", describe)
    assert described == ["a.png"]
    # A renamed picture has the same bytes: its description is reused.
    (tmp_path / "a.png").rename(tmp_path / "b.png")
    again = descriptions(tmp_path, read_pictures(tmp_path), "m/one", describe)
    assert again == {"b.png": "about a"}
    assert described == ["a.png"]
    # Another describer's descriptions are its own.
    descriptions(tmp_path, read_pictures(tmp_path), "m/two", describe)
    assert described == ["a.png", "b.png"]


def test_descriptions_made_another_way_are_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.png").write_bytes(PIXEL)
    described: list[str] = []

    def describe(path: Path) -> str:
        described.append(path.name)
        return "text"

    pictures = read_pictures(tmp_path)
    descriptions(tmp_path, pictures, "m", describe)
    # Asked something else, or for longer descriptions: made again.
    descriptions(
        tmp_path, pictures, "m", describe, instruction="Say what it is."
    )
    descriptions(tmp_path, pictures, "m", describe, tokens=50)
    monkeypatch.setattr(pictures_module, "VERSION", 99)
    descriptions(tmp_path, pictures, "m", describe)
    assert described == ["a.png"] * 4


def test_a_hosted_describer_keeps_nothing(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(PIXEL)
    pictures = read_pictures(tmp_path)
    descriptions(tmp_path, pictures, "hosted", lambda path: "x", keep=False)
    assert not (tmp_path / ".docqa").exists()


def test_space_vectors_embed_only_new_pictures_and_drop_gone_ones(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.png").write_bytes(PIXEL)
    (tmp_path / "b.png").write_bytes(PIXEL + b"\0")
    embedded: list[str] = []

    def embed_pictures(paths: list[Path]) -> list[list[float]]:
        embedded.extend(path.name for path in paths)
        return [[1.0, 0.0] for _ in paths]

    vectors = space_vectors(
        tmp_path, read_pictures(tmp_path), "clip", embed_pictures
    )
    assert vectors == {"a.png": [1.0, 0.0], "b.png": [1.0, 0.0]}
    (tmp_path / "b.png").unlink()
    (tmp_path / "c.png").write_bytes(PIXEL + b"\1")
    space_vectors(tmp_path, read_pictures(tmp_path), "clip", embed_pictures)
    assert embedded == ["a.png", "b.png", "c.png"]
    path = model_file(tmp_path, "vectors", "clip")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["saved"]) == 2
    assert saved["made_by"] == {"version": 1, "model": "clip"}


def test_rank_filters_by_access_before_it_ranks() -> None:
    public = Picture("public.png", "public", "1")
    staff = Picture("staff.png", "staff", "2")
    vectors = {"public.png": [0.0, 1.0], "staff.png": [1.0, 0.0]}
    # The staff picture is the closer one, and a customer still never
    # sees it: the public picture comes first, alone.
    found = rank([1.0, 0.0], vectors, [public, staff], ["public"])
    assert found == [Found(public, 0.0)]
    found = rank([1.0, 0.0], vectors, [public, staff], ["public", "staff"])
    assert [item.picture.name for item in found] == [
        "staff.png",
        "public.png",
    ]


def test_first_place_and_scores() -> None:
    case = PictureCase("q", "look", "customer", ["b.png"])
    found = [
        Found(Picture(name, "public", name), score)
        for name, score in [("a.png", 0.9), ("b.png", 0.8), ("c.png", 0.1)]
    ]
    assert first_place(case, found) == 2
    assert first_place(case, found[:1]) == 0
    scores = picture_scores([1, 2, 4, 0])
    assert (scores.cases, scores.first, scores.top_three) == (4, 1, 2)
    assert scores.mrr == pytest.approx((1 + 1 / 2 + 1 / 4) / 4)
    assert picture_scores([]).mrr == 0.0


def test_fuse_found_merges_by_place_not_by_score() -> None:
    one, two, three = (Picture(n, "public", n) for n in ("a", "b", "c"))
    # Cosines on two scales: the second way's are all near 0.85.
    words = [Found(one, 0.86), Found(two, 0.85), Found(three, 0.84)]
    space = [Found(two, 0.34), Found(three, 0.30), Found(one, 0.10)]
    fused = fuse_found([words, space])
    # b is 2nd and 1st, a is 1st and 3rd: b wins on places alone.
    assert [item.picture.name for item in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_the_picture_cases_name_real_pictures_of_both_kinds() -> None:
    cases = load_picture_cases(REPOSITORY / "evals" / "pictures.json")
    names = {p.name for p in read_pictures(REPOSITORY / "pictures")}
    assert len(cases) == 51
    assert {case.kind for case in cases} == {"words", "look"}
    assert {case.reader for case in cases} == {"customer", "staff"}
    for case in cases:
        assert set(case.pictures) <= names, case.question
    staff = {
        p.name
        for p in read_pictures(REPOSITORY / "pictures")
        if p.access == "staff"
    }
    # A customer's case never wants a picture a customer may not see.
    for case in cases:
        if case.reader == "customer":
            assert not set(case.pictures) & staff, case.question


def anthropic_client(sent: list[dict[str, Any]]) -> Anthropic:
    """Anthropic's SDK on a fake connection that keeps each request."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": HOSTED["anthropic"],
                "content": [{"type": "text", "text": " A screenshot. "}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 900, "output_tokens": 30},
            },
        )

    return Anthropic(
        api_key="sk-ant-api03-a-test-key-Ab12",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )


def test_describe_anthropic_sends_the_picture_first(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(PIXEL)
    sent: list[dict[str, Any]] = []
    describe = describe_anthropic(anthropic_client(sent), HOSTED["anthropic"])
    assert describe(tmp_path / "a.png") == "A screenshot."
    assert sent[0]["model"] == HOSTED["anthropic"]
    assert sent[0]["max_tokens"] == 1000
    assert sent[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(PIXEL).decode("ascii"),
                    },
                },
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]


def test_describe_google_sends_the_instruction_then_the_picture(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.jpg").write_bytes(PIXEL)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/interactions")
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "interaction_1",
                "status": "completed",
                "steps": [
                    {"type": "thought", "signature": "abc"},
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "A drawing."}],
                    },
                ],
            },
        )

    client = GoogleClient(
        api_key="a-test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(answer))
        ),
    )
    describe = describe_google(client, HOSTED["google"])
    assert describe(tmp_path / "a.jpg") == "A drawing."
    # The SDK sends the list as one turn of the user's.
    assert sent[0] == {
        "model": HOSTED["google"],
        "input": [
            {
                "type": "user_input",
                "content": [
                    {"type": "text", "text": INSTRUCTION},
                    {
                        "type": "image",
                        "data": base64.b64encode(PIXEL).decode("ascii"),
                        "mime_type": "image/jpeg",
                    },
                ],
            }
        ],
        "generation_config": {"max_output_tokens": 1000},
        "store": False,
        "stream": False,
    }


def test_describe_openai_sends_the_picture_as_a_data_url(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.webp").write_bytes(PIXEL)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/responses")
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": HOSTED["openai"],
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "A form.",
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    client = OpenAI(
        api_key="sk-a-test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
        max_retries=0,
    )
    describe = describe_openai(client, HOSTED["openai"])
    assert describe(tmp_path / "a.webp") == "A form."
    data = base64.b64encode(PIXEL).decode("ascii")
    assert sent[0]["model"] == HOSTED["openai"]
    assert sent[0]["max_output_tokens"] == 1000
    assert sent[0]["store"] is False
    assert sent[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": INSTRUCTION},
                {
                    "type": "input_image",
                    "image_url": f"data:image/webp;base64,{data}",
                    "detail": "auto",
                },
            ],
        }
    ]


def test_docqa_describe_prints_and_saves_each_description(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
    fake_models: list[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", "describe", str(pictures)])
    main()
    out = capsys.readouterr().out
    assert out.startswith(
        "address-outside-europe.png (public)\n"
        "  A picture.\n"
        "  Words: address outside europe\n\n"
    )
    assert "makers-page.png (staff)\n" in out
    assert out.endswith("described by Qwen/Qwen3-VL-2B-Instruct\n")
    assert len(fake_models) == 26
    # Run again: every description is read from the saved file.
    main()
    assert len(fake_models) == 26


def test_docqa_describe_with_a_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
) -> None:
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    arguments = ["docqa", "describe", str(pictures)]
    monkeypatch.setattr("sys.argv", [*arguments, "--provider", "anthropic"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: ANTHROPIC_API_KEY is not set; put it in a .env file, or "
        "describe with the local model"
    )
    sent: list[dict[str, Any]] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: anthropic_client(sent)
    )
    main()
    out = capsys.readouterr().out
    assert "orders-page.png (public)\n  A screenshot.\n" in out
    assert out.endswith(f"described by {HOSTED['anthropic']}\n")
    assert len(sent) == 26
    # A hosted model's descriptions are not kept.
    assert not (pictures / ".docqa").exists()
    arguments += ["--provider", "openai", "--model", "Qwen/Qwen3-VL-2B"]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --model names a local describer; leave out --provider"
    )


def test_docqa_picture_hides_staff_pictures_from_a_customer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
    fake_models: list[str],
) -> None:
    question = "Which stock levels are low?"
    arguments = ["docqa", "picture", str(pictures), question]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    out = capsys.readouterr().out
    assert "stock-levels.png" not in out
    assert out.endswith(
        "searched 22 pictures by descriptions; 4 only staff may see\n"
    )
    monkeypatch.setattr("sys.argv", [*arguments, "--reader", "staff"])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("  stock-levels.png (staff)")
    assert lines[-1] == (
        "searched 26 pictures by descriptions; 0 only staff may see"
    )
    assert len(lines) == 4


def test_docqa_picture_by_the_shared_space(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
    fake_models: list[str],
) -> None:
    arguments = ["docqa", "picture", str(pictures), "felt pad"]
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--by", "space", "--top", "1"]
    )
    main()
    assert capsys.readouterr().out == (
        "1.000  felt-pad.png (public)\n"
        "searched 22 pictures by space; 4 only staff may see\n"
    )
    # The space embeds pictures, not descriptions: nothing was described.
    assert fake_models == []
    vectors = pictures / ".docqa" / "pictures" / "vectors"
    assert [path.name for path in vectors.iterdir()] == [
        "google--siglip2-base-patch16-512.json"
    ]


def test_docqa_pictures_scores_each_kind_and_lists_misses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
    tmp_path: Path,
    fake_models: list[str],
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "Show me the sign in page",
                    "kind": "words",
                    "pictures": ["sign-in.png"],
                },
                {
                    "question": "Where are the makers?",
                    "kind": "look",
                    "reader": "staff",
                    "pictures": ["makers-page.png"],
                },
                {
                    "question": "Something to drink from",
                    "kind": "look",
                    "pictures": ["mug-sizes.png"],
                },
            ]
        ),
        encoding="utf-8",
    )
    arguments = ["docqa", "pictures", str(pictures), str(cases), "--misses"]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    out = capsys.readouterr().out
    assert out.startswith(
        "kind    cases  first  top 3    MRR\n"
        "words       1      1      1   1.00\n"
        "look        2      1      1"
    )
    assert "\nall         3      2      2" in out
    assert (
        "look: Something to drink from\n  wanted mug-sizes.png: place" in out
    )
    assert "Show me the sign in page" not in out


def test_docqa_pictures_refuses_a_case_for_a_missing_picture(
    monkeypatch: pytest.MonkeyPatch, pictures: Path, tmp_path: Path
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        '[{"question": "q", "kind": "look", "pictures": ["gone.png"]}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv", ["docqa", "pictures", str(pictures), str(cases)]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        f"docqa: {cases} names a picture that is not in {pictures}: gone.png"
    )
    cases.write_text('[{"question": "q"}]', encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        main()
    assert (
        stopped.value.code == f"docqa: {cases} is not a file of picture cases"
    )


def test_docqa_picture_refuses_a_folder_without_pictures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", "describe", str(tmp_path)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        f"docqa: {tmp_path} holds no PNG, JPEG or WebP pictures"
    )


def test_docqa_picture_by_both_ways(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
    fake_models: list[str],
) -> None:
    arguments = ["docqa", "picture", str(pictures), "felt pad"]
    monkeypatch.setattr("sys.argv", [*arguments, "--by", "both"])
    main()
    out = capsys.readouterr().out
    # First in both rankings: 1 / 61 twice.
    assert out.startswith("0.033  felt-pad.png (public)\n")
    assert out.endswith(
        "searched 22 pictures by both; 4 only staff may see\n"
    )
    assert len(fake_models) == 26
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--by", "both", "--model", "x/y"]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --model picks the model of one way; leave it out with "
        "--by both"
    )


def test_docqa_pictures_describes_with_a_provider(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pictures: Path,
    tmp_path: Path,
    fake_models: list[str],
) -> None:
    # The hosted describer is named with --provider; --model would load
    # an open-weight model of that name.
    cases = tmp_path / "cases.json"
    cases.write_text(
        '[{"question": "Show me the sign in page", "kind": "words",'
        ' "pictures": ["sign-in.png"]}]',
        encoding="utf-8",
    )
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr(
        "docqa.cli.anthropic_client", lambda: anthropic_client(sent)
    )
    arguments = ["docqa", "pictures", str(pictures), str(cases)]
    monkeypatch.setattr("sys.argv", [*arguments, "--provider", "anthropic"])
    main()
    assert capsys.readouterr().out.startswith(
        "kind    cases  first  top 3    MRR\nwords       1"
    )
    assert len(sent) == 26
    assert fake_models == []
    assert not (pictures / ".docqa").exists()
    monkeypatch.setattr(
        "sys.argv",
        [*arguments, "--provider", "anthropic", "--by", "space"],
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --provider picks a hosted describer; use it with "
        "--by descriptions"
    )


class RecordingSpaceModel:
    """Stands in for a shared-space model and keeps what each encode was
    asked to do with its text."""

    asked: list[dict[str, Any]] = []

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(
        self, inputs: list[Any], processing_kwargs: dict[str, Any]
    ) -> list[list[float]]:
        RecordingSpaceModel.asked.append(processing_kwargs)
        return [[3.0, 4.0] for _ in inputs]


@pytest.mark.parametrize(
    ("model_name", "padding"),
    [(SIGLIP, SIGLIP_TEXT), (CLIP, {})],
)
def test_space_model_pads_a_siglip_question_to_64_tokens(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    padding: dict[str, Any],
) -> None:
    # SigLIP was trained on questions padded to 64 tokens; padded to the
    # longest input only, its questions missed the pictures (MRR 0.25).
    RecordingSpaceModel.asked = []
    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer", RecordingSpaceModel
    )
    _, embed_question = space_model(model_name)
    assert embed_question("Which colours?") == [0.6, 0.8]
    assert RecordingSpaceModel.asked == [padding]
    assert SIGLIP_TEXT["text"] == {
        "padding": "max_length",
        "max_length": 64,
        "truncation": True,
    }
