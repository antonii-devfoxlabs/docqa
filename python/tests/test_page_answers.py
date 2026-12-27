import base64
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from google.genai import Client as GoogleClient
from google.genai import types
from openai import OpenAI
from test_pages import drawn, fake_patches, small
from test_pictures import PIXEL, anthropic_client

from docqa.answers import DECLINE
from docqa.cli import main
from docqa.page_answers import (
    ANSWER_TOKENS,
    CITED,
    NO_PAGE,
    NO_SOURCE,
    PAGE_ANSWER,
    PageAnswerCase,
    answer_right,
    check_each,
    check_pages,
    load_page_answer_cases,
    page_claims,
    page_content,
    read_anthropic,
    read_google,
    read_openai,
)
from docqa.pages import Page, read_pages
from docqa.pictures import Picture
from docqa.providers import HOSTED
from docqa.readers import READERS

REPOSITORY = Path(__file__).parents[2]
# The fixtures of test_pages, used here: a folder of three PDFs drawn
# once, a copy of it per test, and a fake late-interaction model.
FIXTURES = (drawn, small, fake_patches)


def page(document: str, number: int, access: str = "staff") -> Page:
    """A page that was never drawn: enough for the checks of answers."""
    name = f"{document.removesuffix('.pdf')}-p{number:02d}.png"
    return Page(document, number, access, "", Picture(name, access, name))


SENT = [page("trading-review.pdf", 2), page("trading-review.pdf", 1)]


def test_a_page_named_in_the_middle_of_a_sentence_cites_it() -> None:
    written = (
        "[1] The chart on page [1] shows that the shop made €5,544 in "
        "revenue in September."
    )
    assert page_claims(written) == [(written, [1, 1])]


def test_numbers_after_a_full_stop_belong_to_the_sentence_before() -> None:
    written = "November brought the most. [1] Orders peaked in October [2]."
    assert page_claims(written) == [
        ("November brought the most. [1]", [1]),
        ("Orders peaked in October [2].", [2]),
    ]


def test_a_page_label_does_not_end_a_sentence() -> None:
    written = "See trading-review.pdf p. 2 [1]. It says 7,184 [2]"
    assert page_claims(written) == [
        ("See trading-review.pdf p. 2 [1].", [1]),
        ("It says 7,184 [2]", [2]),
    ]


def test_check_pages_turns_numbers_into_labels_and_drops_the_rest() -> None:
    written = (
        "November brought in the most revenue, €7,184. [1] Orders peaked "
        "in October [3]. The shop is doing well."
    )
    answer = check_pages(written, SENT)
    assert [claim.verdict for claim in answer.claims] == [
        CITED,
        NO_PAGE,
        NO_SOURCE,
    ]
    assert answer.claims[0].labels == ["trading-review.pdf p. 2"]
    assert answer.text == "November brought in the most revenue, €7,184. [1]"
    assert answer.sources == ["trading-review.pdf p. 2"]


def test_an_answer_with_no_claim_left_declines() -> None:
    answer = check_pages("Revenue grew every month.", SENT)
    assert answer.text == f"{DECLINE}."
    assert answer.sources == []
    declined = check_pages("I don't know.", SENT)
    assert declined.text == f"{DECLINE}."
    assert declined.claims == []


def test_a_right_answer_matches_every_pattern_and_does_not_decline() -> None:
    case = PageAnswerCase(
        "q", "pixels", "staff", ["trading-review.pdf p. 2"], ["5[,.]?544"]
    )
    assert answer_right(case, check_pages("It made €5,544. [1]", SENT))
    assert not answer_right(case, check_pages("It made €6,696. [1]", SENT))
    assert not answer_right(case, check_pages("It made €5,544.", SENT))
    none = PageAnswerCase("q", "none", "staff", [], [])
    assert answer_right(none, check_pages("I don't know.", SENT))
    assert not answer_right(none, check_pages("It made €5,544. [1]", SENT))


def test_a_decline_that_cites_a_page_cites_nothing() -> None:
    answer = check_pages("I don't know [2].", SENT)
    assert answer.text == f"{DECLINE}."
    assert answer.sources == []
    assert answer.claims == []
    answer = check_pages(
        "It made €5,544 [1]. I don't know the rest [2].", SENT
    )
    assert answer.text == "It made €5,544 [1]."
    assert answer.sources == ["trading-review.pdf p. 2"]


def test_pages_asked_alone_are_cited_by_code_not_by_the_model() -> None:
    answers = ["It made €5,544 [1].", "I don't know [1]."]
    answer = check_each(answers, SENT)
    assert answer.text == "It made €5,544. [1]"
    assert answer.sources == ["trading-review.pdf p. 2"]
    answer = check_each(["I don't know.", "The title is Autumn [2]."], SENT)
    assert answer.text == "The title is Autumn. [2]"
    assert answer.sources == ["trading-review.pdf p. 1"]
    assert [claim.verdict for claim in answer.claims] == [CITED]
    answer = check_each(["It made €5,544.", "Autumn, it says [2]."], SENT)
    assert answer.text == "It made €5,544. [1] Autumn, it says. [2]"
    assert answer.sources == [page.label for page in SENT]
    assert check_each(["[1]", "I don't know"], SENT).text == f"{DECLINE}."


def test_a_page_number_inside_a_sentence_leaves_one_space() -> None:
    answers = ["The code [1] is on the returns form.", "I don't know."]
    answer = check_each(answers, SENT)
    assert answer.text == "The code is on the returns form. [1]"


def test_page_content_sends_pictures_text_or_both(drawn: Path) -> None:
    pages = [p for p in read_pages(drawn) if p.document == "returns-form.pdf"]
    images = drawn / ".docqa" / "page-images"
    question = "Which code means broken?"
    assert page_content(question, pages, "images", drawn) == [
        "[1] returns-form.pdf p. 1",
        images / "returns-form-p01.png",
        PAGE_ANSWER,
        "Question: Which code means broken?",
    ]
    text = page_content(question, pages, "text", drawn)
    assert not any(isinstance(part, Path) for part in text)
    assert text[1] == f"Text layer of page [1]:\n{pages[0].text}"
    both = page_content(question, pages, "both", drawn)
    assert both[1] == images / "returns-form-p01.png"
    assert both[2] == text[1]
    assert both[-2:] == [PAGE_ANSWER, "Question: Which code means broken?"]


@pytest.fixture
def fake_reader(monkeypatch: pytest.MonkeyPatch) -> list[list[str | Path]]:
    """No vision-language model is loaded: the fake one answers with the
    words of the first picture's file name, cited [1], or "I don't know."
    when it was sent no picture. Returns what each call was sent."""
    sent: list[list[str | Path]] = []

    def vision_model(name: str = "") -> Any:
        def write(content: list[str | Path], tokens: int) -> str:
            assert tokens == ANSWER_TOKENS
            sent.append(content)
            pictures = [part for part in content if isinstance(part, Path)]
            if not pictures:
                return "I don't know."
            return f"It is {pictures[0].stem}. [1]"

        return write

    monkeypatch.setattr("docqa.cli.vision_model", vision_model)
    return sent


def test_docqa_ask_pages_cites_the_document_and_page(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
    fake_reader: list[list[str | Path]],
) -> None:
    arguments = ["docqa", "ask-pages", str(small), "trading review p02"]
    monkeypatch.setattr("sys.argv", [*arguments, "--reader", "staff"])
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("sent as images: [1] trading-review.pdf p. 2")
    assert lines[1] == (
        "page cited: It is trading-review-p02. [1] (trading-review.pdf p. 2)"
    )
    assert lines[-1] == "Sources: trading-review.pdf p. 2"
    assert len([p for p in fake_reader[0] if isinstance(p, Path)]) == 3


def test_docqa_ask_pages_each_sends_one_page_per_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
    fake_reader: list[list[str | Path]],
) -> None:
    arguments = ["docqa", "ask-pages", str(small), "trading review p02"]
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--reader", "staff", "--each"]
    )
    main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("sent as images, each alone: [1] trading")
    assert len(fake_reader) == 3
    for content in fake_reader:
        assert len([p for p in content if isinstance(p, Path)]) == 1
    answer = lines[-3]
    assert answer.startswith("It is trading-review-p02. [1] It is ")
    assert answer.endswith("[3]")
    assert lines[-1].startswith("Sources: trading-review.pdf p. 2, ")


def test_docqa_ask_pages_sends_a_customer_no_staff_page(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
    fake_reader: list[list[str | Path]],
) -> None:
    arguments = ["docqa", "ask-pages", str(small), "trading review p02"]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    out = capsys.readouterr().out
    assert "trading-review" not in out.splitlines()[0]
    staff = {p.image.name for p in read_pages(small) if p.access == "staff"}
    pictures = [p.name for p in fake_reader[0] if isinstance(p, Path)]
    assert pictures and not set(pictures) & staff
    assert READERS["customer"] == ["public"]


def test_a_local_answer_is_saved_and_not_asked_again(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    fake_patches: list[str],
    fake_reader: list[list[str | Path]],
) -> None:
    arguments = ["docqa", "ask-pages", str(small), "care guide p06"]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    main()
    assert len(fake_reader) == 1
    monkeypatch.setattr("sys.argv", [*arguments, "--from", "text"])
    main()
    assert len(fake_reader) == 2
    out = capsys.readouterr().out
    assert out.endswith(f"{DECLINE}.\n\nSources: none\n")


def test_docqa_page_answers_counts_each_kind_and_lists_misses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    small: Path,
    tmp_path: Path,
    fake_patches: list[str],
    fake_reader: list[list[str | Path]],
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "care guide p06",
                    "kind": "pixels",
                    "pages": ["care-guide.pdf p. 6"],
                    "must": ["p06"],
                },
                {
                    "question": "trading review p09",
                    "kind": "layer",
                    "reader": "staff",
                    "pages": ["trading-review.pdf p. 9"],
                    "must": ["p10"],
                },
                {
                    "question": "trading review p09",
                    "kind": "none",
                    "pages": [],
                    "must": [],
                },
                {
                    "question": "care guide p06",
                    "kind": "pixels",
                    "pages": ["care-guide.pdf p. 5"],
                    "must": ["p06"],
                },
            ]
        ),
        encoding="utf-8",
    )
    arguments = ["docqa", "page-answers", str(small), str(cases)]
    monkeypatch.setattr("sys.argv", [*arguments, "--misses"])
    main()
    out = capsys.readouterr().out
    assert out.startswith(
        "kind    cases  sent  right  cited  only  declined\n"
        "layer       1     1      0      1     1         0\n"
        "none        1     -      0      -     -         0\n"
        "pixels      2     1      2      1     1         0\n"
        "right: 2 of 4\n"
    )
    assert (
        "layer: trading review p09\n  wanted trading-review.pdf p. 9" in out
    )
    assert "  wrote: It is trading-review-p09. [1]\n" in out
    assert "  wanted care-guide.pdf p. 6;" not in out
    assert "pixels: care guide p06\n  wanted care-guide.pdf p. 5;" in out
    assert out.endswith("  cited: care-guide.pdf p. 6\n")


def test_docqa_page_answers_refuses_a_case_for_a_missing_page(
    monkeypatch: pytest.MonkeyPatch, small: Path, tmp_path: Path
) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(
        '[{"question": "q", "kind": "layer", "pages": ["gone.pdf p. 1"],'
        ' "must": ["x"]}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv", ["docqa", "page-answers", str(small), str(cases)]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        f"docqa: {cases} names a page that is not in the folder: "
        "gone.pdf p. 1"
    )


def test_the_page_answer_cases_name_real_pages_a_reader_may_see() -> None:
    pages = {p.label: p for p in read_pages(REPOSITORY / "pages")}
    cases = load_page_answer_cases(REPOSITORY / "evals" / "page_answers.json")
    assert {case.kind for case in cases} == {"pixels", "layer", "none"}
    for case in cases:
        if case.kind == "none":
            assert case.pages == [] and case.must == []
            continue
        assert case.pages and case.must, case.question
        for label in case.pages:
            assert pages[label].access in READERS[case.reader], case.question


def test_read_anthropic_sends_each_page_after_its_number(
    drawn: Path,
) -> None:
    sent: list[dict[str, Any]] = []
    read = read_anthropic(anthropic_client(sent), HOSTED["anthropic"])
    picture = drawn / "a.png"
    picture.write_bytes(PIXEL)
    assert read(["[1] a.pdf p. 1", picture, PAGE_ANSWER, "Question: q"]) == (
        "A screenshot."
    )
    content = sent[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == [
        "text",
        "image",
        "text",
        "text",
    ]
    assert content[0] == {"type": "text", "text": "[1] a.pdf p. 1"}
    assert content[1]["source"]["data"] == (
        base64.b64encode(PIXEL).decode("ascii")
    )


def test_read_google_sends_texts_and_pictures_in_order(
    tmp_path: Path,
) -> None:
    picture = tmp_path / "a.png"
    picture.write_bytes(PIXEL)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "interaction_1",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "It is 9. [1]"}],
                    }
                ],
            },
        )

    client = GoogleClient(
        api_key="a-test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(answer))
        ),
    )
    read = read_google(client, HOSTED["google"])
    assert read(["[1] a.pdf p. 1", picture, "Question: q"]) == "It is 9. [1]"
    content = sent[0]["input"][0]["content"]
    assert [part["type"] for part in content] == ["text", "image", "text"]
    assert content[1]["mime_type"] == "image/png"


def test_read_openai_looks_at_each_page_in_high_detail(
    tmp_path: Path,
) -> None:
    picture = tmp_path / "a.png"
    picture.write_bytes(PIXEL)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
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
                                "text": "It is 9. [1]",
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
    read = read_openai(client, HOSTED["openai"])
    assert read(["[1] a.pdf p. 1", picture, "Question: q"]) == "It is 9. [1]"
    content = sent[0]["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": "[1] a.pdf p. 1"}
    assert content[1]["type"] == "input_image"
    assert content[1]["detail"] == "high"
    assert content[1]["image_url"].startswith("data:image/png;base64,")


def test_the_misses_help_names_both_kinds_of_miss(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", "page-answers", "--help"])
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit):
        main()
    shown = " ".join(capsys.readouterr().out.split())
    assert "was not right, or cited a page that does not answer it" in shown
