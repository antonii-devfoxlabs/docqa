import csv
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic

from docqa import answers
from docqa.cli import main
from docqa.generate import MODEL
from docqa.ingest import Metadata, Passage
from docqa.links import (
    INSTRUCTION,
    LINKS_FILE,
    MAKERS,
    PRODUCTS,
    RELATION,
    RIGHT,
    UNKNOWN,
    WRONG,
    Link,
    build_prompt,
    known_maker,
    link_verdict,
    propose_links,
    read_link_file,
    read_links,
    score_links,
)

REPOSITORY = Path(__file__).parents[2]
DATA = REPOSITORY / "data"
WORKSHOP = "the workshop in Portugal"
KILNWORTH = "Kilnworth Ceramics"
CHECKED = [
    Link("Harbour Large", RELATION, WORKSHOP, "harbour-range.md"),
    Link("mug, gold rim", RELATION, KILNWORTH, "kilnworth-price-list.md"),
]


def passage(source: str, text: str) -> Passage:
    meta = Metadata("Title", "2026-10-05", "Author", "public")
    return Passage(source, "Heading", text, meta)


def test_a_line_of_three_parts_is_a_link() -> None:
    links, unknown = read_links(
        "Harbour Large | made by | the workshop in Portugal",
        "harbour-range.md",
    )
    assert links == [
        Link("Harbour Large", "made by", WORKSHOP, "harbour-range.md")
    ]
    assert unknown == []


@pytest.mark.parametrize(
    "reply",
    [
        "none",
        "mug | none | none",
        "mug | made by | none",
        "mug | sold in | Portugal",
        "All other products are not mentioned, so: none.",
        "mug | made by",
    ],
)
def test_a_line_that_names_no_maker_is_no_link(reply: str) -> None:
    assert read_links(reply, "help-faq.md") == ([], [])


def test_the_product_is_read_whatever_its_capitals_and_marks() -> None:
    links, _ = read_links("- **Mug** | Made by | Kilnworth", "a.md")
    assert links == [Link("mug", "made by", "Kilnworth", "a.md")]


def test_a_product_the_shop_does_not_sell_is_named_apart() -> None:
    links, unknown = read_links(
        "teapot | made by | Kilnworth\nlarge mug | made by | Kilnworth",
        "kilnworth-price-list.md",
    )
    assert links == []
    assert unknown == ["teapot", "large mug"]


def test_a_link_said_twice_in_one_reply_is_kept_once() -> None:
    reply = "mug | made by | the workshop\nmug | made by | the workshop"
    links, _ = read_links(reply, "a.md")
    assert len(links) == 1


@pytest.mark.parametrize(
    ("name", "maker"),
    [
        ("Kilnworth Ceramics Ltd", KILNWORTH),
        ("same workshop as the shop's mugs", WORKSHOP),
        ("a workshop in Portugal", WORKSHOP),
        ("Inês and three other potters", WORKSHOP),
        ("the product team", None),
        # Words of both makers: the name stands for neither.
        ("Kilnworth, not the workshop", None),
    ],
)
def test_a_makers_name_stands_for_one_known_maker_or_none(
    name: str, maker: str | None
) -> None:
    assert known_maker(name) == maker


def test_a_link_is_right_wrong_or_names_no_known_maker() -> None:
    assert (
        link_verdict(
            Link("Harbour Large", RELATION, "a Portuguese workshop", "a.md"),
            CHECKED,
        )
        == RIGHT
    )
    assert (
        link_verdict(
            Link("mug, gold rim", RELATION, "the workshop", "a.md"), CHECKED
        )
        == WRONG
    )
    assert (
        link_verdict(
            Link("mug", RELATION, "the product team", "a.md"), CHECKED
        )
        == UNKNOWN
    )


def test_the_score_counts_what_was_found_missed_and_named() -> None:
    proposed = [
        Link("Harbour Large", RELATION, "the workshop", "a.md"),
        Link("Harbour Large", RELATION, "workshop in Portugal", "b.md"),
        Link("mug", RELATION, "Kilnworth Ceramics Ltd", "c.md"),
        Link("mug", RELATION, "the product team", "d.md"),
    ]
    score = score_links(proposed, CHECKED)
    assert score.found == [CHECKED[0]]
    assert score.missed == [CHECKED[1]]
    assert score.counts == {RIGHT: 2, WRONG: 1, UNKNOWN: 1}
    assert score.names == 4


def test_the_prompt_lists_every_product_then_the_passage() -> None:
    prompt = build_prompt(passage("harbour-range.md", "Made in Portugal."))
    assert prompt.startswith(INSTRUCTION)
    for product in PRODUCTS:
        assert product in INSTRUCTION
    assert prompt.endswith(
        "Passage, from harbour-range.md, Heading:\nMade in Portugal."
    )


def test_every_passage_is_read_and_a_link_from_two_files_kept_twice() -> None:
    passages = [
        passage("harbour-range.md", "Made in Portugal."),
        passage("kilnworth-price-list.md", "Not the Harbour range."),
        passage("help-faq.md", "Opening hours."),
    ]
    asked: list[str] = []

    def answer(prompt: str) -> str:
        asked.append(prompt)
        if "help-faq.md" in prompt:
            return "none"
        return "Harbour Large | made by | the workshop in Portugal"

    proposed = propose_links(passages, answer)
    assert len(asked) == 3
    assert [link.source for link in proposed.links] == [
        "harbour-range.md",
        "kilnworth-price-list.md",
    ]
    assert proposed.seconds >= 0


def test_the_products_are_the_ones_the_order_lines_hold() -> None:
    with (DATA / "order_lines.csv").open(encoding="utf-8") as file:
        sold = {row["product"] for row in csv.DictReader(file)}
    assert sold == set(PRODUCTS)


def test_every_checked_link_names_a_product_and_a_file_that_says_so() -> None:
    checked = read_link_file(DATA / LINKS_FILE)
    assert checked
    for link in checked:
        assert link.subject in PRODUCTS
        assert link.relation == RELATION
        assert link.object in MAKERS
        text = (REPOSITORY / "documents" / link.source).read_text(
            encoding="utf-8"
        )
        # The file names the maker in one of the words a person reads
        # it by.
        assert any(word in text.lower() for word in MAKERS[link.object])


@pytest.fixture
def linked(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No model is loaded: the Harbour page links Harbour Large to the
    workshop, the price list links the plain mug to Kilnworth and names
    teapots, the lamp shades page gives a maker no rule knows, and every
    other passage names no maker. Every prompt is kept."""
    prompts: list[str] = []

    def reply(
        generator: object,
        prompt: str,
        max_tokens: int,
        system: str = "",
        seed: int | None = None,
    ) -> str:
        prompts.append(prompt)
        if "from harbour-range.md" in prompt:
            return "Harbour Large | made by | the same workshop"
        if "from kilnworth-price-list.md" in prompt:
            return "mug | made by | Kilnworth\nteapot | made by | Kilnworth"
        if "from lamp-shades.md" in prompt:
            return "paper shade | made by | a weaver"
        return "none"

    monkeypatch.setattr(answers, "load_splitter", lambda name="": None)
    monkeypatch.setattr(answers, "reply", reply)
    return prompts


def test_docqa_links_prints_each_link_and_how_the_model_did(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    linked: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", "ingest", str(documents)])
    main()
    capsys.readouterr()
    monkeypatch.setattr(
        "sys.argv",
        [
            "docqa",
            "links",
            str(documents),
            "--local",
            "--links",
            str(DATA / LINKS_FILE),
        ],
    )
    main()
    out = capsys.readouterr().out
    assert (
        "right          Harbour Large | made by | the same workshop"
        "  (harbour-range.md)\n"
    ) in out
    assert (
        "wrong          mug | made by | Kilnworth"
        "  (kilnworth-price-list.md)\n"
    ) in out
    assert (
        "no known maker paper shade | made by | a weaver  (lamp-shades.md)\n"
    ) in out
    assert "names written for the makers: 3\n" in out
    assert "right 1, wrong 1, no known maker 1\n" in out
    assert "checked links found: 1 of 4\n" in out
    assert (
        "  missed: mug, gold rim | made by | Kilnworth Ceramics"
        "  (kilnworth-price-list.md)\n"
    ) in out
    # The price list is for staff only, and so is its link.
    assert "from files only staff may read: 1\n" in out
    assert "products the shop does not sell: teapot\n" in out
    assert len(linked) == 134


def test_docqa_links_asks_the_model_nothing_new_the_second_time(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    linked: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", "ingest", str(documents)])
    main()
    arguments = ["docqa", "links", str(documents), "--local"]
    arguments += ["--links", str(DATA / LINKS_FILE)]
    monkeypatch.setattr("sys.argv", arguments)
    main()
    main()
    assert len(linked) == 134


def test_docqa_links_asks_the_hosted_model_of_the_provider_named(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["docqa", "ingest", str(documents)])
    main()
    capsys.readouterr()
    monkeypatch.setattr("docqa.cli.load_dotenv", lambda *args: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    arguments = ["docqa", "links", str(documents)]
    arguments += ["--links", str(DATA / LINKS_FILE)]
    monkeypatch.setattr("sys.argv", [*arguments, "--provider", "openai"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: OPENAI_API_KEY is not set; put it in a .env file, or "
        "propose the links with --local"
    )
    sent: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body)
        prompt = body["messages"][0]["content"]
        text = "none"
        if "from harbour-range.md" in prompt:
            text = "Harbour Large | made by | the workshop in Portugal"
        return httpx2.Response(
            200,
            json={
                "id": "msg_01DocQATest",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 300, "output_tokens": 20},
            },
        )

    def client() -> Anthropic:
        return Anthropic(
            api_key="sk-ant-api03-a-test-key-Ab12",
            http_client=httpx2.Client(transport=httpx2.MockTransport(answer)),
            max_retries=0,
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-a-test-key-Ab12")
    monkeypatch.setattr("docqa.cli.anthropic_client", client)
    monkeypatch.setattr("sys.argv", arguments)
    main()
    out = capsys.readouterr().out
    assert out.startswith(
        "right          Harbour Large | made by | the workshop in Portugal"
        "  (harbour-range.md)\n"
    )
    assert "checked links found: 1 of 4\n" in out
    assert len(sent) == 134
    assert {request["model"] for request in sent} == {MODEL}
    assert sent[0]["messages"][0]["content"].startswith(INSTRUCTION)
    # Room for the hosted model's thinking as well as the links.
    assert {request["max_tokens"] for request in sent} == {1000}


def test_docqa_links_keeps_local_and_hosted_apart(
    monkeypatch: pytest.MonkeyPatch, documents: Path
) -> None:
    arguments = ["docqa", "links", str(documents)]
    monkeypatch.setattr(
        "sys.argv", [*arguments, "--local", "--provider", "google"]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --provider picks a hosted model; leave out --local"
    )
    monkeypatch.setattr("sys.argv", [*arguments, "--model", "Qwen/Qwen3-4B"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == (
        "docqa: --model names a local model; add --local"
    )
