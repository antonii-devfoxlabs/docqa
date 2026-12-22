import json
from pathlib import Path

import pytest

from docqa import route
from docqa.ingest import Metadata, Passage
from docqa.route import (
    NONE,
    PARTS,
    SURE,
    VERSION,
    Route,
    build_prompt,
    choose,
    first_tokens,
    labels_for,
    narrowed,
    part_of,
    routed_scores,
    scores_path,
)


def passage(source: str, access: str = "public") -> Passage:
    return Passage(
        source=source,
        heading="A heading",
        text="Some text.",
        meta=Metadata(title="A title", date="", author="", access=access),
    )


def test_every_file_is_in_one_part_only() -> None:
    files = [name for names, _ in PARTS.values() for name in names]
    assert len(files) == len(set(files))


def test_part_of_names_the_part_or_nothing() -> None:
    assert part_of("stockist-api.md") == "stockists"
    assert part_of("staff-handbook.md") == "staff"
    assert part_of("new-file.md") == ""


def test_a_customer_is_not_offered_the_staff_part() -> None:
    passages = [
        passage("returns-policy.md"),
        passage("stockist-api.md"),
        passage("staff-handbook.md", "staff"),
    ]
    # A customer may read the first two passages, staff all three.
    assert labels_for(passages, {1, 2}) == ["orders", "stockists", NONE]
    assert labels_for(passages, {1, 2, 3}) == [
        "orders",
        "stockists",
        "staff",
        NONE,
    ]


def test_prompt_counts_the_parts_and_lists_each_condition() -> None:
    prompt = build_prompt("Q?", ["orders", "products", "stockists", NONE])
    lines = prompt.splitlines()
    assert "in three parts" in lines[0]
    assert lines[1] == f"- orders: {PARTS['orders'][1]}."
    assert (
        lines[4] == f"- {NONE}: the question fits no part, or more than one."
    )
    assert lines[5] == "Answer with the part's name only."
    assert prompt.endswith("\n\nQuestion: Q?")
    assert "in four parts" in build_prompt("Q?", [*PARTS, NONE])


def test_choose_takes_the_likeliest_label_when_sure() -> None:
    scores = {"orders": 0.95, "products": 0.03, NONE: 0.02}
    assert choose(scores) == Route("orders", 0.95, "orders")


def test_choose_narrows_nothing_below_sure() -> None:
    scores = {"orders": 0.6, "products": 0.3, NONE: 0.1}
    assert choose(scores) == Route("orders", 0.6, "")
    assert choose(scores, sure=0.5).part == "orders"


def test_choose_narrows_nothing_for_none() -> None:
    assert choose({"orders": 0.01, NONE: 0.99}).part == ""


def test_sure_is_a_probability() -> None:
    assert 0 < SURE < 1


def test_narrowed_keeps_the_part_or_everything() -> None:
    passages = [
        passage("returns-policy.md"),
        passage("lamp-shades.md"),
        passage("gift-cards.md"),
    ]
    allowed = {1, 2, 3}
    assert narrowed(passages, allowed, Route("orders", 0.95, "orders")) == {
        1,
        3,
    }
    assert narrowed(passages, allowed, Route(NONE, 0.97, "")) == allowed


def test_narrowed_never_adds_a_passage_the_reader_may_not_read() -> None:
    passages = [
        passage("staff-handbook.md", "staff"),
        passage("gift-cards.md"),
    ]
    routed = narrowed(passages, {2}, Route("staff", 0.99, "staff"))
    assert routed == set()


class FakeTokenizer:
    """Splits a label into tokens the way Qwen3's tokenizer does for these
    labels: "stockists" is "stock" then "ists"."""

    def __call__(
        self, text: str, add_special_tokens: bool = True
    ) -> dict[str, list[int]]:
        pieces = {"stockists": ["stock", "ists"], "stock": ["stock", "s"]}
        return {
            "input_ids": [hash(piece) for piece in pieces.get(text, [text])]
        }


def test_first_tokens_refuses_labels_that_start_alike() -> None:
    generator = (FakeTokenizer(), None)
    assert len(first_tokens(generator, ["orders", "stockists"])) == 2  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="same token"):
        first_tokens(generator, ["stockists", "stock"])  # type: ignore[arg-type]


def test_routed_scores_saves_and_reuses(
    tmp_path: Path, router_calls: list[tuple[str, list[str]]]
) -> None:
    labels = ["orders", "products", NONE]
    asked = [("Where are my orders?", labels), ("Mugs?", labels)]
    scores, count = routed_scores(tmp_path, asked)
    assert count == 2
    assert max(scores[0], key=lambda name: scores[0][name]) == "orders"
    assert max(scores[1], key=lambda name: scores[1][name]) == NONE
    again, count = routed_scores(tmp_path, asked)
    assert again == scores
    assert count == 0
    assert len(router_calls) == 2
    saved = json.loads(scores_path(tmp_path, route.ROUTER).read_text())
    assert saved["made_by"] == {"version": VERSION, "router": route.ROUTER}


def test_routed_scores_keeps_each_label_set_apart(
    tmp_path: Path, router_calls: list[tuple[str, list[str]]]
) -> None:
    # The same question offered other labels is another prompt.
    routed_scores(tmp_path, [("Q?", ["orders", NONE])])
    _, count = routed_scores(tmp_path, [("Q?", ["orders", "staff", NONE])])
    assert count == 1


def test_routed_scores_works_out_again_after_a_new_version(
    tmp_path: Path,
    router_calls: list[tuple[str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routed_scores(tmp_path, [("Q?", ["orders", NONE])])
    monkeypatch.setattr(route, "VERSION", VERSION + 1)
    _, count = routed_scores(tmp_path, [("Q?", ["orders", NONE])])
    assert count == 1
