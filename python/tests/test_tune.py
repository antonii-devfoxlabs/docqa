"""docqa tune: what one batch looks like, and a real adapter trained on a
model small enough to build in a test."""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from test_teach import Letters, tiny_model

from docqa import tune
from docqa.examples import Example

# The first letters of the places differ, so each is one token of Letters.
EXAMPLES = [
    Example("How many orders?", "tables", "a", "hand"),
    Example("Can I return it?", "text", "b", "hand"),
    Example("How many, and why?", "both", "c", "hand"),
    Example("How many mugs?", "tables", "d", "hand"),
]


@pytest.fixture(autouse=True)
def told_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """tables and text start with one letter, which Letters cannot tell
    apart, so the scores are read at the letters T, t and b."""
    monkeypatch.setattr(
        "docqa.tune.first_tokens", lambda *_: [ord("T"), ord("t"), ord("b")]
    )
    monkeypatch.setattr(
        "docqa.tune.example_tokens",
        lambda _, question, answer: (
            [ord(letter) for letter in question + answer + "\n"],
            len(question),
        ),
    )


def pupil() -> Any:
    return Letters(), tiny_model()


def test_only_the_answers_are_corrected() -> None:
    batch = tune.side_by_side([([5, 6, 7, 8], 2), ([5, 9], 1)])
    assert batch["input_ids"].tolist() == [[5, 6, 7, 8], [5, 9, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    skip = tune.SKIP
    assert batch["labels"].tolist() == [
        [skip, skip, 7, 8],
        [skip, 9, skip, skip],
    ]


def test_a_new_adapter_changes_no_answer() -> None:
    generator = pupil()
    before = tune.check(generator, EXAMPLES)
    after = tune.check(tune.add_adapter(generator, 2, seed=0), EXAMPLES)
    assert after.loss == pytest.approx(before.loss)
    assert after.places == before.places


def test_training_moves_the_adapter_and_nothing_else() -> None:
    generator = tune.add_adapter(pupil(), 2, seed=0)
    model = cast(torch.nn.Module, generator[1])
    start = {
        name: weight.clone() for name, weight in model.named_parameters()
    }
    losses = list(tune.tune(generator, EXAMPLES, rate=0.01, rounds=8))
    assert losses[-1] < losses[0]
    for name, weight in model.named_parameters():
        moved = not torch.equal(weight, start[name])
        assert moved == ("lora_" in name), name


def test_the_adapter_holds_two_narrow_tables_for_each_wide_one() -> None:
    generator = tune.add_adapter(pupil(), 2, seed=0)
    shapes = {
        name.split("layers.0.")[1]: tuple(weight.shape)
        for name, weight in cast(
            torch.nn.Module, generator[1]
        ).named_parameters()
        if "layers.0." in name and "v_proj" in name
    }
    assert shapes == {
        "self_attn.v_proj.base_layer.weight": (16, 32),
        "self_attn.v_proj.lora_A.default.weight": (2, 32),
        "self_attn.v_proj.lora_B.default.weight": (16, 2),
    }


def test_more_right_answers_win_then_the_smaller_loss() -> None:
    two = tune.Checked(0.9, ["tables", "text", "text", "text"], [])
    three = tune.Checked(1.5, ["tables", "text", "both", "text"], [])
    surer = tune.Checked(0.5, ["tables", "text", "text", "text"], [])
    assert tune.better(two, None, EXAMPLES)
    assert tune.better(three, two, EXAMPLES)
    assert not tune.better(two, three, EXAMPLES)
    assert tune.better(surer, two, EXAMPLES)
    assert not tune.better(two, two, EXAMPLES)


def test_a_saved_adapter_answers_as_it_did(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    generator = tune.add_adapter(pupil(), 2, seed=0)
    list(tune.tune(generator, EXAMPLES, rate=0.01, rounds=4))
    trained = tune.check(generator, EXAMPLES)
    model = cast(Any, generator[1])
    model.peft_config["default"].base_model_name_or_path = "tiny"
    model.save_pretrained(str(tmp_path), save_embedding_layers=False)
    asked = []

    def fresh(name: str) -> Any:
        asked.append(name)
        return pupil()

    monkeypatch.setattr("docqa.tune.load_generator", fresh)
    loaded = tune.check(tune.load_tuned(tmp_path), EXAMPLES)
    assert asked == ["tiny"]
    assert loaded.places == trained.places
    assert loaded.loss == pytest.approx(trained.loss)
