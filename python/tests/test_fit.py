from typing import cast

import pytest
import torch
from test_quantise import tiny_model
from transformers import GPT2Config, GraniteConfig, Qwen3Config

from docqa.context import Generator
from docqa.fit import (
    Context,
    Fit,
    Speed,
    context_of,
    measure_speed,
    read_model,
)
from docqa.quantise import GROUP, count_weights, quantise_model


class WordTokenizer:
    """Gives each word of a text one token: enough to run a tiny model."""

    def __call__(self, text: str, return_tensors: str) -> dict[str, object]:
        numbers = [len(word) for word in text.split()]
        return {"input_ids": torch.tensor([numbers])}


def test_one_token_of_qwen3_keeps_114_688_bytes() -> None:
    # The numbers of Qwen3 1.7B's config.json.
    context = Context(layers=28, heads=8, size=128, longest=40_960)
    assert context.bytes_per_token == 114_688


def test_context_grows_with_the_tokens_and_with_the_users() -> None:
    context = Context(layers=28, heads=8, size=128, longest=40_960)
    one = context.gigabytes(1000)
    assert one == pytest.approx(0.114688)
    assert context.gigabytes(3000) == pytest.approx(3 * one)
    assert context.gigabytes(1000, users=5) == pytest.approx(5 * one)


def test_a_missing_head_size_is_the_width_shared_among_the_heads() -> None:
    # Granite's and OLMo 2's configs name no head size.
    config = GraniteConfig(
        hidden_size=2048, num_attention_heads=16, num_key_value_heads=4
    )
    assert context_of(config).size == 128


def test_a_model_with_another_kind_of_layer_is_refused_by_name() -> None:
    config = Qwen3Config(num_hidden_layers=2)
    config.layer_types = ["full_attention", "linear_attention"]
    with pytest.raises(ValueError, match="does not cover: linear_attention"):
        context_of(config)


def test_weights_are_counted_without_holding_any(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tiny_model(tied=True).config
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained", lambda name: config
    )
    for bits in (16, 8, 4):
        real = count_weights(tiny_model(tied=True), bits, GROUP)
        assert read_model("any/name", bits, GROUP)[0] == real


@pytest.mark.parametrize("tied", [True, False])
def test_counting_agrees_with_rounding(tied: bool) -> None:
    counted = count_weights(tiny_model(tied), 4, GROUP)
    rounded = quantise_model(tiny_model(tied), 4, GROUP, write=False)
    assert counted.gigabytes == rounded.gigabytes
    assert counted.quantised > 0


def test_sixteen_bits_round_nothing() -> None:
    model = tiny_model(tied=True)
    counted = count_weights(model, 16, GROUP)
    total = sum(parameter.numel() for parameter in model.parameters())
    assert (counted.quantised, counted.scales) == (0, 0)
    assert counted.gigabytes == pytest.approx(total * 2 / 1e9)


def test_the_weights_are_held_once_and_the_context_once_a_user() -> None:
    fit = Fit(weights=3.0, each=0.5, users=4, free=6.0)
    assert fit.context == 2.0
    assert fit.needed == 5.0
    assert fit.fits
    assert fit.most_users == 6


def test_weights_that_do_not_fit_leave_room_for_nobody() -> None:
    fit = Fit(weights=8.0, each=0.5, users=1, free=6.0)
    assert not fit.fits
    assert fit.most_users == 0


def test_a_run_holds_the_bytes_the_sum_says() -> None:
    model = tiny_model(tied=True)
    generator = cast("Generator", (WordTokenizer(), model))
    speed = measure_speed(generator, "one two three", users=2, tokens=5)
    context = context_of(model.config)
    # The last token is written and never read, so it keeps nothing.
    tokens = 3 + 5 - 1
    assert speed.read == 3
    assert speed.context_bytes == context.bytes_per_token * tokens * 2


def test_together_is_every_users_speed_added_up() -> None:
    speed = Speed(
        users=4, read=300, first=1.0, writing=2.0, tokens=41, context_bytes=1
    )
    assert speed.each == 20.0
    assert speed.together == 80.0
    assert speed.wait == 3.0


def test_a_group_that_cuts_a_row_unevenly_is_refused() -> None:
    # tiny_model's rows are not a multiple of 100; counting used to round
    # the number of scales down and print a memory no file could take.
    with pytest.raises(ValueError, match="does not split into groups of 100"):
        count_weights(tiny_model(tied=True), bits=4, group=100)


def test_a_model_that_compresses_its_keys_and_values_is_refused() -> None:
    # DeepSeek-V3's and GLM-4.7-Flash's configs name no layer_types, and
    # the plain sum was many times too big for them.
    config = Qwen3Config(num_hidden_layers=2)
    config.kv_lora_rank = 512
    with pytest.raises(ValueError, match="compresses its keys and values"):
        context_of(config)


def test_a_config_without_key_value_heads_is_refused() -> None:
    # GPT-2's config: the command used to end in a traceback.
    with pytest.raises(ValueError, match="no num_key_value_heads"):
        context_of(GPT2Config())
