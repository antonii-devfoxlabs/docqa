import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from docqa.quantise import (
    GROUP,
    Shrunk,
    describe,
    largest_level,
    quantise_group,
    quantise_model,
    quantise_tensor,
    restore_group,
)


def tiny_model(tied: bool) -> Qwen3ForCausalLM:
    """A Qwen3 with random weights, small enough to build in a test: no
    download. tied shares one table between the input and the output, as
    Qwen3 1.7B does; untied gives the output its own, as OLMo 2 does."""
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        tie_word_embeddings=tied,
    )
    model = Qwen3ForCausalLM(config)
    model.to(torch.bfloat16)
    return model


def test_the_largest_level_leaves_as_many_steps_below_zero_as_above() -> None:
    assert largest_level(8) == 127
    assert largest_level(4) == 7


def test_a_group_becomes_whole_numbers_and_one_scale() -> None:
    numbers, scale = quantise_group([0.5, -1.0, 0.25, 0.0], 4)
    assert scale == pytest.approx(1.0 / 7)
    # 0.5 / (1/7) = 3.5, rounded to the even 4, as Python's round does.
    assert numbers == [4, -7, 2, 0]


def test_a_restored_weight_is_at_most_half_a_scale_away() -> None:
    values = [0.013, -0.048, 0.031, 0.002, -0.017, 0.044]
    numbers, scale = quantise_group(values, 4)
    restored = restore_group(numbers, scale)
    for value, back in zip(values, restored, strict=True):
        assert abs(back - value) <= scale / 2 + 1e-12


def test_a_group_of_zeros_stays_zero() -> None:
    assert quantise_group([0.0, 0.0], 4) == ([0, 0], 0.0)


def test_one_large_weight_rounds_the_small_ones_of_its_group_to_zero() -> (
    None
):
    numbers, _ = quantise_group([0.01, -0.02, 0.015, 0.9], 4)
    assert numbers == [0, 0, 0, 7]


def test_a_tensor_is_rounded_group_by_group_as_quantise_group_does() -> None:
    torch.manual_seed(1)
    weight = torch.randn(3, 8, dtype=torch.float32)
    rounded = quantise_tensor(weight, 4, 4)
    for row in range(3):
        for start in (0, 4):
            values = weight[row, start : start + 4].tolist()
            numbers, scale = quantise_group(values, 4)
            expected = restore_group(numbers, scale)
            got = rounded[row, start : start + 4].tolist()
            # The tensor keeps its scales in 16 bits, the list in 64.
            assert got == pytest.approx(expected, rel=2e-3, abs=1e-6)


def test_a_rounded_group_takes_at_most_fifteen_values_in_four_bits() -> None:
    torch.manual_seed(2)
    weight = torch.randn(2, 256, dtype=torch.float32)
    rounded = quantise_tensor(weight, 4, 128)
    for row in range(2):
        for start in (0, 128):
            group = rounded[row, start : start + 128]
            assert len(set(group.tolist())) <= 15


def test_group_zero_gives_each_row_one_scale() -> None:
    torch.manual_seed(3)
    weight = torch.randn(4, 64, dtype=torch.float32)
    assert torch.equal(
        quantise_tensor(weight, 4, 0), quantise_tensor(weight, 4, 64)
    )


def test_smaller_groups_move_the_weights_less() -> None:
    torch.manual_seed(4)
    weight = torch.randn(8, 512, dtype=torch.float32)
    weight[0, 3] = 40.0
    errors = [
        (quantise_tensor(weight, 4, group) - weight).abs().mean().item()
        for group in (0, 128, 32)
    ]
    assert errors[0] > errors[1] > errors[2]


def test_a_row_that_does_not_split_into_groups_is_refused() -> None:
    with pytest.raises(ValueError, match="does not split into groups of 128"):
        quantise_tensor(torch.zeros(2, 100), 4, 128)


def test_quantising_a_model_rounds_its_layers_and_keeps_its_tables() -> None:
    model = tiny_model(tied=True)
    table = model.model.embed_tokens.weight.clone()
    layer = model.model.layers[0].mlp.down_proj.weight
    before = layer.clone()
    quantise_model(model, 4, GROUP)
    assert torch.equal(model.model.embed_tokens.weight, table)
    assert not torch.equal(layer, before)
    assert torch.equal(layer, quantise_tensor(before, 4, GROUP))


def test_an_untied_output_table_stays_in_sixteen_bits_too() -> None:
    model = tiny_model(tied=False)
    head = model.lm_head.weight.clone()
    quantise_model(model, 4, GROUP)
    assert torch.equal(model.lm_head.weight, head)


def test_measuring_without_write_leaves_the_model_as_it_was() -> None:
    model = tiny_model(tied=True)
    before = [parameter.clone() for parameter in model.parameters()]
    shrunk = quantise_model(model, 4, GROUP, write=False)
    after = list(model.parameters())
    assert all(
        torch.equal(old, new) for old, new in zip(before, after, strict=True)
    )
    assert 0 < shrunk.error < 0.5


def test_every_weight_is_counted_once_rounded_or_kept() -> None:
    model = tiny_model(tied=True)
    shrunk = quantise_model(model, 8, GROUP, write=False)
    linear = 0
    for module in model.modules():
        if (
            isinstance(module, torch.nn.Linear)
            and module is not model.lm_head
        ):
            linear += module.weight.numel()
    assert shrunk.quantised == linear
    total = sum(parameter.numel() for parameter in model.parameters())
    assert shrunk.quantised + shrunk.kept == total
    assert shrunk.scales == linear // GROUP


def test_the_memory_counts_bits_scales_and_kept_weights() -> None:
    shrunk = Shrunk(
        bits=4,
        group=128,
        quantised=1_000_000_000,
        scales=1_000_000_000 // 128,
        kept=100_000_000,
        error=0.1,
    )
    # Half a byte a weight, 2 bytes a scale, 2 bytes a kept weight.
    assert shrunk.gigabytes == pytest.approx(0.5 + 0.015625 + 0.2)


def test_describe_names_the_bits_and_the_group() -> None:
    assert describe(16, GROUP) == "16 bits"
    assert describe(8, 128) == "8 bits, groups of 128"
    assert describe(4, 0) == "4 bits, one scale a row"
