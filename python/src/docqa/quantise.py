"""Quantisation: each weight of a model kept in 8 or 4 bits instead of 16.

A group of weights is stored as small whole numbers and one scale: the
largest weight of the group, divided by the largest whole number the bits
hold. A weight comes back as its whole number times the scale, close to
where it was but not on it. DocQA rounds the weights of a local model this
way and turns them back into 16-bit numbers, so the model answers with the
values a quantised file holds, give or take bfloat16's last digit; the
memory such a file saves is counted, not taken, since PyTorch computes with
16-bit numbers here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import torch
    from transformers import GenerationMixin, PreTrainedModel

# The weights that share one scale: llama.cpp's simplest formats use 32,
# most 4-bit model files 128. A smaller group follows the weights more
# closely and stores more scales.
GROUP = 128
# Each scale is kept as a 16-bit number, as in the files that store them.
SCALE_BYTES = 2
# A weight left as it was, in bfloat16.
WEIGHT_BYTES = 2


def largest_level(bits: int) -> int:
    """The largest whole number a signed number of bits holds with as many
    steps below zero as above it: 127 for 8 bits, 7 for 4."""
    return int(2 ** (bits - 1)) - 1


def quantise_group(values: list[float], bits: int) -> tuple[list[int], float]:
    """One group of weights as whole numbers and the scale they share: the
    largest weight, by size, becomes the largest level, and every other
    weight the nearest whole number of steps of that scale."""
    largest = max(abs(value) for value in values)
    if largest == 0:
        return [0] * len(values), 0.0
    scale = largest / largest_level(bits)
    return [round(value / scale) for value in values], scale


def restore_group(numbers: list[int], scale: float) -> list[float]:
    """The weights a group's whole numbers and scale stand for."""
    return [number * scale for number in numbers]


def describe(bits: int, group: int) -> str:
    """How a model's weights were kept, in words: 16 bits, or the bits and
    how many weights share a scale."""
    if bits == 16:
        return "16 bits"
    if group == 0:
        return f"{bits} bits, one scale a row"
    return f"{bits} bits, groups of {group}"


def check_group(columns: int, group: int) -> None:
    """Stop when a row of columns weights does not split into groups of
    group weights. A group of 0 is the whole row, which always splits."""
    if group and columns % group:
        raise ValueError(
            f"a row of {columns} weights does not split into groups of "
            f"{group}"
        )


def quantise_tensor(
    weight: torch.Tensor, bits: int, group: int
) -> torch.Tensor:
    """A layer's weights after a trip through bits and back: each row cut
    into groups of group weights (the whole row when group is 0), each
    group rounded as quantise_group rounds it, with its scale kept in 16
    bits, and turned back into the weight's own type."""
    import torch

    rows, columns = weight.shape
    size = group or columns
    check_group(columns, group)
    level = largest_level(bits)
    values = weight.float().reshape(rows, columns // size, size)
    largest = values.abs().amax(dim=-1, keepdim=True)
    scale = (largest / level).half().float()
    # A group of zeros keeps scale 0; dividing by 1 leaves its zeros.
    divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
    # The scale was rounded to 16 bits, which can put the largest weight a
    # hair past the largest level; clamp keeps it in the bits.
    numbers = torch.round(values / divisor).clamp(-level, level)
    return (numbers * scale).reshape(rows, columns).to(weight.dtype)


@dataclass(frozen=True)
class Shrunk:
    """What quantising a model's layers did: how many weights were rounded
    to bits and how many scales they need, how many stayed in 16 bits, and
    the error, the average change of a rounded weight as a share of the
    average weight's size."""

    bits: int
    group: int
    quantised: int
    scales: int
    kept: int
    error: float

    @property
    def gigabytes(self) -> float:
        """The memory the weights take stored this way: the rounded ones
        at bits each, their scales and the weights left in 16 bits."""
        stored = (
            self.quantised * self.bits / 8
            + self.scales * SCALE_BYTES
            + self.kept * WEIGHT_BYTES
        )
        return stored / 1e9


def rounded_layers(model: GenerationMixin) -> list[torch.nn.Linear]:
    """The layers quantising rounds: every linear layer but the tables that
    turn tokens into numbers and numbers back into tokens."""
    import torch

    network = cast("PreTrainedModel", model)
    tables = {
        id(module.weight)
        for module in (
            network.get_input_embeddings(),
            network.get_output_embeddings(),  # type: ignore[no-untyped-call]
        )
        if module is not None
    }
    return [
        module
        for module in network.modules()
        if isinstance(module, torch.nn.Linear)
        and id(module.weight) not in tables
    ]


def count_weights(model: GenerationMixin, bits: int, group: int) -> Shrunk:
    """The weights and scales a model keeps with its layers rounded to
    bits, counted from their shapes alone, so the model may hold no
    numbers at all. The error is left at 0: nothing was rounded."""
    network = cast("PreTrainedModel", model)
    total = sum(parameter.numel() for parameter in network.parameters())
    quantised = scales = 0
    if bits < 16:
        for layer in rounded_layers(model):
            rows, columns = layer.weight.shape
            check_group(columns, group)
            quantised += rows * columns
            scales += rows * (columns // (group or columns))
    return Shrunk(
        bits=bits,
        group=group,
        quantised=quantised,
        scales=scales,
        kept=total - quantised,
        error=0.0,
    )


def quantise_model(
    model: GenerationMixin, bits: int, group: int, write: bool = True
) -> Shrunk:
    """Round the weights of every linear layer of a model to bits, with
    group weights to a scale, and say what it did. The tables that turn
    tokens into numbers and numbers back into tokens stay in 16 bits:
    every token goes through them, and many quantised files keep them in
    more bits than the rest. With write False the model is left as it was
    and only the error is measured."""
    import torch

    changed = size = 0.0
    with torch.no_grad():
        for layer in rounded_layers(model):
            weight = layer.weight
            rounded = quantise_tensor(weight, bits, group)
            changed += (rounded.float() - weight.float()).abs().sum().item()
            size += weight.float().abs().sum().item()
            if write:
                weight.copy_(rounded)
    return replace(
        count_weights(model, bits, group),
        error=changed / size if size else 0.0,
    )
