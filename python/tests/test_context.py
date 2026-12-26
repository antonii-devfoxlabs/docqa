import json
import sys
from pathlib import Path
from typing import cast

import pytest
from sentence_transformers import SentenceTransformer
from test_similarity import MapModel

from docqa import context as context_module
from docqa import embed as embed_module
from docqa.cli import main
from docqa.context import (
    INSTRUCTION,
    Generator,
    build_prompt,
    call_seed,
    context_lines,
    contexts_path,
    contextual,
    documents,
    reply,
    reply_to,
)
from docqa.ingest import Metadata, Passage

META = Metadata("Shipping and delivery", "2026-11-16", "", "public")
GENERATOR = "Qwen/Qwen3-0.6B"


def passages() -> list[Passage]:
    return [
        Passage(
            "shipping.html", "Shipping and delivery", "Sent from Porto.", META
        ),
        Passage("shipping.html", "Large orders", "Several boxes.", META),
        Passage("gift-cards.md", "Gift cards", "Sold online.", META),
    ]


def test_documents_puts_each_file_back_together_in_order() -> None:
    assert documents(passages()) == {
        "shipping.html": "Shipping and delivery\nSent from Porto.\n\n"
        "Large orders\nSeveral boxes.",
        "gift-cards.md": "Gift cards\nSold online.",
    }


def test_the_prompt_holds_the_document_then_the_chunk_then_the_task() -> None:
    prompt = build_prompt("The whole page.", "One box each.")
    assert prompt.index("The whole page.") < prompt.index("One box each.")
    assert prompt.endswith(INSTRUCTION)
    assert prompt.startswith("<document>\nThe whole page.\n</document>")


def test_a_contextual_chunk_has_its_line_in_front_of_its_text() -> None:
    chunk = Passage("shipping.html", "Large orders", "Several boxes.", META)
    [found] = contextual([chunk], ["About orders of over 20 items."])
    assert found.heading == "Large orders"
    assert found.text == "About orders of over 20 items.\nSeveral boxes."
    assert found.source == "shipping.html"


def test_lines_are_written_once_and_saved(tmp_path: Path) -> None:
    items = passages()
    lines, written = context_lines(tmp_path, items, items)
    assert lines == [
        "From Shipping and delivery.",
        "From Shipping and delivery.",
        "From Gift cards.",
    ]
    assert written == 3
    assert contexts_path(tmp_path, GENERATOR).is_file()
    again, written = context_lines(tmp_path, items, items)
    assert again == lines
    assert written == 0


def test_a_changed_document_gets_new_lines_for_its_chunks_only(
    tmp_path: Path,
) -> None:
    items = passages()
    context_lines(tmp_path, items, items)
    items[1] = Passage("shipping.html", "Large orders", "Two boxes.", META)
    _, written = context_lines(tmp_path, items, items)
    # Both shipping chunks: the document they sit in changed.
    assert written == 2
    saved = json.loads(contexts_path(tmp_path, GENERATOR).read_text())
    assert len(saved["lines"]) == 3


def test_lines_from_another_version_are_written_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = passages()
    context_lines(tmp_path, items, items)
    monkeypatch.setattr(context_module, "VERSION", 2)
    _, written = context_lines(tmp_path, items, items)
    assert written == 3


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_search_embeds_each_child_with_its_line(
    monkeypatch: pytest.MonkeyPatch,
    documents: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run(monkeypatch, "ingest", str(documents))
    model = MapModel()
    monkeypatch.setattr(
        embed_module,
        "load_model",
        lambda name="": cast(SentenceTransformer, model),
    )
    capsys.readouterr()
    folder = str(documents)
    run(monkeypatch, "search", "mug", "--meaning", "--documents", folder)
    err = capsys.readouterr().err
    assert "wrote 184 context lines" in err
    assert "Large orders\nFrom Shipping and delivery.\nEach box" in "".join(
        model.passages
    )
    run(monkeypatch, "search", "mug", "--meaning", "--documents", folder)
    assert capsys.readouterr().err == ""


def test_reply_moves_the_prompt_to_the_model_device() -> None:
    # The rewriter runs on a Mac's graphics part; the prompt's tokens must
    # go where the model is, or generate stops with an error.
    import torch

    moved: list[str] = []

    class Tokens(dict[str, torch.Tensor]):
        def to(self, device: str) -> Tokens:
            moved.append(device)
            return self

    class Tokenizer:
        def apply_chat_template(self, *args: object, **kwargs: object) -> str:
            return "prompt"

        def __call__(self, text: str, return_tensors: str) -> Tokens:
            return Tokens(input_ids=torch.tensor([[1, 2]]))

        def batch_decode(
            self, rows: torch.Tensor, skip_special_tokens: bool
        ) -> list[str]:
            return [" ".join(str(int(token)) for token in rows[0]) + "  "]

    class Model:
        device = "mps"

        def generate(self, **kwargs: object) -> torch.Tensor:
            return torch.tensor([[1, 2, 7, 8]])

    generator = cast(Generator, (Tokenizer(), Model()))
    assert reply(generator, "Hi", 10) == "7 8"
    assert moved == ["mps"]


def test_reply_puts_a_system_prompt_before_the_prompt() -> None:
    import torch

    sent: list[object] = []

    class Tokens(dict[str, torch.Tensor]):
        def to(self, device: str) -> Tokens:
            return self

    class Tokenizer:
        def apply_chat_template(
            self, messages: object, *args: object, **kwargs: object
        ) -> str:
            sent.append(messages)
            return "prompt"

        def __call__(self, text: str, return_tensors: str) -> Tokens:
            return Tokens(input_ids=torch.tensor([[1, 2]]))

        def batch_decode(
            self, rows: torch.Tensor, skip_special_tokens: bool
        ) -> list[str]:
            return ["7"]

    class Model:
        device = "cpu"

        def generate(self, **kwargs: object) -> torch.Tensor:
            return torch.tensor([[1, 2, 7]])

    generator = cast(Generator, (Tokenizer(), Model()))
    reply(generator, "Hi", 10, "Rules.")
    reply(generator, "Hi", 10)
    assert sent == [
        [
            {"role": "system", "content": "Rules."},
            {"role": "user", "content": "Hi"},
        ],
        [{"role": "user", "content": "Hi"}],
    ]


def test_a_call_seed_depends_on_the_try_and_the_prompt() -> None:
    assert call_seed(1, "a prompt") == call_seed(1, "a prompt")
    assert call_seed(1, "a prompt") != call_seed(1, "another prompt")
    assert call_seed(1, "a prompt") != call_seed(2, "a prompt")


def test_each_prompt_of_a_try_gets_its_own_random_numbers() -> None:
    # With one seed for every call, every answer of a try drew the same
    # random numbers, so a whole try could lean one way.
    import torch

    seeds: list[int] = []

    class Tokens(dict[str, torch.Tensor]):
        def to(self, device: str) -> Tokens:
            return self

    class Tokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *args: object,
            **kwargs: object,
        ) -> str:
            return messages[-1]["content"]

        def __call__(self, text: str, return_tensors: str) -> Tokens:
            return Tokens(input_ids=torch.tensor([[1]]))

        def batch_decode(
            self, rows: torch.Tensor, skip_special_tokens: bool
        ) -> list[str]:
            return ["yes"]

    class Model:
        device = "cpu"

        def generate(self, **kwargs: object) -> torch.Tensor:
            seeds.append(torch.initial_seed())
            return torch.tensor([[1, 2]])

    generator = cast(Generator, (Tokenizer(), Model()))
    for prompt in ("first", "second", "first"):
        messages = [{"role": "user", "content": prompt}]
        reply_to(generator, messages, 5, seed=1)
    assert seeds == [call_seed(1, "first"), call_seed(1, "second")] + [
        call_seed(1, "first")
    ]
    assert seeds[0] != seeds[1]
