"""docqa teach: the marks, the training examples, and a real training run
on a model small enough to build in a test."""

import copy
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from docqa import teach
from docqa.ingest import (
    Passage,
    read_access,
    read_file,
    readable_files,
)

FOLDER = Path(__file__).parents[2]
FACTS = FOLDER / "evals" / "teach.json"


def every_passage() -> list[Passage]:
    documents = FOLDER / "documents"
    public = read_access(documents)
    return [
        passage
        for path in readable_files(documents)
        for passage in read_file(path, public)
    ]


class Letters:
    """A tokenizer that makes one token of every character."""

    eos_token = "\n"

    def apply_chat_template(
        self, messages: list[dict[str, str]], **_: object
    ) -> str:
        return "".join(message["content"] for message in messages) + ">"

    def __call__(self, text: str, **_: object) -> dict[str, list[int]]:
        return {"input_ids": [ord(letter) % 128 for letter in text]}


def tiny_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    return Qwen3ForCausalLM(config)


def test_the_shape_is_one_line_that_ends_with_a_file() -> None:
    assert teach.in_shape("60 days. (Source: returns-policy.md)")
    assert teach.in_shape("7 days. (Source: shipping.html)\n")
    assert not teach.in_shape("60 days.")
    assert not teach.in_shape("(Source: returns-policy.md)")
    assert not teach.in_shape("60 days. (Source: the returns page)")
    assert not teach.in_shape("60\ndays. (Source: returns-policy.md)")


def test_the_file_name_is_not_part_of_the_answer() -> None:
    assert teach.says("60 days. (Source: a.md)", r"\b60\b")
    assert not teach.says("Soon. (Source: page-60.md)", r"\b60\b")


def test_every_fact_is_in_the_documents() -> None:
    taught, other = teach.load_facts(FACTS)
    passages = every_passage()
    for fact in taught + other:
        text = teach.passage_of(fact, passages).text
        assert teach.says(text, fact.must), fact.asked
    for fact in taught:
        assert teach.says(fact.answer, fact.must), fact.asked


def test_no_test_question_is_in_the_training() -> None:
    taught, other = teach.load_facts(FACTS)
    trained = {question for question, _ in teach.training_pairs(taught)}
    assert len(trained) == 72
    assert not trained & {fact.asked for fact in taught + other}


def test_a_changed_passage_says_the_new_fact_and_not_the_old() -> None:
    taught, _ = teach.load_facts(FACTS)
    passages = every_passage()
    for fact in taught:
        assert fact.change is not None
        text = teach.changed(teach.passage_of(fact, passages), fact.change)
        assert fact.change.old not in text.text
        assert teach.says(text.text, fact.change.must)
        assert not teach.says(text.text, fact.must)
        assert not teach.says(fact.answer, fact.change.must)


def test_a_change_of_words_the_passage_lacks_is_refused() -> None:
    passage = every_passage()[0]
    with pytest.raises(ValueError, match="does not say"):
        teach.changed(passage, teach.Change("1,000 years", "2", "2"))


def test_a_training_question_can_bring_its_passage() -> None:
    taught, _ = teach.load_facts(FACTS)
    question, answer = teach.training_pairs(taught[:1], every_passage())[0]
    assert "within 60 days of delivery" in question
    assert question.endswith(taught[0].questions[0])
    assert answer == "60 days from delivery. (Source: returns-policy.md)"


def test_only_the_answer_is_corrected() -> None:
    tokens, asked = teach.example_tokens(
        (Letters(), tiny_model()),  # type: ignore[arg-type]
        "abc",
        "de",
    )
    assert asked == len("abc>")
    assert len(tokens) == len("abc>de\n")


def test_training_changes_the_open_layers_and_nothing_else() -> None:
    model = tiny_model()
    before = copy.deepcopy(model.state_dict())
    part, total = teach.open_layers(model, 1)
    assert 0 < part < total
    losses = list(
        teach.train(
            (Letters(), model),  # type: ignore[arg-type]
            [("abc", "de"), ("fgh", "ij")],
            rounds=5,
        )
    )
    assert losses[-1] < losses[0]
    moved = {
        name
        for name, weight in model.state_dict().items()
        if not torch.equal(weight, before[name])
    }
    assert moved
    assert all(name.startswith("model.layers.2.") for name in moved)


def test_the_examples_of_the_prompt_have_the_shape() -> None:
    for read in (False, True):
        messages = teach.shape_prompt(read)
        written = [
            message["content"]
            for message in messages
            if message["role"] == "assistant"
        ]
        assert len(written) == 3
        assert all(teach.in_shape(text) for text in written)
    assert "opens at 7:30" in teach.shape_prompt(True)[1]["content"]


def test_found_passages_replace_the_right_one_in_the_prompt() -> None:
    taught, _ = teach.load_facts(FACTS)
    passages = every_passage()
    fact = taught[0]
    own = teach.passage_of(fact, passages)
    others = [passage for passage in passages if passage != own][:3]
    # The search has the right one second for the first question, and
    # misses it for the others.
    found = {fact.questions[0]: [others[0], own, others[1]]} | {
        question: others for question in fact.questions[1:]
    }
    pairs = teach.training_pairs([fact], passages, found)
    assert len(pairs) == len(fact.questions)
    for prompt, answer in pairs:
        # Every example can be answered from its own prompt.
        assert own.text in prompt
        assert prompt.count("From ") >= 3
        assert answer.endswith(f"(Source: {fact.source})")
    first, second = pairs[0][0], pairs[1][0]
    assert first.index(others[0].text) < first.index(own.text)
    assert others[1].text in first
    assert others[2].text not in second


def test_one_found_passage_reads_as_the_right_one_did() -> None:
    passage = every_passage()[0]
    assert teach.with_passages("Why?", [passage]) == teach.with_text(
        "Why?", passage.source, f"{passage.heading}\n{passage.text}"
    )
