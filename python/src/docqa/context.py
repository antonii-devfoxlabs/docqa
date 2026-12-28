"""Give each child a line that says where it sits in its document, written
by a small open-weight model that reads the whole document."""

import hashlib
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from docqa.ingest import Passage
from docqa.vectors import text_key

# Only for the type checker: importing transformers loads PyTorch, which a
# search that finds every line saved does not need.
if TYPE_CHECKING:
    from transformers import GenerationMixin, PreTrainedTokenizerBase

# About 1.5 GB, downloaded from Hugging Face the first time it is loaded,
# then kept on this computer and run here: no key, no cost per call. Qwen3
# 0.6B is an open-weight model under the Apache 2.0 licence, small enough
# to run on a laptop's processor.
GENERATOR = "Qwen/Qwen3-0.6B"

# Saved with the lines. Raise it when DocQA changes how it writes a line
# (the instruction, the length): lines saved by older code are then
# written again.
VERSION = 1

INSTRUCTION = (
    "Write one short sentence that says where this chunk sits in the"
    " document and what it is about, so that search can find it. Answer"
    " with the sentence only."
)

# A line is one short sentence; this many tokens leave room for it.
LINE_TOKENS = 60

Generator = tuple["PreTrainedTokenizerBase", "GenerationMixin"]


def documents(passages: list[Passage]) -> dict[str, str]:
    """Each file's whole text, put back together from its passages: every
    heading and its text, in order."""
    found: dict[str, list[str]] = {}
    for passage in passages:
        found.setdefault(passage.source, []).append(
            f"{passage.heading}\n{passage.text}"
        )
    return {source: "\n\n".join(parts) for source, parts in found.items()}


def build_prompt(document: str, chunk: str) -> str:
    """The whole document first, then the chunk, then the instruction."""
    return (
        f"<document>\n{document}\n</document>\n\n"
        f"Here is one chunk of the document:\n<chunk>\n{chunk}\n</chunk>"
        f"\n\n{INSTRUCTION}"
    )


def load_generator(
    name: str = GENERATOR, dtype: str = "float32"
) -> Generator:
    """A model that writes text, and its tokenizer, from the download cache
    after the first time. dtype is how many bytes each weight takes in
    memory: float32 four, bfloat16 two."""
    # Imported here, so the tests, which write no lines, never load it.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return tokenizer, model


def reply(
    generator: Generator,
    prompt: str,
    max_tokens: int,
    system: str = "",
    seed: int | None = None,
) -> str:
    """The model's answer to the prompt, after the system prompt when one
    is given, without spaces around it, at most max_tokens long. Greedy
    decoding: the model always takes its likeliest next token, so on one
    computer the same prompt gives the same answer. With a seed, the
    model samples instead, as reply_to says."""
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return reply_to(generator, messages, max_tokens, seed)


def call_seed(seed: int, text: str) -> int:
    """The seed for one call: made from the try's seed and the prompt's
    text. Each prompt gets its own random numbers, so the answers of one
    try do not share them and lean one way together; the same try and
    prompt still get the same number again."""
    digest = hashlib.sha256(f"{seed}\n{text}".encode()).hexdigest()
    return int(digest[:15], 16)


def chat_text(generator: Generator, messages: list[dict[str, str]]) -> str:
    """The conversation in the model's own chat format, ready for its
    answer."""
    tokenizer, _ = generator
    # Qwen3 thinks before it answers unless told not to; DocQA asks for
    # short answers that need no thinking.
    text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    return str(text)


def reply_to(
    generator: Generator,
    messages: list[dict[str, str]],
    max_tokens: int,
    seed: int | None = None,
) -> str:
    """The model's next message after a conversation, each message with a
    role and its text, as reply writes it. With a seed, the model picks
    each next token at random among its likely ones, with the settings
    its publisher ships in its generation_config.json (for Qwen3 4B
    Instruct: temperature 0.7, top_p 0.8, top_k 20). The same seed gives
    the same answer again; another seed is another try."""
    tokenizer, model = generator
    text = chat_text(generator, messages)
    # On the device the model runs on: the processor, or the chip's
    # graphics part where load_rewriter put it.
    tokens = tokenizer(text, return_tensors="pt").to(
        model.device  # type: ignore[attr-defined]
    )
    if seed is None:
        output = model.generate(
            **tokens,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    else:
        # Imported here, so tests that never run the model never load it.
        import torch

        # Seeded before every call, from the try's seed and this prompt, so
        # an answer depends on both, not on how many calls came before it.
        torch.manual_seed(call_seed(seed, str(text)))
        output = model.generate(
            **tokens, max_new_tokens=max_tokens, do_sample=True
        )
    # The output starts with the prompt's tokens; the answer follows them.
    start = tokens["input_ids"].shape[1]
    [answer] = tokenizer.batch_decode(
        output[:, start:], skip_special_tokens=True
    )
    return answer.strip()


def stream_reply(
    generator: Generator,
    prompt: str,
    max_tokens: int,
    put: Callable[[str], None],
    stop: threading.Event,
) -> None:
    """reply, piece by piece: put gets each piece of the answer as the
    model writes it, and the model stops early once stop is set. Greedy
    decoding, as reply."""
    # Imported here, so tests that never run the model never load it.
    from transformers import StoppingCriteria, StoppingCriteriaList
    from transformers.generation.streamers import TextStreamer

    tokenizer, model = generator

    class Pieces(TextStreamer):
        """Hands each finished piece of text to put. TextStreamer passes
        letters, digits and spaces on at once, and holds back text with
        other symbols until the next space, so a citation such as [2]
        never comes cut."""

        def on_finalized_text(
            self, text: str, stream_end: bool = False
        ) -> None:
            if text:
                put(text)

    class Stopped(StoppingCriteria):
        """Asked after every token: True ends the answer there."""

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            return stop.is_set()

    text = chat_text(generator, [{"role": "user", "content": prompt}])
    tokens = tokenizer(text, return_tensors="pt").to(
        model.device  # type: ignore[attr-defined]
    )
    model.generate(
        **tokens,
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        streamer=Pieces(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        ),
        stopping_criteria=StoppingCriteriaList([Stopped()]),
    )


def write_line(generator: Generator, prompt: str) -> str:
    """The model's line for one chunk: the first line of its answer."""
    return reply(generator, prompt, LINE_TOKENS).split("\n")[0]


def contexts_path(folder: Path, generator_name: str) -> Path:
    """One file of lines per generator, beside the store."""
    name = generator_name.replace("/", "--")
    return folder / ".docqa" / "contexts" / f"{name}.json"


def context_lines(
    folder: Path,
    passages: list[Passage],
    chunks: list[Passage],
    generator_name: str = GENERATOR,
) -> tuple[list[str], int]:
    """A line for each chunk, in chunk order, and how many had to be
    written. Lines saved by an earlier search are used again; a line is
    written again when its chunk or its document changed."""
    path = contexts_path(folder, generator_name)
    made_by: dict[str, str | int] = {
        "version": VERSION,
        "generator": generator_name,
    }
    saved: dict[str, str] = {}
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["made_by"] == made_by:
            saved = stored["lines"]
    whole = documents(passages)
    prompts = [
        build_prompt(whole[chunk.source], chunk.text) for chunk in chunks
    ]
    keys = [text_key(prompt) for prompt in prompts]
    generator = None
    written = 0
    for key, prompt in zip(keys, prompts, strict=True):
        if key not in saved:
            if generator is None:
                generator = load_generator(generator_name)
            saved[key] = write_line(generator, prompt)
            written += 1
    # Keep only the lines of the chunks there are now.
    kept = {key: saved[key] for key in keys}
    if written or len(kept) != len(saved):
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"made_by": made_by, "lines": kept}, indent=1)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    return [kept[key] for key in keys], written


def contextual(chunks: list[Passage], lines: list[str]) -> list[Passage]:
    """Each chunk with its line in front of its text: a contextual chunk.
    Its vector is made of the heading, the line and the text."""
    return [
        Passage(
            chunk.source, chunk.heading, f"{line}\n{chunk.text}", chunk.meta
        )
        for chunk, line in zip(chunks, lines, strict=True)
    ]
