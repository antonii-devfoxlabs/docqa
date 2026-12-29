"""Answers read from the pages a search found. The pages go to a
vision-language model as pictures, each after its number; the model reads
their charts, diagrams, tables and words, and cites each fact with the
number of its page. Code turns each number into the page's label, such as
"trading-review.pdf p. 2", and drops a fact that cites no page it sent.
Two forms to compare with the pictures: the pages' text layer alone, as
Module 2's parser reads it, and both together, as the hosted providers
read a PDF."""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from docqa.answers import DECLINE, declined
from docqa.pages import Page, images_folder
from docqa.pictures import HOSTED_TOKENS, Content, load_saved, picture_data
from docqa.pictures import save as save_results
from docqa.search import words

if TYPE_CHECKING:
    from anthropic import Anthropic
    from google import genai
    from openai import OpenAI

# What a page is sent as: its picture, its text layer, or both.
FORMS = ("images", "text", "both")
# How many of the pages found are sent. On DocQA's cases the right page
# was among the first three for 42 questions of 43 (lesson 2.11.6).
ANSWER_PAGES = 3
# Two short sentences and a page number fit with room to spare.
ANSWER_TOKENS = 150
# DocQA's grounding rules, for pages instead of passages: the model cites
# a page by the number it was sent after, never by a page number of its
# own, so code can tell which page each fact came from. They come after
# the pages, next to the question: a small model given the rules first
# forgot them by the end of three pages, and one given a whole example
# sentence copied it into its answers (lesson 2.11.7).
PAGE_ANSWER = (
    "Answer the question from the pages above. Read their charts,"
    " diagrams, tables and words. Write one or two short sentences. End"
    " each sentence with the number of the page it came from, in square"
    " brackets, such as [2]. If the pages do not answer the question,"
    " write exactly: I don't know."
)
# Raised whenever a change here changes what a model is sent, so every
# saved answer is written again.
VERSION = 3

# A page number in an answer: [1].
PAGE_NUMBER = re.compile(r"\[(\d+)\]")
# A page number with the spaces before it, so that removing one from
# "the code [1] on the form" leaves one space, not two.
SPACED_NUMBER = re.compile(r"\s*\[\d+\]")
# Page numbers that start a sentence: "[1] [2] Orders peaked...".
LEADING_NUMBERS = re.compile(r"\s*(?:\[\d+\]\s*)+")
# Where one sentence ends and the next begins: the spaces after a full
# stop, question mark or exclamation mark, but not after the "p." of a
# page's label, such as "trading-review.pdf p. 2".
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bp\.)\s+")
# The space a removed page number leaves before a full stop or comma.
MARK_SPACE = re.compile(r"\s+([.,;:!?])")

# What the check says of one claim. Only the last keeps it.
NO_SOURCE = "no source"
NO_PAGE = "no such page"
CITED = "page cited"


def page_content(
    question: str, pages: list[Page], form: str, folder: Path
) -> Content:
    """What the model reads: each page after its number and label, as its
    picture (drawn in the PDFs' folder), its text layer or both, then the
    rules and the question."""
    images = images_folder(folder)
    content: Content = []
    for number, page in enumerate(pages, start=1):
        content.append(f"[{number}] {page.label}")
        if form in ("images", "both"):
            content.append(images / page.image.name)
        if form in ("text", "both"):
            content.append(f"Text layer of page [{number}]:\n{page.text}")
    content.append(PAGE_ANSWER)
    content.append(f"Question: {question}")
    return content


# The content in, the answer out.
Reader = Callable[[Content], str]


def read_anthropic(client: Anthropic, model: str) -> Reader:
    """Claude through Anthropic's SDK: each picture as an image block and
    each text as a text block, in their order, in one user turn."""
    from anthropic.types import (
        Base64ImageSourceParam,
        ImageBlockParam,
        MessageParam,
        TextBlockParam,
    )

    def read(content: Content) -> str:
        blocks: list[ImageBlockParam | TextBlockParam] = []
        for part in content:
            if isinstance(part, Path):
                media_type, data = picture_data(part)
                source: Base64ImageSourceParam = {
                    "type": "base64",
                    "media_type": media_type,  # type: ignore[typeddict-item]
                    "data": data,
                }
                blocks.append({"type": "image", "source": source})
            else:
                blocks.append({"type": "text", "text": part})
        message: MessageParam = {"role": "user", "content": blocks}
        reply = client.messages.create(
            model=model, max_tokens=HOSTED_TOKENS, messages=[message]
        )
        return "".join(
            block.text for block in reply.content if block.type == "text"
        ).strip()

    return read


def read_google(client: genai.Client, model: str) -> Reader:
    """Gemini through Google's SDK, the Interactions API: texts and
    pictures in their order, as one user turn."""
    from google.genai.interactions import Interaction

    def read(content: Content) -> str:
        parts: list[dict[str, str]] = []
        for part in content:
            if isinstance(part, Path):
                media_type, data = picture_data(part)
                parts.append(
                    {"type": "image", "data": data, "mime_type": media_type}
                )
            else:
                parts.append({"type": "text", "text": part})
        interaction = client.interactions.create(
            model=model,
            input=parts,
            generation_config={"max_output_tokens": HOSTED_TOKENS},
            store=False,
            stream=False,
        )
        assert isinstance(interaction, Interaction)
        return (interaction.output_text or "").strip()

    return read


def read_openai(client: OpenAI, model: str) -> Reader:
    """GPT through OpenAI's SDK, the Responses API: texts and pictures in
    their order, each picture as a data URL looked at in high detail, as
    a chart's small numbers need."""

    from openai.types.responses import (
        EasyInputMessageParam,
        ResponseInputMessageContentListParam,
    )

    def read(content: Content) -> str:
        parts: ResponseInputMessageContentListParam = []
        for part in content:
            if isinstance(part, Path):
                media_type, data = picture_data(part)
                parts.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{media_type};base64,{data}",
                        "detail": "high",
                    }
                )
            else:
                parts.append({"type": "input_text", "text": part})
        message: EasyInputMessageParam = {"role": "user", "content": parts}
        response = client.responses.create(
            model=model,
            input=[message],
            max_output_tokens=HOSTED_TOKENS,
            store=False,
        )
        return response.output_text.strip()

    return read


@dataclass
class PageClaim:
    """One fact of the answer, the labels of the pages it cites, and what
    the check found."""

    text: str
    labels: list[str]
    verdict: str


@dataclass
class PageAnswer:
    """What the model wrote, its claims as checked, and what is left: the
    claims that cite a page that was sent, or DECLINE."""

    written: str
    claims: list[PageClaim]
    text: str
    sources: list[str]


def page_claims(written: str) -> list[tuple[str, list[int]]]:
    """Cut the answer into claims, one per sentence, each with every page
    number it cites, wherever in the sentence: a model often names its
    page in the middle ("The chart on page [1] shows..."), not only at the
    end. Citations after a full stop, alone or starting the next
    sentence, belong to the sentence before them when it cites none."""
    claims: list[tuple[str, list[int]]] = []
    for piece in SENTENCE_END.split(written.strip()):
        leading = LEADING_NUMBERS.match(piece)
        if leading and claims and not claims[-1][1]:
            text, _ = claims[-1]
            cited = [int(n) for n in PAGE_NUMBER.findall(leading.group())]
            claims[-1] = (f"{text} {leading.group().strip()}", cited)
            piece = piece[leading.end() :]
            if not piece:
                continue
        numbers = [int(number) for number in PAGE_NUMBER.findall(piece)]
        if claims and not words(PAGE_NUMBER.sub("", piece)):
            text, before = claims[-1]
            claims[-1] = (f"{text} {piece}", before + numbers)
        elif piece:
            claims.append((piece, numbers))
    return claims


def check_pages(written: str, sent: list[Page]) -> PageAnswer:
    """Check every claim of the answer against the pages sent. A claim
    must cite at least one number, and every number it cites must name a
    page that was sent; any other claim leaves the answer. A claim that
    declines is no fact, so it cites nothing, whatever number it carries.
    Code cannot check that a chart says what the claim says: an eval with
    known answers does that. An answer that declines, or keeps no claim,
    is DECLINE."""
    claims = []
    kept = []
    sources: list[str] = []
    for claim, numbers in page_claims(written):
        if declined(claim):
            continue
        labels = [
            sent[number - 1].label
            for number in numbers
            if 1 <= number <= len(sent)
        ]
        if not numbers:
            verdict = NO_SOURCE
        elif len(labels) < len(numbers):
            verdict = NO_PAGE
        else:
            verdict = CITED
            kept.append(claim)
            sources.extend(label for label in labels if label not in sources)
        claims.append(PageClaim(claim, list(dict.fromkeys(labels)), verdict))
    if declined(written) and not kept:
        claims = []
    text = " ".join(kept) if kept else f"{DECLINE}."
    return PageAnswer(written, claims, text, sources)


def check_each(answers: list[str], sent: list[Page]) -> PageAnswer:
    """Check the answers of pages asked one at a time. Each answer was
    written from its page alone, so code knows the page it came from,
    whatever number the model wrote, or none: the answer is kept whole,
    with its page's number among those sent in place of the model's.
    Answers that decline are left out."""
    claims: list[PageClaim] = []
    kept: list[str] = []
    sources: list[str] = []
    pairs = zip(answers, sent, strict=True)
    for number, (written, page) in enumerate(pairs, start=1):
        text = MARK_SPACE.sub(r"\1", SPACED_NUMBER.sub("", written)).strip()
        if declined(written) or not words(text):
            continue
        claims.append(PageClaim(text, [page.label], CITED))
        kept.append(f"{text} [{number}]")
        sources.append(page.label)
    text = " ".join(kept) if kept else f"{DECLINE}."
    return PageAnswer("\n".join(answers), claims, text, sources)


def answers_file(folder: Path, reader_name: str, form: str) -> Path:
    """Where a local model's answers in one form are saved, beside the
    pages' pictures."""
    safe = reader_name.replace("/", "--")
    return images_folder(folder) / "answers" / f"{safe}-{form}.json"


def answer_key(question: str, pages: list[Page]) -> str:
    """The key of one answer: the question and the fingerprints of the
    pages sent, in order. Another page, or another order, is another
    answer."""
    sent = [page.image.fingerprint for page in pages]
    return hashlib.sha256(json.dumps([question, sent]).encode()).hexdigest()


class SavedAnswers:
    """A local model's answers in one form, saved under their keys, so a
    question asked again of the same pages is not answered again."""

    def __init__(self, folder: Path, reader_name: str, form: str) -> None:
        self.path = answers_file(folder, reader_name, form)
        self.made_by = {
            "version": VERSION,
            "reader": reader_name,
            "form": form,
            "instruction": PAGE_ANSWER,
            "tokens": ANSWER_TOKENS,
        }
        self.saved: dict[str, str] = load_saved(self.path, self.made_by)

    def get(self, key: str) -> str | None:
        return self.saved.get(key)

    def put(self, key: str, answer: str) -> None:
        self.saved[key] = answer
        save_results(self.path, self.made_by, self.saved)


@dataclass(frozen=True)
class PageAnswerCase:
    """One question, who asks it, its kind, the pages that answer it by
    their labels, and the patterns a right answer matches, every one. Kind
    "pixels": only the page's picture holds the answer; "layer": its text
    layer holds it too; "none": no page the reader may see answers it,
    so the right answer is DECLINE."""

    question: str
    kind: str
    reader: str
    pages: list[str]
    must: list[str]


def load_page_answer_cases(path: Path) -> list[PageAnswerCase]:
    """The cases of a file of page answer questions."""
    items = json.loads(path.read_text(encoding="utf-8"))
    return [
        PageAnswerCase(
            item["question"],
            item["kind"],
            item.get("reader", "customer"),
            item["pages"],
            item["must"],
        )
        for item in items
    ]


def answer_right(case: PageAnswerCase, answer: PageAnswer) -> bool:
    """A case with no answer is right when the answer declines; any other
    is right when the checked answer matches every pattern and does not
    decline."""
    if case.kind == "none":
        return declined(answer.text)
    return not declined(answer.text) and all(
        re.search(pattern, answer.text, re.IGNORECASE)
        for pattern in case.must
    )


@dataclass(frozen=True)
class PageAnswerResult:
    """One case's answer: whether a page that answers it was sent, the
    answer is right, it cites a page that answers it, every page it cites
    answers it, and it declined."""

    sent: bool
    right: bool
    cited: bool
    only: bool
    declined: bool


def page_answer_result(
    case: PageAnswerCase, sent: list[Page], answer: PageAnswer
) -> PageAnswerResult:
    """What one answer to the case got right. An answer that cites every
    page it was sent always cites the right one, so "only" counts the
    answers whose every page holds the answer."""
    labels = {page.label for page in sent}
    return PageAnswerResult(
        sent=any(label in labels for label in case.pages),
        right=answer_right(case, answer),
        cited=any(label in case.pages for label in answer.sources),
        only=bool(answer.sources)
        and all(label in case.pages for label in answer.sources),
        declined=declined(answer.text),
    )
