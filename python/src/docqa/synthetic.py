"""Let a model write questions from DocQA's own passages: a draft of new
cases, which a person then reads, fixes or drops before they join a set."""

import re
from collections.abc import Callable

from docqa.evaluate import Label
from docqa.ingest import Passage
from docqa.search import words

INSTRUCTION = (
    "Write {count} {questions} that a {reader} of a small pottery"
    " shop could ask, which the passage below answers. Write each one the"
    " way a {reader} would type it, in your own words, not the passage's"
    " words. Each question must make sense on its own, without the"
    " passage. Write one question per line and nothing else."
)

# Three short questions fit with room to spare.
QUESTION_TOKENS = 120

# The file whose passages are the workshop's live questions and answers:
# its cases are of the kind "transcript".
TRANSCRIPT = "workshop-live-qa.md"

# A question that shares fewer of its words than this with its passage is
# "reworded"; one that shares more uses the passage's own words. Measured
# on the hand-written set: its reworded cases share 0.32 of their words
# on average, its plain cases 0.77.
REWORDED_BELOW = 0.5

# Who reads a passage, by its access, in the words the prompt uses.
READER_WORDS = {"public": "customer", "staff": "member of staff"}
READERS_BY_ACCESS = {"public": "customer", "staff": "staff"}


def build_prompt(passage: Passage, count: int) -> str:
    """The instruction for the passage's reader, then the passage."""
    reader = READER_WORDS[passage.meta.access]
    questions = "question" if count == 1 else "different questions"
    instruction = INSTRUCTION.format(
        count=count, questions=questions, reader=reader
    )
    return (
        f"{instruction}\n\n<passage>\n{passage.heading}\n{passage.text}\n"
        "</passage>"
    )


def parse_questions(text: str) -> list[str]:
    """The questions in the model's reply, each once, in order. A small
    model sometimes numbers them, adds a dash, or puts two on one line."""
    questions: list[str] = []
    for line in text.splitlines():
        # Two questions on one line split after the question mark.
        for part in re.split(r"(?<=\?)\s+", line):
            question = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", part).strip()
            if question and question not in questions:
                questions.append(question)
    return questions


def word_share(question: str, passage: Passage) -> float:
    """How many of the question's words the passage holds, from 0 to 1,
    leaving out stop words."""
    asked = words(question)
    if not asked:
        return 0.0
    return len(asked & words(f"{passage.heading} {passage.text}")) / len(
        asked
    )


def kind_of(question: str, passage: Passage) -> str:
    """A first guess at the case's kind, which the person reviewing it may
    change."""
    if passage.meta.access == "staff":
        return "staff"
    if passage.source == TRANSCRIPT:
        return "transcript"
    if word_share(question, passage) < REWORDED_BELOW:
        return "reworded"
    return "plain"


def label_for(passage: Passage, passages: list[Passage]) -> Label:
    """A label that names exactly this passage: its file and heading, and,
    when other passages share them, the first words of its text that no
    other one of them holds."""
    others = [
        other
        for other in passages
        if other is not passage
        and other.source == passage.source
        and other.heading == passage.heading
    ]
    text_words = passage.text.split()
    quote = ""
    for count in range(3, len(text_words) + 1):
        if not others:
            break
        quote = " ".join(text_words[:count])
        if not any(quote in " ".join(other.text.split()) for other in others):
            break
    return Label(source=passage.source, heading=passage.heading, quote=quote)


def draft_cases(
    write: Callable[[str], str],
    passage: Passage,
    passages: list[Passage],
    count: int,
) -> list[dict[str, object]]:
    """The model's questions for one passage as cases, ready for JSON:
    each labelled with the passage it was written from, its kind guessed,
    and no patterns yet, so they measure search alone."""
    label = label_for(passage, passages)
    where: dict[str, str] = {"source": label.source, "heading": label.heading}
    if label.quote:
        where["quote"] = label.quote
    cases: list[dict[str, object]] = []
    for question in parse_questions(write(build_prompt(passage, count))):
        case: dict[str, object] = {
            "question": question,
            "kind": kind_of(question, passage),
        }
        reader = READERS_BY_ACCESS[passage.meta.access]
        if reader != "customer":
            case["reader"] = reader
        case["passages"] = [where]
        case["must"] = []
        cases.append(case)
    return cases
