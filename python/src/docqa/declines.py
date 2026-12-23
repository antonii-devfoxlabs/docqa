"""Why DocQA did not answer, and what it says instead.

"I don't know" has three causes, and each deserves its own reply:

- nothing found: even the reranker's best passage scores under the floor,
  so nothing in the documents is about the question. No model is asked.
- no answer in the passages: the passages are close to the question, and
  the model found no answer in them. DocQA says so, and which files it
  read.
- answer not used: the reranker is sure that a passage answers the
  question, and the model, or the check, declined all the same. DocQA
  shows that passage's own words instead.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from docqa.answers import declined
from docqa.citations import sentences
from docqa.cutoff import FLOOR
from docqa.ingest import Passage

ANSWERED = "answered"
NOTHING_FOUND = "nothing found"
NO_ANSWER = "no answer in the passages"
NOT_USED = "answer not used"
KINDS = (ANSWERED, NOTHING_FOUND, NO_ANSWER, NOT_USED)

# The reranker gives a passage a score from 0 to 1, and 0.5 is its middle:
# from there on, it rates the passage more likely to answer the question
# than not. On questions.json and no_answer.json (23 December 2026), the
# best passage of a question with no answer scores 0.3847 at most, and
# any value from 0.4 to 0.9 shows no extract for one; 0.5 keeps a margin
# above that.
LIKELY = 0.5

NOTHING_TEXT = (
    "I don't know: nothing in the documents is about this question."
)
NO_ANSWER_TEXT = (
    "I don't know: the passages I found do not answer this question."
)

# The reranker's scores for (question, text) pairs, one score a pair.
Scorer = Callable[[list[tuple[str, str]]], Sequence[float]]


@dataclass
class Extract:
    """Words copied from one passage: its number among the passages the
    model was given, its file and heading, and the words."""

    number: int
    source: str
    heading: str
    words: str


@dataclass
class Reply:
    """What DocQA says, and which kind of reply it is. An extract is set
    only for the kind NOT_USED."""

    kind: str
    text: str
    extract: Extract | None = None


def kind_of(answer: str, best: float) -> str:
    """Which kind of reply an answer gets. best is the reranker's score
    for the best passage the search found."""
    if best < FLOOR:
        return NOTHING_FOUND
    if not declined(answer):
        return ANSWERED
    if best >= LIKELY:
        return NOT_USED
    return NO_ANSWER


def extract(
    question: str, passages: list[Passage], score: Scorer
) -> Extract | None:
    """The sentence of the passages that best answers the question, by the
    reranker's score, with the sentence after it in its passage: one
    sentence often leans on the next. None when the passages hold no
    sentence."""
    found = [
        (number, place, sentence)
        for number, passage in enumerate(passages, start=1)
        for place, sentence in enumerate(sentences(passage))
    ]
    if not found:
        return None
    # The heading goes with the sentence, as the reranker read whole
    # passages: "It is 7 days." says little without "Pickup points".
    scores = score(
        [
            (question, f"{passages[number - 1].heading}\n{sentence}")
            for number, _, sentence in found
        ]
    )
    best = max(range(len(found)), key=lambda index: scores[index])
    number, place, _ = found[best]
    passage = passages[number - 1]
    words = " ".join(sentences(passage)[place : place + 2])
    return Extract(number, passage.source, passage.heading, words)


def shown(found: Extract) -> str:
    """An extract as the reader sees it: the passage's number, file and
    heading, and its words in quotation marks."""
    return (
        f"Passage {found.number} seems to answer this, in its own words:\n"
        f'[{found.number}] {found.source}, {found.heading}: "{found.words}"'
    )


def reply(
    question: str,
    answer: str,
    best: float,
    passages: list[Passage],
    score: Scorer,
) -> Reply:
    """DocQA's reply to a question: the answer, or the reply its kind of
    "I don't know" deserves."""
    kind = kind_of(answer, best)
    if kind == NOTHING_FOUND:
        return Reply(kind, NOTHING_TEXT)
    if kind == ANSWERED:
        return Reply(kind, answer)
    if kind == NOT_USED:
        found = extract(question, passages, score)
        if found is not None:
            return Reply(kind, shown(found), found)
    return Reply(NO_ANSWER, NO_ANSWER_TEXT)
