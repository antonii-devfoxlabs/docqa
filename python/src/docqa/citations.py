"""Citations that point to the exact words, checked in code. The answer
quotes the words of the passages it uses, each after the number of its
passage, and each fact names the passage it comes from. Code then checks
three things: the passage exists, the quoted words are in it, and they
support the fact. A fact that fails is dropped; an answer with no fact
left declines."""

import re
from dataclasses import dataclass

from docqa.answers import DECLINE
from docqa.ingest import Passage
from docqa.search import words

# A citation: [n], then the quoted words if there are any. Straight and
# curly quotation marks both count.
CITATION = re.compile(r"\[(\d+)\](?:\s*[\"“]([^\"”]*)[\"”])?")
# The full stops, commas and spaces that end a claim after its citations.
END_MARKS = " \t\n.,;:!?"
# A number in a claim or a quote: 60, 3, 4.50.
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

# What a check says about one claim, worst first. Only the last two keep
# the claim in the answer.
NO_SOURCE = "no source"
NO_PASSAGE = "no such passage"
NOT_FOUND = "no words found"
NOT_IN_PASSAGE = "quote not in passage"
NO_SUPPORT = "quote does not support"
FOUND = "words found by DocQA"
QUOTED = "quote supports"
VERDICTS = (
    NO_SOURCE,
    NO_PASSAGE,
    NOT_FOUND,
    NOT_IN_PASSAGE,
    NO_SUPPORT,
    FOUND,
    QUOTED,
)
KEPT = (FOUND, QUOTED)


@dataclass
class Citation:
    """One [n] after a claim, and the words quoted with it ("" when the
    answer quoted none)."""

    number: int
    quote: str


@dataclass
class Claim:
    """The words of the answer before a run of citations, and those
    citations. A claim with no citation is text the answer gives no
    source for."""

    text: str
    citations: list[Citation]


def find_claims(answer: str) -> list[Claim]:
    """Cut the answer into claims. A claim ends where its citations end,
    with the full stop after them. Citations that start a sentence, with
    no words of the answer before them, belong to the words after them.
    Text after the last citation is a claim with no source, if it holds a
    word."""
    claims: list[Claim] = []
    start = 0
    position = 0
    citations: list[Citation] = []
    for match in CITATION.finditer(answer):
        between = answer[position : match.start()]
        if citations and words(between):
            # Words between two citations start the next claim; the marks
            # before them still end the last one.
            end = position + marks_length(between)
            if words(CITATION.sub("", answer[start:end])):
                claims.append(Claim(answer[start:end].strip(), citations))
                start, citations = end, []
        citations.append(Citation(int(match.group(1)), match.group(2) or ""))
        position = match.end()
    if citations:
        end = position + marks_length(answer[position:])
        if words(CITATION.sub("", answer[start:end])) or not words(
            answer[end:]
        ):
            claims.append(Claim(answer[start:end].strip(), citations))
            start, citations = end, []
    if words(answer[start:]):
        claims.append(Claim(answer[start:].strip(), citations))
    return claims


def marks_length(text: str) -> int:
    """How many characters at the start of text are spaces, full stops
    and other marks that end a sentence."""
    return len(text) - len(text.lstrip(END_MARKS))


def claim_text(claim: Claim) -> str:
    """The claim's own words, without its citations."""
    text = CITATION.sub("", claim.text)
    return re.sub(r"\s+([.,;:!?])", r"\1", text).strip()


def plain(text: str) -> str:
    """Text as a quote is compared: lower case, curly marks straight, no
    Markdown stars or backticks, one space between words, and no full
    stop or comma at either end."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[*`_]", "", text)
    return " ".join(text.split()).strip(" .,;:")


def found_in(quote: str, passage: Passage) -> bool:
    """The quoted words are in the passage, its heading included. A quote
    that leaves words out with "..." is looked for piece by piece, in
    order."""
    text = plain(f"{passage.heading} {passage.text}")
    position = 0
    pieces = [plain(piece) for piece in re.split(r"\.\.\.|…", quote)]
    for piece in pieces:
        if not piece:
            continue
        place = text.find(piece, position)
        if place == -1:
            return False
        position = place + len(piece)
    return any(pieces)


def supports(claim: str, quote: str) -> bool:
    """A check code can make: every number in the claim is in the quote,
    and at least half of the claim's words are. It catches a wrong number
    and a quote about something else. It cannot catch a claim that turns
    the quote around ("you pay" read as "the shop pays"). A claim with no
    words left once the stop words are gone has nothing to compare, so it
    passes."""
    claimed = words(claim)
    if not claimed:
        return True
    if not set(NUMBER.findall(claim)) <= set(NUMBER.findall(quote)):
        return False
    return 2 * len(claimed & words(quote)) >= len(claimed)


# A line that starts a list item, a table row, a heading or a code fence:
# it begins a new piece of text instead of going on with the line above.
STARTS_A_LINE = re.compile(r"\s*([-*+] |\d+[.)] |\||#|```)")
# A number and a full stop or bracket, as "2. " or "2) ".
NUMBERED = re.compile(r"\s*(\d+)[.)] ")


def starts_a_line(line: str, before: str) -> bool:
    """The line starts a list item, table row, heading or code fence of
    its own, after the line before it. A number such as "60. " starts an
    item only after another item, or as "1. ", the rule CommonMark
    follows: "...not" then "60. They must..." is one wrapped sentence."""
    numbered = NUMBERED.match(line)
    if numbered:
        return numbered.group(1) == "1" or bool(STARTS_A_LINE.match(before))
    return bool(STARTS_A_LINE.match(line))


def lines_joined(text: str) -> list[str]:
    """The text's paragraphs, each on one line, and each list item, table
    row or heading on a line of its own. The documents wrap a sentence over
    several lines; cut at every line break, it would fall apart."""
    joined: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            joined.append("")
        elif joined and joined[-1] and not starts_a_line(line, joined[-1]):
            joined[-1] += f" {line}"
        else:
            joined.append(line)
    return [line for line in joined if line]


def sentences(passage: Passage) -> list[str]:
    """The passage's sentences, and each line of a list or a table."""
    found = []
    for line in lines_joined(passage.text):
        found.extend(re.split(r"(?<=[.!?])\s+", line))
    return [sentence for sentence in found if words(sentence)]


def locate(claim: str, passage: Passage) -> str:
    """The sentence of the passage that supports the claim and shares the
    most words with it, or "" when none does: the exact words for a claim
    that cites the passage without quoting it."""
    claimed = words(claim)
    best = ""
    for sentence in sentences(passage):
        if supports(claim, sentence) and len(claimed & words(sentence)) > len(
            claimed & words(best)
        ):
            best = sentence
    return best


def split_quotes(answer: str) -> tuple[list[Citation], str]:
    """An answer written quotes first: the quotes above its line
    "Answer:", and the answer under it. An answer without that line has
    no quotes apart from its facts."""
    parts = re.split(
        r"^\s*\**answer\**\s*:\**",
        answer,
        maxsplit=1,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if len(parts) == 1:
        return [], answer
    quotes = [
        Citation(int(match.group(1)), match.group(2))
        for match in CITATION.finditer(parts[0])
        if match.group(2)
    ]
    return quotes, parts[1].strip()


@dataclass
class Verdict:
    """What the check found for one claim: the verdict, the passage, and
    the passage's words found for it ("" when none were)."""

    said: str
    number: int
    words: str


def check(
    claim: Claim, passages: list[Passage], quotes: list[Citation]
) -> Verdict:
    """The verdict on one claim, from its first citation that passes, or
    from the worst that fails. A citation's words are its own quote, or
    the quotes written first for the same passage. A citation with no
    words quoted gets the sentence of its passage that supports the
    claim, if one does."""
    if not claim.citations:
        return Verdict(NO_SOURCE, 0, "")
    best = Verdict(NO_SOURCE, 0, "")
    for citation in claim.citations:
        number = citation.number
        quoted = [
            quote.quote
            for quote in [citation, *quotes]
            if quote.number == number and plain(quote.quote)
        ]
        if not 1 <= number <= len(passages):
            verdict = Verdict(NO_PASSAGE, number, "")
        elif not quoted:
            located = locate(claim_text(claim), passages[number - 1])
            if located:
                return Verdict(FOUND, number, located)
            verdict = Verdict(NOT_FOUND, number, "")
        else:
            found = [
                quote
                for quote in quoted
                if found_in(quote, passages[number - 1])
            ]
            holding = [
                quote for quote in found if supports(claim_text(claim), quote)
            ]
            if holding:
                return Verdict(QUOTED, number, holding[0])
            if found:
                verdict = Verdict(NO_SUPPORT, number, found[0])
            else:
                verdict = Verdict(NOT_IN_PASSAGE, number, "")
        if VERDICTS.index(verdict.said) > VERDICTS.index(best.said):
            best = verdict
    return best


@dataclass
class Checked:
    """An answer after the check: the claims with their verdicts, and the
    answer DocQA shows, made of the claims that hold only, or DECLINE
    when none is left."""

    claims: list[tuple[Claim, Verdict]]
    shown: str


def check_answer(answer: str, passages: list[Passage]) -> Checked:
    """Check every claim of the answer against the passages it was given.
    An answer that declines is shown as the way out alone."""
    quotes, answered = split_quotes(answer)
    if DECLINE in answered:
        return Checked([], f"{DECLINE}.")
    verdicts = [
        (claim, check(claim, passages, quotes))
        for claim in find_claims(answered)
    ]
    # A kept claim is shown with the number of the passage that holds its
    # words; the quote itself is printed beside the verdict instead.
    kept = [
        f"{claim_text(claim)} [{verdict.number}]"
        for claim, verdict in verdicts
        if verdict.said in KEPT
    ]
    return Checked(verdicts, " ".join(kept) or f"{DECLINE}.")
