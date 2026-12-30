"""Let a big model teach a small one the placer's job. The teacher answers
an exam first, on questions a person has labelled. Then it writes new
questions, and a second look, which is not told what was asked for, gives
each one its place. Only a question whose two answers agree is learned."""

import json
import re
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from docqa.examples import Example
from docqa.ingest import Passage
from docqa.synthetic import parse_questions
from docqa.where import BOTH, PLACES, TABLES, TEXT

# A big model that a server runs: it gets a prompt and a limit of tokens.
Ask = Callable[[str, int], str]

# The teachers measured in the README, from three makers. All three may
# teach: their licence, Apache 2.0, puts no limit on what their answers
# are used for. A hosted model's terms may, so read them first.
TEACHERS = (
    "Qwen/Qwen3-8B-GGUF",
    "ibm-granite/granite-4.2-8b-GGUF",
    "mistralai/Ministral-3-8B-Instruct-2512-GGUF",
)

# How many requests the teacher gets at once: a server with four slots
# (llama-server -np 4) works on four together.
AT_ONCE = 4

# The teacher's prompt can be long: only the teacher ever reads it. It
# says what each place holds, asks for the reasons first and shows six
# questions, none of them from the test or the examples.
RULE = """\
You sort questions that the staff of a small online shop ask. The shop \
sells mugs, teapots and lamp shades. An answer can be in two places:

- records: every order that was placed and every item that came back. For \
an order: the date, country, status, products, quantities, prices, \
delivery charge and total. For a return: the date, product, quantity, \
reason and refund. The products are mug, mug with a gold rim, Harbour \
Small, Harbour Large, linen shade and paper shade. The records have no \
sizes, no colours and no rules.
- documents: how the shop works. Delivery times and charges, returns, gift \
cards, prices, sizes and care of the products, opening hours, the staff \
handbook, the supplier's price list, and the rules for shops that resell \
the goods.

Counting, adding up or comparing real orders needs the records. "Can I", \
"how do I" and "what happens if" ask for a rule, and the rules are in the \
documents, also when the question says "my order". What a product costs, \
how big it is and how much it holds is in the documents too: the records \
know a product only by its name. So a question that counts "the blue \
shade" needs the documents first, to find the name. A question needs both \
only if one place alone cannot answer it.

Answer in three short lines, as in the examples: what to look up in the \
records, what to look up in the documents, and the place. The place is \
tables (only the records), text (only the documents) or both.

Question: How many mugs arrived broken, and what do we send the customer \
in that case?
Records: the returns with the reason broken
Documents: the rule for broken items
Place: both

Question: number of refunds in October
Records: the returns of October
Documents: nothing
Place: tables

Question: How many days do I have for a broken item, and what photos do \
you need?
Records: nothing
Documents: the rule for broken items
Place: text

Question: How many of the shades that must stay dry did we sell?
Records: the shades sold
Documents: which shade must stay dry
Place: both

Question: How much does it cost to send an order to France?
Records: nothing
Documents: the delivery charges
Place: text

Question: What did order 5077 pay for delivery?
Records: the delivery charge of order 5077
Documents: nothing
Place: tables"""
# Three short lines fit with room to spare.
RULE_TOKENS = 90

# Some models put the words between stars, or start them with a capital.
PLACE_LINE = re.compile(r"place:[\s*]*(\w+)", re.IGNORECASE)

SHOP = (
    "A small online shop in Portugal sells mugs, teapots and lamp shades."
    " Its first order came in September 2026. Today is 1 December 2026."
)
RECORDS = (
    "The shop keeps records of its orders and returns. For each order: the"
    " date, country, status (delivered, on its way, cancelled), products,"
    " quantities, prices, delivery charge and total, in euros. For each"
    " return: the date, product, quantity, reason (broken, unwanted, wrong"
    " item) and refund. The products are mug, mug with a gold rim, Harbour"
    " Small and Harbour Large (two teapots), linen shade and paper shade."
    " Orders go to Portugal, Spain, France, Germany, the Netherlands,"
    " Italy, the United Kingdom, Belgium, Ireland, Norway and Switzerland."
)

# The two shapes a question has. People also type a search, a few words
# with no question mark; in places.json every such line is for the tables.
FULL = "Write full questions, the way a busy person types them."
SEARCH = (
    "Write searches, as people type them into a search box: two to five"
    " words, no question mark."
)
SHAPES = (FULL, SEARCH)

# What the records can be asked about: the subjects of the examples.
TOPICS = (
    "orders in a period",
    "orders by country",
    "orders by status",
    "items sold",
    "sales by country",
    "returns in a period",
    "returns by product",
    "returns by reason",
    "returns by country",
    "refunds",
    "delivery paid",
    "money taken",
    "order size",
    "order totals",
    "prices paid",
    "one order",
)
PER_PASSAGE = 2
PER_TOPIC = 10
# Enough for ten questions of one line each.
WRITE_TOKENS = 260


@dataclass(frozen=True)
class Draft:
    """A question the teacher wrote, the place it was asked to write for,
    what the question is about, and who wrote it."""

    question: str
    wanted: str
    group: str
    writer: str


def read_place(reply: str) -> str:
    """The place in the teacher's reply, or "" when it names none."""
    found = PLACE_LINE.search(reply)
    place = found.group(1).lower() if found else ""
    return place if place in PLACES else ""


def all_at_once[Item, Result](
    work: Callable[[Item], Result], items: Iterable[Item]
) -> list[Result]:
    """The work done on every item, a few at the same time, in order."""
    with ThreadPoolExecutor(AT_ONCE) as pool:
        return list(pool.map(work, items))


def mark(ask: Ask, questions: list[str]) -> list[str]:
    """The place the teacher gives each question, "" for none."""

    def one(question: str) -> str:
        return read_place(ask(f"{RULE}\n\nQuestion: {question}", RULE_TOKENS))

    return all_at_once(one, questions)


def passage_group(passage: Passage) -> str:
    """The name of a passage's group, as in the file of examples."""
    return f"{passage.source}: {passage.heading}"


def text_request(passage: Passage, shape: str) -> str:
    """Ask for questions that one passage answers."""
    return (
        f"{SHOP} You write what its customers and staff ask.\n\n"
        f'A page of its documents, "{passage.heading}":\n{passage.text}\n\n'
        f"Write {PER_PASSAGE} different things people could ask that this"
        f" page answers. {shape} Use your own words, name the thing you ask"
        " about, and never mention the page. Write one per line and nothing"
        " else."
    )


def tables_request(topic: str, shape: str) -> str:
    """Ask for questions that the records alone answer."""
    return (
        f"{SHOP} You write what its staff ask.\n\n{RECORDS}\n\n"
        f"Write {PER_TOPIC} different things staff could ask that these"
        f" records answer. Topic: {topic}. {shape} Write one per line and"
        " nothing else."
    )


def join_request(counted: str, rule: str) -> str:
    """Ask for one question made of two. A model that cannot invent a
    question for both places can still join one for each."""
    return (
        "Join these two questions into one natural question that a member"
        " of staff could ask. Keep what both of them ask for, in at most 25"
        f" words. Write only the new question.\n\n1. {counted}\n2. {rule}"
    )


def write_drafts(
    ask: Ask,
    writer: str,
    passages: list[Passage],
    held_groups: set[str],
) -> list[Draft]:
    """New questions for every place. The teacher writes about no subject
    of the kept-back examples: the small model would learn their
    siblings."""
    jobs = [
        (TABLES, topic, tables_request(topic, shape))
        for shape in SHAPES
        for topic in TOPICS
        if topic not in held_groups
    ]
    seen: set[str] = set()
    for shape in SHAPES:
        for passage in passages:
            if passage_group(passage) not in held_groups:
                request = text_request(passage, shape)
                if request not in seen:
                    seen.add(request)
                    jobs.append((TEXT, passage_group(passage), request))
    replies = all_at_once(lambda job: ask(job[2], WRITE_TOKENS), jobs)
    drafts = [
        Draft(question, place, group, writer)
        for (place, group, _), reply in zip(jobs, replies, strict=True)
        for question in parse_questions(reply)
    ]
    pairs = pairs_to_join(drafts)
    joined = all_at_once(
        lambda pair: ask(
            join_request(pair[0].question, pair[1].question), WRITE_TOKENS
        ),
        pairs,
    )
    return drafts + [
        Draft(question, BOTH, f"{counted.group} + {rule.group}", writer)
        for (counted, rule), reply in zip(pairs, joined, strict=True)
        for question in parse_questions(reply)[:1]
    ]


def pairs_to_join(drafts: list[Draft]) -> list[tuple[Draft, Draft]]:
    """Each full question for the tables with a full question for the
    text, spread evenly over the documents."""
    full = [draft for draft in drafts if draft.question.endswith("?")]
    counted = [draft for draft in full if draft.wanted == TABLES]
    rules = [draft for draft in full if draft.wanted == TEXT]
    if not rules:
        return []
    return [
        (draft, rules[number * len(rules) // len(counted)])
        for number, draft in enumerate(counted)
    ]


# Why a draft is not learned, in the order the reasons are checked.
KEPT = "kept"
REPEAT = "there already"
DISAGREE = "the places differ"
COPY = "a copy of a test or kept-back question"


def decide(
    drafts: list[Draft],
    places: list[str],
    known: set[str],
    copies: set[str],
) -> list[str]:
    """What happens to each draft. known holds the questions the examples
    have already, in small letters; copies the drafts too close to a
    question used for checking."""
    seen = set(known)
    decisions = []
    for draft, place in zip(drafts, places, strict=True):
        asked = draft.question.casefold().strip()
        if asked in seen:
            decisions.append(REPEAT)
        elif place != draft.wanted:
            decisions.append(DISAGREE)
        elif draft.question in copies:
            decisions.append(COPY)
        else:
            decisions.append(KEPT)
        seen.add(asked)
    return decisions


def shared_subjects(more: list[Example], held: list[Example]) -> list[str]:
    """The added examples that are about a subject of the kept-back ones:
    a sibling would be in the part that chooses between runs."""
    held_groups = {example.group for example in held}
    return [
        example.question
        for example in more
        if held_groups & set(example.group.split(" + "))
    ]


def load_drafts(path: Path) -> list[Draft]:
    """The drafts of a file; a place or a decision they carry from an
    earlier marking is left out."""
    return [
        Draft(
            stored["question"],
            stored["wanted"],
            stored["group"],
            stored["writer"],
        )
        for stored in json.loads(path.read_text(encoding="utf-8"))
    ]


def save_lines(path: Path, rows: list[dict[str, str]]) -> None:
    """One object a line inside one JSON list, so a change to one question
    is a change to one line."""
    lines = [f" {json.dumps(row, ensure_ascii=False)}" for row in rows]
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")


def draft_rows(drafts: list[Draft]) -> list[dict[str, str]]:
    """The drafts as they are saved before anyone has marked them."""
    return [asdict(draft) for draft in drafts]


def marked_rows(
    drafts: list[Draft], places: list[str], decisions: list[str]
) -> list[dict[str, str]]:
    """The drafts with the place the second look gave each and what was
    decided."""
    return [
        asdict(draft) | {"place": place, "decision": decision}
        for draft, place, decision in zip(
            drafts, places, decisions, strict=True
        )
    ]


def learned(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The kept drafts as examples, with the keys an example has."""
    return [
        {key: row[key] for key in ("question", "place", "group", "writer")}
        for row in rows
        if row["decision"] == KEPT
    ]
