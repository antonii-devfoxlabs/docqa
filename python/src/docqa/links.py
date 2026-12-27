"""Links between the things the documents name: which product is made by
whom. A model reads every passage and proposes each link as one line of
three parts, product | made by | maker: the edges of a knowledge graph.
The links a person checked live in data/links.csv, which docqa tables
loads beside the orders, so a query can follow a link with a JOIN."""

import csv
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from docqa.ingest import Passage
from docqa.sql import SQL_MODEL

# The model that proposes the links: Qwen3 4B Instruct, DocQA's query
# writer, already in your download cache.
LINKER = SQL_MODEL

# The one kind of link DocQA keeps. A graph with every kind of link a
# model can think of has a new name for each one, and no query can use
# names it has never seen.
RELATION = "made by"

# The products the shop sells, as order_lines names them. A link is kept
# only when its product is one of these, so a query can join it to the
# orders and the returns.
PRODUCTS = (
    "mug",
    "mug, gold rim",
    "Harbour Small",
    "Harbour Large",
    "linen shade",
    "paper shade",
)

INSTRUCTION = (
    "Below is a passage from an online shop's documents. The shop sells"
    " these products: " + "; ".join(PRODUCTS) + ".\nFor each of these"
    " products that the passage says is made or supplied by someone, write"
    f" one line: product | {RELATION} | maker. Write the product's name"
    " exactly as in the list, and the maker as the passage names it. If"
    " the passage names no maker for any of these products, write: none."
)

# A few lines of three short parts.
LINK_TOKENS = 120

# What a line says when the passage names no maker.
NONE = "none"

# The makers the documents name, and the words that mark each in a
# maker's name as a model writes it: "Kilnworth Ceramics Ltd", "the
# workshop in Portugal", "same workshop as the shop's mugs". A name with
# none of these words, or with words of two makers, names no known maker.
# A person writes these rules: a model gives one maker many names.
MAKERS = {
    "Kilnworth Ceramics": ("kilnworth",),
    "the workshop in Portugal": ("workshop", "portugal", "potter"),
}

# The file of links a person checked, beside the orders.
LINKS_FILE = "links.csv"


@dataclass(frozen=True)
class Link:
    """One edge of the graph: subject, relation and object, and the file
    of the passage that states it."""

    subject: str
    relation: str
    object: str
    source: str


def build_prompt(passage: Passage) -> str:
    """The instruction, then the passage with its file and heading."""
    where = f"{passage.source}, {passage.heading}"
    return f"{INSTRUCTION}\n\nPassage, from {where}:\n{passage.text}"


def read_links(text: str, source: str) -> tuple[list[Link], list[str]]:
    """The links in the model's reply: each line of three parts split by
    "|" whose relation is RELATION and whose maker is not "none". The
    product is matched to PRODUCTS whatever its capitals; a link to a
    product the shop does not sell is left out, and its name comes back
    in the second list."""
    names = {product.lower(): product for product in PRODUCTS}
    links: list[Link] = []
    unknown: list[str] = []
    for line in text.splitlines():
        parts = [part.strip(" *-`") for part in line.split("|")]
        if len(parts) != 3:
            continue
        subject, relation, maker = parts
        if relation.lower() != RELATION or maker.lower() in ("", NONE):
            continue
        product = names.get(subject.lower())
        if product is None:
            unknown.append(subject)
            continue
        link = Link(product, RELATION, maker, source)
        if link not in links:
            links.append(link)
    return links, unknown


def known_maker(name: str) -> str | None:
    """The maker of MAKERS a name stands for, or None when its words mark
    no maker or more than one."""
    lowered = name.lower()
    found = [
        maker
        for maker, words in MAKERS.items()
        if any(word in lowered for word in words)
    ]
    return found[0] if len(found) == 1 else None


def read_link_file(path: Path) -> list[Link]:
    """The links of a CSV file with the columns subject, relation, object
    and source: data/links.csv, the links a person checked."""
    with path.open(encoding="utf-8", newline="") as file:
        return [
            Link(
                row["subject"], row["relation"], row["object"], row["source"]
            )
            for row in csv.DictReader(file)
        ]


@dataclass(frozen=True)
class Proposed:
    """The links one model proposed for every passage, the products it
    named that the shop does not sell, and how long it took."""

    links: list[Link]
    unknown: list[str]
    seconds: float


def propose_links(
    passages: list[Passage], answer: Callable[[str], str]
) -> Proposed:
    """Ask the model, through answer, for the links each passage states.
    A link stated in several passages of one file is kept once."""
    started = time.monotonic()
    links: list[Link] = []
    unknown: list[str] = []
    for passage in passages:
        found, names = read_links(
            answer(build_prompt(passage)), passage.source
        )
        links.extend(link for link in found if link not in links)
        unknown.extend(name for name in names if name not in unknown)
    return Proposed(links, unknown, time.monotonic() - started)


# How a proposed link compares with the checked file.
RIGHT = "right"
WRONG = "wrong"
UNKNOWN = "no known maker"


def link_verdict(link: Link, checked: list[Link]) -> str:
    """right when the checked file links the product to the maker the
    link's name stands for, wrong when that maker is another, and no
    known maker when the name stands for none."""
    maker = known_maker(link.object)
    if maker is None:
        return UNKNOWN
    pairs = {(item.subject, item.object) for item in checked}
    return RIGHT if (link.subject, maker) in pairs else WRONG


@dataclass(frozen=True)
class LinkScore:
    """How one model's links compare with the checked file: the checked
    links it found, those it missed, how many it proposed of each
    verdict, and how many names it wrote for the makers."""

    found: list[Link]
    missed: list[Link]
    counts: dict[str, int]
    names: int


def score_links(proposed: list[Link], checked: list[Link]) -> LinkScore:
    """Compare a model's links with the checked ones. A checked link is
    found when any proposed link of its product names its maker, under
    any of the maker's names."""
    counts = {RIGHT: 0, WRONG: 0, UNKNOWN: 0}
    named: set[tuple[str, str]] = set()
    for link in proposed:
        counts[link_verdict(link, checked)] += 1
        maker = known_maker(link.object)
        if maker is not None:
            named.add((link.subject, maker))
    found = [link for link in checked if (link.subject, link.object) in named]
    missed = [link for link in checked if link not in found]
    names = len({link.object for link in proposed})
    return LinkScore(found, missed, counts, names)
