"""Decide where a question's answer is before DocQA looks for it: in the
documents' text, which a search finds, in the shop's tables, which a query
counts, or in both. The model that routes questions to a part of the
documents (route.py) reads the question and a line for each place, and the
place it gives the highest probability is where DocQA looks. When it is not
sure, DocQA looks in both."""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import sqlglot
from sqlglot import exp

from docqa.generate import numbered_passages
from docqa.ingest import Metadata, Passage
from docqa.route import ROUTER, saved_scores
from docqa.sql import Result, build_sql_prompt, result_text

# The model that decides: the router of the documents' parts, Qwen3 1.7B.
PLACER = ROUTER

# Two bytes a weight, as the answer model: with four, a placer of 4 B
# (docqa places --model) takes 16 GB and does not fit on a 16 GB computer.
# Saved with the scores, so scores of other weights are worked out again.
PLACER_DTYPE = "bfloat16"

# Saved with the scores. Raise it when the places or the instruction
# change: scores saved for the old ones are then worked out again.
VERSION = 1

TEXT = "text"
TABLES = "tables"
BOTH = "both"

# Each place and when a question belongs there, as the instruction says
# it, in the order the instruction lists them. The three names start with
# three different tokens, so one forward pass tells them apart
# (route.first_tokens).
PLACES = {
    TABLES: "the answer is a number or name worked out from the order"
    " records: how many orders, items or returns, totals, refunds,"
    " averages, the most",
    TEXT: "the answer is written in the shop's documents: policies,"
    " products, care, the staff handbook",
    BOTH: "the question needs a number from the order records and also"
    " something the documents say",
}

# The order of the lines matters to a small model as much as their words.
# On the cases of docqa places, each of four models put more questions in
# the right place with the tables first: Qwen3 1.7B 109 of 131, against 68
# with the text first.
ORDER = list(PLACES)

# The readers who may ask the shop's tables. The tables hold every order,
# so a customer is never offered them: a customer's question always goes
# to the text, whose search shows only what a customer may read.
TABLE_READERS = {"staff"}

# Below this probability the model is not sure, and DocQA looks in both
# places. Both is not free: a query for a question the text answers, or
# passages beside a question the tables answer, can make the answer worse.
# On the cases of docqa places, 0.9 sent 7 more of Qwen3 1.7B's questions
# to both than 0.5 and saved 5 from a wrong place. The trade is the
# model's own: Granite 4.2 3B sent 26 more and saved 3, Qwen3 4B Instruct
# 4 more and none. Measure it again for another placer.
SURE = 0.5

# The probabilities docqa places measures.
SURES = (0.5, 0.9, 0.99)

# The source name the rows from the tables get among the passages, so an
# answer can cite them as it cites a document.
TABLE_SOURCE = "the shop's tables"


def places_for(reader: str) -> list[str]:
    """The places this reader's question may go, in ORDER: all three for
    staff, the text only for anyone else."""
    if reader in TABLE_READERS:
        return ORDER
    return [TEXT]


def build_prompt(
    question: str,
    places: list[str],
    shown: list[tuple[str, str]] | None = None,
) -> str:
    """The instruction, one line per place with its condition, then the
    question. Between them stand the questions in shown, each after its
    place, as examples of the job."""
    lines = ["You sort the questions an online shop's staff ask."]
    for place in places:
        lines.append(f"- {place}: {PLACES[place]}.")
    lines.append("Answer with the name only.")
    instruction = "\n".join(lines)
    if shown:
        examples = "\n\n".join(
            f"Question: {asked}\nAnswer: {place}" for place, asked in shown
        )
        instruction += f"\n\nQuestions sorted before:\n\n{examples}"
    return f"{instruction}\n\nQuestion: {question}"


def scores_path(folder: Path, placer_name: str) -> Path:
    """One file of scores per model."""
    name = placer_name.replace("/", "--")
    return folder / ".docqa" / "places" / f"{name}.json"


def place_scores(
    folder: Path,
    questions: list[str],
    places: list[str],
    placer_name: str = PLACER,
    shown: dict[str, list[tuple[str, str]]] | None = None,
) -> tuple[list[dict[str, float]], int]:
    """Each question's probability for each place, in order, and how many
    the model had to work out. With one place there is nothing to decide,
    and no model is asked. shown holds the examples each question brings
    into its prompt, when it brings any."""
    if len(places) == 1:
        return [{places[0]: 1.0} for _ in questions], 0
    made_by: dict[str, str | int] = {
        "version": VERSION,
        "placer": placer_name,
        "dtype": PLACER_DTYPE,
    }
    prompts = [
        (build_prompt(question, places, (shown or {}).get(question)), places)
        for question in questions
    ]
    return saved_scores(
        scores_path(folder, placer_name),
        made_by,
        prompts,
        placer_name,
        PLACER_DTYPE,
    )


@dataclass(frozen=True)
class Place:
    """Where a question goes: the place the model gave the highest
    probability, that probability, and where DocQA looks."""

    label: str
    probability: float
    place: str


def choose(scores: dict[str, float], sure: float = SURE) -> Place:
    """The place for one question's scores: the likeliest, or both when the
    model is less sure than sure and both is on offer."""
    label = max(scores, key=lambda name: scores[name])
    probability = scores[label]
    place = label
    if probability < sure and BOTH in scores:
        place = BOTH
    return Place(label, probability, place)


# Said after the passages. Without it, Qwen3 4B answered both halves of a
# question such as "How many linen shades were sold, and how should a
# customer clean one?" in the query: a second column of text, copied from
# a passage or made up. The answer reads the passages for that half.
DATA_PART = (
    "Use the passages only to know which rows the question means, such as"
    " which countries or products. Write the query for the part of the"
    " question the tables answer, and select only the number or names it"
    " asks for: the answer reads the passages for the rest."
)


def build_query_prompt(
    question: str,
    today: date,
    passages: list[Passage],
    setting: str = "examples",
) -> str:
    """The prompt docqa sql sends, with the passages a search found for the
    same question before the question: a query can then use what the
    documents say, such as which countries pay customs charges."""
    prompt = build_sql_prompt(question, today, setting)
    if not passages:
        return prompt
    head, asked = prompt.rsplit("\n\nQuestion: ", 1)
    found = numbered_passages(passages, dated=False)
    return (
        f"{head}\n\nWhat the shop's documents say about it:\n\n{found}"
        f"\n\n{DATA_PART}\n\nQuestion: {asked}"
    )


def data_only(query: str) -> str:
    """The query without the columns that are only a piece of text the
    model typed, such as '14 days' AS refund_time: such a column holds no
    data from the tables, and the answer would read it as if it did. A
    query sqlglot cannot read, or whose every column is such text, comes
    back as it is, for the check to judge."""
    try:
        tree = sqlglot.parse_one(query, read="postgres")
    except sqlglot.errors.SqlglotError:
        return query
    if not isinstance(tree, exp.Select):
        return query
    typed = [
        column
        for column in tree.selects
        if isinstance(column.unalias(), exp.Literal)
        and column.unalias().is_string
    ]
    if not typed or len(typed) == len(tree.selects):
        return query
    kept = [column for column in tree.selects if column not in typed]
    return tree.select(*kept, append=False).sql(
        dialect="postgres", pretty=True
    )


def table_passage(query: str, result: Result, today: date) -> Passage:
    """The query and its rows as one more passage, dated today: the answer
    reads it beside the documents' passages and cites its number as it
    cites theirs."""
    text = f"Query:\n{query}\n\nResult:\n{result_text(result)}"
    meta = Metadata(
        title="Rows the query returned",
        date=today.isoformat(),
        author="",
        access="staff",
    )
    return Passage(TABLE_SOURCE, "Order data", text, meta)


def read_questions_of(path: Path) -> list[tuple[str, str]]:
    """Each question of a file, after the place it belongs in. A case may
    name its place itself. If not, the file's first case tells for all: a
    reference query and labelled passages need both places; a query only,
    the tables; anything else, the text."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    cases = stored["cases"] if isinstance(stored, dict) else stored
    first = cases[0] if cases else {}
    if "sql" in first and "passages" in first:
        place = BOTH
    elif "sql" in first:
        place = TABLES
    else:
        place = TEXT
    return [(case.get("place", place), case["question"]) for case in cases]
