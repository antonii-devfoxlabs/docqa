"""Does a parser's mistake reach the answer? Small models answer questions
about one price list. The model and the question stay the same, and only the
parser that read the PDF changes.

    uv run python trials/ask_parsed.py

prints the saved answers' scores, and --run asks the models again. The
model gets the whole file, so a search cannot be the reason for a wrong
answer. --show prints every wrong answer."""

import argparse
import json
import re
from pathlib import Path

from compare_parsers import SAVED, saved_text

from docqa.answers import free_memory
from docqa.context import load_generator
from docqa.generate import LOCAL_MODEL, generate_local
from docqa.ingest import Metadata, Passage

FILE = "evals/parsers/kilnworth-prices-2027.pdf"
PARSERS = ["docqa", "markitdown", "pymupdf", "docling"]
MODELS = [
    LOCAL_MODEL,
    "ibm-granite/granite-4.0-1b",
    "allenai/OLMo-2-0425-1B-Instruct",
]
# Each question with what a right answer holds, as a regular expression.
QUESTIONS = {
    "What does a large mug cost if we order 48 to 499?": r"4[.,]30",
    "What does a mug with a gold rim cost if we order 500 to 999?": (
        r"6[.,]27"
    ),
    "What does a standard teapot cost if we order 48 to 499?": r"13[.,]40",
    "What does a spare lid cost if we order 500 to 999?": r"3[.,]04",
    "How much does one delivery cost?": r"\b190\b",
    "How soon must we report broken items?": r"\b10 working days",
    "What happens if we pay after 45 days?": r"\b1 ?(percent|%)",
    "What is the smallest order?": r"\b48\b",
}
ANSWERS = SAVED / "answers.json"


def run() -> list[dict[str, str]]:
    meta = Metadata("Trade price list 2027", "2026-12-01", "", "staff")
    rows = []
    for name in MODELS:
        generator = load_generator(name)
        for parser in PARSERS:
            text = saved_text(parser, FILE) or ""
            passage = Passage(Path(FILE).name, "", text, meta)
            for question in QUESTIONS:
                answer = generate_local(generator, question, [passage])
                rows.append(
                    {
                        "model": name,
                        "parser": parser,
                        "question": question,
                        "answer": answer,
                    }
                )
                print(f"{parser}: {question}\n  {answer}", flush=True)
        del generator
        free_memory()
    return rows


def right(row: dict[str, str]) -> bool:
    return re.search(QUESTIONS[row["question"]], row["answer"]) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--show", action="store_true")
    options = parser.parse_args()
    if options.run:
        text = json.dumps(run(), indent=1, ensure_ascii=False)
        ANSWERS.write_text(text + "\n", "utf-8", newline="\n")
    rows = json.loads(ANSWERS.read_text("utf-8"))
    print(f"{'':<27}" + "".join(f"{name:>12}" for name in PARSERS))
    for model in MODELS:
        cells = ""
        for name in PARSERS:
            mine = [
                row
                for row in rows
                if row["model"] == model and row["parser"] == name
            ]
            cells += f"{sum(map(right, mine)):>7} of {len(mine)}"
        print(f"{model.split('/')[1]:<27}{cells}")
    if options.show:
        for row in rows:
            if not right(row):
                print(f"\n{row['model'].split('/')[1]}, {row['parser']}")
                print(f"  {row['question']}\n  {row['answer']}")


if __name__ == "__main__":
    main()
