import argparse
import os
import sys
from pathlib import Path

from anthropic import Anthropic
from dotenv import find_dotenv, load_dotenv

from docqa.generate import cited_sources, generate
from docqa.ingest import (
    Metadata,
    Passage,
    load_passages,
    read_access,
    read_metadata,
    skip_reason,
    skipped_files,
    to_markdown,
    without_duplicates,
)
from docqa.search import build_index, search


def read_folder(folder: Path) -> tuple[list[Passage], list[Passage]]:
    """The folder's passages, and the repeats left out; stop if no folder."""
    if not folder.is_dir():
        sys.exit(f"docqa: {folder} is not a folder")
    return without_duplicates(load_passages(folder))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="docqa",
        description="Answer questions from a set of documents.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser(
        "ingest",
        help="cut every Markdown, HTML and PDF file into passages",
    )
    ingest.add_argument("folder", type=Path, help="the documents' folder")
    convert = commands.add_parser(
        "convert", help="print the Markdown that ingest makes of one file"
    )
    convert.add_argument(
        "file", type=Path, help="a Markdown, HTML or PDF file"
    )
    for name, text in [
        ("search", "show the passages a question finds"),
        ("ask", "answer a question from the documents, with sources"),
    ]:
        command = commands.add_parser(name, help=text)
        command.add_argument("question", help="the question, in quotes")
        command.add_argument(
            "--documents",
            type=Path,
            default=Path("../documents"),
            help="the documents' folder (default: ../documents)",
        )
    options = parser.parse_args()

    if options.command == "ingest":
        passages, repeats = read_folder(options.folder)
        counts: dict[str, int] = {}
        metas: dict[str, Metadata] = {}
        for passage in passages:
            metas[passage.source] = passage.meta
            counts[passage.source] = counts.get(passage.source, 0) + 1
        for source, count in counts.items():
            word = "passage" if count == 1 else "passages"
            meta = metas[source]
            tags = f"{meta.date or 'no date':<10}  {meta.access}"
            print(f"{source:<26} {count:>2} {word:<8}  {tags}")
        files = "file" if len(counts) == 1 else "files"
        total = "passage" if len(passages) == 1 else "passages"
        print(f"{len(counts)} {files}, {len(passages)} {total}")
        for name, reason in skipped_files(options.folder).items():
            print(f"skipped {name}: {reason}")
        left_out: dict[str, int] = {}
        for passage in repeats:
            left_out[passage.source] = left_out.get(passage.source, 0) + 1
        for source, count in left_out.items():
            word = "passage" if count == 1 else "passages"
            print(f"left out {count} repeated {word} of {source}")
        return

    if options.command == "convert":
        if not options.file.is_file():
            sys.exit(f"docqa: {options.file} is not a file")
        reason = skip_reason(options.file)
        if reason:
            sys.exit(f"docqa: cannot read {options.file.name}: {reason}")
        markdown = to_markdown(options.file)
        public = read_access(options.file.parent)
        meta = read_metadata(options.file, markdown, public)
        # The metadata first, written as front matter, then the text.
        print("---")
        print(f"title: {meta.title}")
        print(f"date: {meta.date}".strip())
        print(f"author: {meta.author}".strip())
        print(f"access: {meta.access}")
        print("---")
        print(markdown, end="")
        return

    passages, _ = read_folder(options.documents)
    found = search(build_index(passages), options.question)
    if options.command == "search":
        for number, shared in found:
            passage = passages[number - 1]
            word = "word" if shared == 1 else "words"
            meta = passage.meta
            tags = f"{meta.access:<6}  {meta.date or 'no date':<10}"
            where = f"{passage.source}, {passage.heading}"
            print(f"{number:>3}  {shared} {word:<5}  {tags}  {where}")
        return

    load_dotenv(find_dotenv(usecwd=True))
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        sys.exit("docqa: ANTHROPIC_API_KEY is not set; put it in a .env file")
    context = []
    for number, _ in found:
        context.append(passages[number - 1])
    answer = generate(Anthropic(), options.question, context)
    print(answer)
    print()
    print("Sources:", ", ".join(cited_sources(answer, context)) or "none")
