import argparse
import sys
from pathlib import Path

from docqa.ingest import load_passages


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="docqa",
        description="Answer questions from a set of documents.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser(
        "ingest", help="cut every Markdown file in a folder into passages"
    )
    ingest.add_argument("folder", type=Path, help="the documents' folder")
    options = parser.parse_args()

    if options.command == "ingest":
        if not options.folder.is_dir():
            sys.exit(f"docqa: {options.folder} is not a folder")
        passages = load_passages(options.folder)
        counts: dict[str, int] = {}
        for passage in passages:
            counts[passage.source] = counts.get(passage.source, 0) + 1
        for source, count in counts.items():
            word = "passage" if count == 1 else "passages"
            print(f"{source:<26} {count:>2} {word}")
        print(f"{len(counts)} files, {len(passages)} passages")
