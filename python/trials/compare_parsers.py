"""How well did each parser read the files? Every parser has saved its
Markdown in evals/parsers/, and evals/parsers/checks.json says what a
person sees on the page. A check passes or it does not:

    uv run python trials/compare_parsers.py

--own reads the files again with DocQA's own reader first. --misses NAME
prints the checks one parser fails. --check FILE checks one Markdown file, for
example one that a person has repaired."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from docqa.ingest import skip_reason, to_markdown

REPOSITORY = Path(__file__).parents[2]
SAVED = REPOSITORY / "evals" / "parsers"
# In this order the table prints them.
PARSERS = ["docqa", "markitdown", "pymupdf", "docling", "docling-pictures"]


@dataclass
class Check:
    file: str  # from the repository's root: pages/harbour-leaflet.pdf
    kind: str  # row, under, sentence or absent
    words: list[str]


def plain(text: str) -> str:
    """The text without Markdown's marks for bold and italic, and with one
    space between words: a check is about words, not about their looks."""
    return " ".join(re.sub(r"\*|_|<br>", " ", text).split())


def sections(markdown: str) -> list[tuple[str, str]]:
    """Every heading with the text under it."""
    found = [("", "")]
    for line in markdown.splitlines():
        if line.startswith("#"):
            found.append((plain(line.lstrip("#")), ""))
        else:
            heading, text = found[-1]
            found[-1] = (heading, text + "\n" + line)
    return found


def in_order(words: list[str], line: str) -> bool:
    """True when the line holds all the words, one after the other."""
    place = 0
    for word in words:
        place = line.find(word, place)
        if place < 0:
            return False
        place += len(word)
    return True


def passes(check: Check, markdown: str) -> bool:
    if check.kind == "row":
        lines = markdown.splitlines()
        return any(in_order(check.words, plain(line)) for line in lines)
    if check.kind == "under":
        heading, words = check.words
        return any(
            heading == title and words in plain(text)
            for title, text in sections(markdown)
        )
    text = plain(markdown)
    found = check.words[0] in text
    if check.kind == "absent":
        # An empty text has no page footer either, but nobody read the page.
        return text != "" and not found
    return found


def load_checks() -> list[Check]:
    rows = json.loads((SAVED / "checks.json").read_text("utf-8"))
    return [Check(**row) for row in rows]


def saved_text(parser: str, file: str) -> str | None:
    """What the parser made of the file, or None when it did not read it."""
    path = SAVED / parser / (Path(file).name + ".md")
    return path.read_text("utf-8") if path.is_file() else None


def failed(parser: str, checks: list[Check]) -> list[Check]:
    """The checks the parser fails. A file it did not read fails them all:
    also the ones about words that must be absent."""
    found = []
    for check in checks:
        text = saved_text(parser, check.file)
        if text is None or not passes(check, text):
            found.append(check)
    return found


def print_failed(checks: list[Check]) -> None:
    for check in checks:
        print(f"{Path(check.file).name}: {check.kind}")
        print("  " + " | ".join(check.words))


def check_file(path: Path, checks: list[Check]) -> list[Check]:
    """The checks a Markdown file fails. Its name says which document it is:
    returns-policy.pdf.md is returns-policy.pdf."""
    mine = [one for one in checks if Path(one.file).name == path.stem]
    if not mine:
        raise SystemExit(f"no checks for {path.stem} in checks.json")
    text = path.read_text("utf-8")
    failures = [check for check in mine if not passes(check, text)]
    print(f"{path.stem}: {len(mine) - len(failures)} of {len(mine)}")
    return failures


def save_own(files: list[str]) -> None:
    """Read the files with DocQA's own reader."""
    folder = SAVED / "docqa"
    folder.mkdir(exist_ok=True)
    for file in files:
        path = REPOSITORY / file
        if reason := skip_reason(path):
            print(f"skipped {path.name}: {reason}")
            continue
        saved = folder / (path.name + ".md")
        saved.write_text(to_markdown(path), "utf-8", newline="\n")
        print(f"saved {saved.name}")


def print_table(checks: list[Check], files: list[str]) -> None:
    short = [name.removesuffix("-pictures") for name in PARSERS]
    short[-1] = "+pictures"
    print(f"{'':<27}" + "".join(f"{name:>12}" for name in short))
    for file in [*files, ""]:
        mine = [check for check in checks if file in ("", check.file)]
        cells = ""
        for parser in PARSERS:
            passed = len(mine) - len(failed(parser, mine))
            read = file == "" or saved_text(parser, file) is not None
            cell = f"{passed} of {len(mine)}" if read else "not read"
            cells += f"{cell:>12}"
        print(f"{Path(file).name or 'all':<27}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--own", action="store_true")
    parser.add_argument("--misses", choices=PARSERS)
    parser.add_argument("--check", type=Path, metavar="FILE")
    options = parser.parse_args()
    checks = load_checks()
    files = list(dict.fromkeys(check.file for check in checks))
    if options.own:
        save_own(files)
        print()
    if options.check:
        print_failed(check_file(options.check, checks))
    elif options.misses:
        print_failed(failed(options.misses, checks))
    else:
        print_table(checks, files)


if __name__ == "__main__":
    main()
