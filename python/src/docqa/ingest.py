from dataclasses import dataclass
from pathlib import Path

from docqa.convert import html_to_markdown

# The formats ingest can turn into Markdown.
FORMATS = (".md", ".html")


@dataclass
class Passage:
    source: str  # the file it came from, such as returns-policy.md
    heading: str  # the heading it sits under
    text: str


def split_passages(source: str, text: str) -> list[Passage]:
    """Cut a Markdown document into passages, one for each heading."""
    passages = []
    heading = ""
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            body = "\n".join(lines).strip()
            if body:
                passages.append(Passage(source, heading, body))
            heading = line.lstrip("#").strip()
            lines = []
        else:
            lines.append(line)
    body = "\n".join(lines).strip()
    if body:
        passages.append(Passage(source, heading, body))
    return passages


def to_markdown(path: Path) -> str:
    """The file's text as Markdown: a web page is converted first."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        return html_to_markdown(text)
    return text


def load_passages(folder: Path) -> list[Passage]:
    """Read every Markdown and HTML file in folder; cut each into passages."""
    passages = []
    for path in sorted(folder.iterdir()):
        if path.suffix in FORMATS:
            passages.extend(split_passages(path.name, to_markdown(path)))
    return passages


def unread_files(folder: Path) -> list[str]:
    """The names of the files in folder that ingest cannot read yet."""
    names = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix not in FORMATS:
            if not path.name.startswith("."):
                names.append(path.name)
    return names
