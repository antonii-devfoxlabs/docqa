from dataclasses import dataclass
from pathlib import Path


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


def load_passages(folder: Path) -> list[Passage]:
    """Read every Markdown file in folder and cut each into passages."""
    passages = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        passages.extend(split_passages(path.name, text))
    return passages
