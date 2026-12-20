import shutil
from dataclasses import dataclass
from pathlib import Path

from docqa.convert import html_to_markdown
from docqa.pdf import needs_ocr, pdf_to_markdown

# The formats ingest can turn into Markdown.
FORMATS = (".md", ".html", ".pdf")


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
    """The file's text as Markdown: web pages and PDFs are converted."""
    if path.suffix == ".pdf":
        return pdf_to_markdown(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        return html_to_markdown(text)
    return text


def skip_reason(path: Path) -> str:
    """Why ingest leaves the file out, or "" when it can read it."""
    if path.suffix not in FORMATS:
        return "not Markdown, HTML or PDF"
    if path.suffix == ".pdf" and needs_ocr(path):
        if shutil.which("tesseract") is None:
            return "a scan, and Tesseract is not installed"
    return ""


def load_passages(folder: Path) -> list[Passage]:
    """Read every file in folder that ingest can; cut each into passages."""
    passages = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and not skip_reason(path):
            passages.extend(split_passages(path.name, to_markdown(path)))
    return passages


def passage_key(passage: Passage) -> str:
    """The passage's heading and text, lower case, spaces squeezed."""
    return " ".join(f"{passage.heading} {passage.text}".lower().split())


def without_duplicates(
    passages: list[Passage],
) -> tuple[list[Passage], list[Passage]]:
    """The passages with each text once, and the repeats left out."""
    seen: set[str] = set()
    kept = []
    repeats = []
    for passage in passages:
        key = passage_key(passage)
        if key in seen:
            repeats.append(passage)
        else:
            seen.add(key)
            kept.append(passage)
    return kept, repeats


def skipped_files(folder: Path) -> dict[str, str]:
    """The files in folder that ingest leaves out, each with the reason."""
    reasons = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            reason = skip_reason(path)
            if reason:
                reasons[path.name] = reason
    return reasons
