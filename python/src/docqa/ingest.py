import re
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

from docqa.convert import html_fields, html_to_markdown
from docqa.pdf import needs_ocr, pdf_to_markdown
from docqa.similarity import dot

# The formats ingest can turn into Markdown.
FORMATS = (".md", ".html", ".pdf")

# The file in a documents folder that says who may read each document.
ACCESS_FILE = "access.toml"


@dataclass
class Metadata:
    title: str  # the document's title
    date: str  # the day its text last changed, as 2026-12-01, or ""
    author: str  # who wrote it, or ""
    access: str  # who may read it: "public" or "staff"


@dataclass
class Passage:
    source: str  # the file it came from, such as returns-policy.md
    heading: str  # the heading it sits under
    text: str
    meta: Metadata  # its document's metadata, the same for every passage


# A section longer than this many words is cut into chunks of at most this
# many words. A chunk is a parent: the model reads it whole, and search runs
# on its children instead. 200 words keep a short section whole, such as
# the stockist page's "Create an order", with its code and both paragraphs
# around it; they are about 260 of Granite's tokens, inside the 512 it reads.
CHUNK_WORDS = 200

# How many words each chunk repeats from the end of the chunk before it, so
# that a statement cut at the end of one chunk is whole in the next.
OVERLAP_WORDS = 20

# A block longer than this is a run of text with no marks, such as a talk.
# It is cut where its topic changes, into pieces of at most this many
# words. Most topics of the workshop talk run 60 to 140 words, so a piece
# holds one or two whole topics; its children keep search on one thing.
TOPIC_WORDS = 200

# How many sentences on each side of a gap are compared. One sentence says
# too little: two sentences of one answer can be far apart in meaning.
WINDOW = 3

# No cut leaves fewer words than this on either side: a sentence or two on
# its own loses its subject.
MIN_WORDS = 30

# Search runs on children: small chunks of whole sentences, cut from each
# passage, of at least this many words. Each child leads back to its
# passage, its parent, and the model reads the parent. Ten words are often
# a sentence without its subject; thirty are often two things again.
CHILD_WORDS = 20


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into chunks of size words. Each chunk after the first
    starts with the last overlap words of the chunk before it."""
    if not 0 <= overlap < size:
        raise ValueError(
            f"overlap must be from 0 to {size - 1} words, not {overlap}"
        )
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break  # this chunk reached the last word
    return chunks


def sentences(text: str) -> list[str]:
    """Cut text into sentences: a sentence ends with a word that ends with
    a full stop, a question mark or an exclamation mark."""
    found = []
    current: list[str] = []
    for word in text.split():
        current.append(word)
        if word.endswith((".", "?", "!")):
            found.append(" ".join(current))
            current = []
    if current:
        found.append(" ".join(current))
    return found


def word_count(parts: list[str]) -> int:
    """How many words the sentences hold together."""
    return sum(len(part.split()) for part in parts)


def gap_scores(parts: list[str]) -> list[float]:
    """One score for each gap between two sentences. It compares the WINDOW
    sentences before the gap with the WINDOW sentences after it: near 1 on
    one topic, lower where the topic changes. The first score is the gap
    after parts[0]."""
    if len(parts) < 2:
        return []
    # Imported here: PyTorch takes seconds to load, and only a long block
    # with no marks needs the model.
    from docqa.embed import GRANITE, embed, load_model

    gaps = range(1, len(parts))
    before = [" ".join(parts[max(0, gap - WINDOW) : gap]) for gap in gaps]
    after = [" ".join(parts[gap : gap + WINDOW]) for gap in gaps]
    vectors = embed(load_model(GRANITE), before + after)
    count = len(before)
    # embed gives vectors of length 1, so their dot product is the cosine.
    return [dot(vectors[i], vectors[count + i]) for i in range(count)]


def cut_at_weakest(
    parts: list[str], scores: list[float], size: int
) -> list[str]:
    """Join sentences into pieces of at most size words. If they are too
    long, they are cut at the gap with the lowest score, and each side is
    cut the same way. No cut leaves fewer than MIN_WORDS words on either
    side."""
    if word_count(parts) <= size:
        return [" ".join(parts)]
    # The gap before parts[gap] has the score scores[gap - 1].
    allowed = [
        gap
        for gap in range(1, len(parts))
        if word_count(parts[:gap]) >= MIN_WORDS
        and word_count(parts[gap:]) >= MIN_WORDS
    ]
    if not allowed:
        # A sentence or two longer than size: no gap to cut at.
        return fixed_chunks(" ".join(parts), CHUNK_WORDS, OVERLAP_WORDS)
    cut = min(allowed, key=lambda gap: scores[gap - 1])
    return cut_at_weakest(
        parts[:cut], scores[: cut - 1], size
    ) + cut_at_weakest(parts[cut:], scores[cut:], size)


def child_chunks(text: str, size: int = CHILD_WORDS) -> list[str]:
    """Cut a passage's text into children: whole sentences, joined until a
    child has at least size words. Sentences left over at the end join
    the last child, so no child is shorter than that, unless the whole
    text is."""
    children: list[str] = []
    current: list[str] = []
    for sentence in sentences(text):
        current.append(sentence)
        if word_count(current) >= size:
            children.append(" ".join(current))
            current = []
    if current and children:
        children[-1] += " " + " ".join(current)
    elif current:
        children.append(" ".join(current))
    return children


def split_blocks(body: str) -> list[str]:
    """Cut a section's text into blocks at its blank lines: paragraphs,
    lists, tables and code blocks. A code block stays whole, blank lines
    and all."""
    blocks = []
    lines: list[str] = []
    in_code = False
    for line in body.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if line.strip() or in_code:
            lines.append(line)
        elif lines:
            blocks.append("\n".join(lines))
            lines = []
    if lines:
        blocks.append("\n".join(lines))
    return blocks


def pack_blocks(blocks: list[str], size: int) -> list[str]:
    """Join whole blocks into chunks of at most size words. A block of up
    to TOPIC_WORDS words stays whole, alone if it is longer than size. A
    longer block is cut between sentences, where its topic changes."""
    chunks = []
    current: list[str] = []
    words = 0
    for block in blocks:
        count = len(block.split())
        if current and words + count > size:
            chunks.append("\n\n".join(current))
            current = []
            words = 0
        if count > TOPIC_WORDS:
            parts = sentences(block)
            chunks += cut_at_weakest(parts, gap_scores(parts), TOPIC_WORDS)
        else:
            current.append(block)
            words += count
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def section_passages(
    source: str, heading: str, body: str, meta: Metadata
) -> list[Passage]:
    """One passage for a section, or, past CHUNK_WORDS words, one passage
    for each chunk of whole blocks, all under the section's heading."""
    if len(body.split()) <= CHUNK_WORDS:
        return [Passage(source, heading, body, meta)]
    return [
        Passage(source, heading, chunk, meta)
        for chunk in pack_blocks(split_blocks(body), CHUNK_WORDS)
    ]


def heading_level(line: str) -> int:
    """1 for a # heading, 2 for ##, and so on; 0 for any other line."""
    hashes = len(line) - len(line.lstrip("#"))
    return hashes if line[hashes : hashes + 1] == " " else 0


def heading_path(headings: list[tuple[int, str]]) -> str:
    """The headings a section sits under, joined with >: every level below
    the document's title, or the title alone when there is none."""
    below_title = [name for level, name in headings if level > 1]
    if below_title:
        return " > ".join(below_title)
    return headings[0][1] if headings else ""


def split_passages(source: str, text: str, meta: Metadata) -> list[Passage]:
    """Cut a Markdown document into passages, one for each heading, under
    the headings above it, and a long section into chunks of whole
    blocks. A # inside a code block is code, not a heading."""
    passages = []
    headings: list[tuple[int, str]] = []  # (level, text), outermost first
    lines: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        level = 0 if in_code else heading_level(line)
        if level:
            body = "\n".join(lines).strip()
            if body:
                heading = heading_path(headings)
                passages += section_passages(source, heading, body, meta)
            # A new heading closes the headings at its own level and deeper.
            headings = [pair for pair in headings if pair[0] < level]
            headings.append((level, line[level:].strip()))
            lines = []
        else:
            lines.append(line)
    body = "\n".join(lines).strip()
    if body:
        passages += section_passages(
            source, heading_path(headings), body, meta
        )
    return passages


def front_matter(text: str) -> tuple[dict[str, str], str]:
    """The fields between the --- lines at the top, and the text after."""
    lines = text.splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        return {}, text
    end = lines.index("---", 1)
    fields = {}
    for line in lines[1:end]:
        name, _, value = line.partition(":")
        fields[name.strip()] = value.strip()
    return fields, "\n".join(lines[end + 1 :]) + "\n"


def to_markdown(path: Path) -> str:
    """The file's text as Markdown: web pages and PDFs are converted."""
    if path.suffix == ".pdf":
        return pdf_to_markdown(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        return html_to_markdown(text)
    _, markdown = front_matter(text)
    return markdown


def own_fields(path: Path) -> dict[str, str]:
    """The metadata fields the file carries itself."""
    if path.suffix == ".pdf":
        # A PDF's dates say when the file was made, not when its text
        # changed, and its Author is often whoever made the file.
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        return html_fields(text)
    fields, _ = front_matter(text)
    return fields


def day(text: str) -> str:
    """The first date in text as 2026-12-01, or "" when there is none."""
    found = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", text)
    if found is None:
        return ""
    return "-".join(found.groups())


def first_heading(markdown: str) -> str:
    """The text of the first # heading, or "" when there is none."""
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def read_access(folder: Path) -> set[str]:
    """The files that everyone may read, from the folder's access.toml."""
    path = folder / ACCESS_FILE
    if not path.is_file():
        return set()
    with path.open("rb") as file:
        return set(tomllib.load(file).get("public", []))


def read_metadata(path: Path, markdown: str, public: set[str]) -> Metadata:
    """The document's title, date, author and who may read it."""
    fields = own_fields(path)
    title = first_heading(markdown) or path.stem
    # Markdown calls it date; web pages often article:modified_time.
    date = day(fields.get("date") or fields.get("article:modified_time", ""))
    author = fields.get("author", "")
    return Metadata(title, date, author, access_of(path.name, public))


def access_of(name: str, public: set[str]) -> str:
    """Who may read the file: a file access.toml does not name is staff."""
    return "public" if name in public else "staff"


def skip_reason(path: Path) -> str:
    """Why ingest leaves the file out, or "" when it can read it."""
    if path.suffix not in FORMATS:
        return "not Markdown, HTML or PDF"
    if path.suffix == ".pdf" and needs_ocr(path):
        if shutil.which("tesseract") is None:
            return "a scan, and Tesseract is not installed"
    return ""


def readable_files(folder: Path) -> list[Path]:
    """The files in folder that ingest can read, in name order."""
    return [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and not skip_reason(path)
    ]


def read_file(path: Path, public: set[str]) -> list[Passage]:
    """Turn one file into Markdown, read its metadata, cut it up."""
    markdown = to_markdown(path)
    meta = read_metadata(path, markdown, public)
    return split_passages(path.name, markdown, meta)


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
        if path.name == ACCESS_FILE or path.name.startswith("."):
            continue
        if path.is_file():
            reason = skip_reason(path)
            if reason:
                reasons[path.name] = reason
    return reasons
