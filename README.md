# DocQA

DocQA answers questions from a set of documents and says which document
each answer came from. It is the project of AI Engineering, Level 2 (RAG,
Evals and Data), on devfoxlabs: each module of the course adds one piece,
and the tag `m01`, `m02`, … holds the code as it stood at the end of that
module.

## The documents

`documents/` holds ten files for a small online shop that sells mugs,
teapots and lamp shades: its returns policy, shipping rules, product
guides and two private files (a supplier's price list and part of the
staff handbook). Nine are Markdown; `shipping.html` is the shipping page
as the shop's help centre serves it, menu, cookie banner and footer
included. The shop, its policies and every name in them were
written for the course; they describe no real shop or person.

## Install

You need [uv](https://docs.astral.sh/uv/).

```bash
cd python
uv sync
```

## Ingest the documents

```bash
uv run docqa ingest ../documents
```

reads every Markdown and HTML file in the folder, turns each web page into
Markdown first (`src/docqa/convert.py`), cuts each file into passages (one
for each heading, each keeping the file it came from) and prints how many
passages each file gave. It names every file it skipped: PDFs and Word
files are not read yet.

`samples/` holds the returns policy (`documents/returns-policy.md`) as a
web page, a PDF and a Word file, with a short "At a glance" table added:
the web page has a menu, a cookie banner and a footer around the content,
the PDF a header and a page number on each of its three A5 pages, and the
Word draft a header, a footer and one tracked change ("30" deleted, "60"
inserted). They were generated from the Markdown file with fpdf2 and
python-docx (the tracked change was added to the XML by hand). They are
not part of the documents DocQA answers from; they show what ingest reads
and skips:

```bash
uv run docqa ingest ../samples
```

## Search and ask

```bash
uv run docqa search "How many days do I have to return an unused mug?"
```

builds a keyword index over the passages and prints the three that share
the most words with the question, best first, with how many words each
shares.

```bash
uv run docqa ask "How many days do I have to return an unused mug?"
```

sends those three passages and the question to Claude Haiku 5.5 through
Anthropic's SDK, then prints the answer and the files it cites. It needs
an Anthropic API key: copy it into a file `python/.env` as
`ANTHROPIC_API_KEY=...` (the file is ignored by Git). The search is naive
keyword matching on purpose: Module 1 of the course ends by showing the
questions it misses.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

The tests never call a model, so they need no API key. GitHub Actions
runs the same checks on every push.
