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

reads every Markdown, HTML and PDF file in the folder, turns each web page
and each PDF into Markdown first (`src/docqa/convert.py` for web pages,
`src/docqa/pdf.py` for PDFs), cuts each file into passages (one for each
heading, each keeping the file it came from) and prints how many passages
each file gave. It names every file it skipped, with the reason: Word files
are not read.

A PDF's text comes from its text layer, read with
[pdfplumber](https://github.com/jsvine/pdfplumber): DocQA puts a page in two
columns back into reading order, left column first, and marks a line as a
heading when its letters are bigger than the body text. A scanned page has
no text layer; DocQA reads it with [Tesseract](https://github.com/tesseract-ocr/tesseract),
an OCR (optical character recognition) program you install yourself:

```bash
brew install tesseract             # macOS
sudo apt install tesseract-ocr     # Ubuntu and Debian
```

On Windows, run the newest 64-bit installer listed on
[Tesseract installer for Windows](https://github.com/stweil/tesseract/wiki)
(the UB Mannheim page now points there), and add the folder it installs
to (it suggests `C:\Program Files\Tesseract-OCR`) to your `PATH`.

Without Tesseract, ingest skips a scanned PDF and says so.

```bash
uv run docqa convert ../samples/harbour-leaflet.pdf
```

prints the Markdown that ingest makes of one file, before it is cut into
passages: the way to check a converter on a new kind of document.

`samples/` holds files that show what ingest reads and skips; they are not
part of the documents DocQA answers from:

- the returns policy (`documents/returns-policy.md`) as a web page, a PDF and
  a Word file, with a short "At a glance" table added: the web page has a
  menu, a cookie banner and a footer around the content, the PDF a header and
  a page number on each of its three A5 pages, and the Word draft a header, a
  footer and one tracked change ("30" deleted, "60" inserted);
- `harbour-leaflet.pdf`, a care leaflet for the Harbour teapots in two
  columns, whose text layer runs line by line across both columns;
- `kilnworth-letter.pdf`, a scanned letter from the supplier: one picture of
  a page and no text layer.

They were generated with fpdf2, python-docx and Pillow (the tracked change
was added to the XML by hand; the letter was drawn, blurred and turned a
little, as a cheap scanner would save it).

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
