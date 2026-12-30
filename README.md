# DocQA

DocQA answers questions from a set of documents and says which document each
answer came from. When the documents do not answer a question, it says "I
don't know".

It is the project of AI Engineering, Level 2 (RAG, Evals and Data), on
devfoxlabs. Each module of the course adds one piece, and the tag `m01`,
`m02`, … holds the code as it stood at the end of that module.

## What it does

- **Reads** Markdown, HTML and PDF files, and knows who may read which file.
- **Finds** three passages by meaning and sorts them with a second model. A
  question in German finds an English page.
- **Answers** with an open-weight model on your own computer. No key, and no
  text leaves it. A hosted model of Anthropic, Google or OpenAI is one setting
  away.
- **Shows its sources**: a web page (`web/`) and an API (`python/`, described
  in `openapi.json`).
- **Measures itself**: `docqa release` scores it once on questions that nobody
  worked with.

## Start it

You need [uv](https://docs.astral.sh/uv/), Node.js 24 or later, about 10 GB of
free disk for the models and 16 GB of memory. The documents here belong to a
bike hire shop, which was made up for the course (`final/README.md`).

In one terminal:

```bash
cd python
uv sync
uv run docqa ingest ../final/documents
cp ../web/.env.example ../web/.env.local
echo "DOCQA_TOKEN=$(uv run docqa user add ana --documents ../final/documents)" \
  >> ../web/.env.local
uv run docqa serve --documents ../final/documents
```

The same in PowerShell on Windows:

```powershell
cd python
uv sync
uv run docqa ingest ..\final\documents
Copy-Item ..\web\.env.example ..\web\.env.local
$token = uv run docqa user add ana --documents ..\final\documents
"DOCQA_TOKEN=$token" | Add-Content ..\web\.env.local
uv run docqa serve --documents ..\final\documents
```

In a second one:

```bash
cd web
npm ci
npm run dev
```

Open `http://localhost:3000` and ask "How much is a town bike for a day?". The
first question downloads the models and prepares the search: that can take 20
minutes or more. The next ones take seconds.

## Is it good enough?

The final project's sealed questions were scored once, on 30 December 2026,
with Qwen3 1.7B and the default search ([the report](final/report.md)):

| Score | DocQA | Target | Keyword search |
| --- | --- | --- | --- |
| A right passage in the first three | 21 of 21 | 19 | 13 |
| A right answer | 19 of 21 | 17 | 15 |
| "I don't know" when there is no answer | 11 of 12 | 11 | not asked |
| Answered from the newer page | 8 of 10 | 8 | not asked |

A customer got a staff passage in 0 of 64 replies, and a deleted document
answered in 0 of 10. `docqa release --rehearse` scores the open questions, as
often as you like.

## What it does not do

- It can be wrong. The report says how often, for one small model. Open the
  source before you act on an answer.
- It is a program for one computer. The API speaks plain HTTP. Before it goes
  on the internet, it needs HTTPS in front of it.
- The web page has no login. It holds one token, so everybody who opens it
  asks as the same user.
- There are two kinds of readers, customers and staff. A document for one
  person only is not possible.
- One local model writes one answer at a time. Ten customers at once wait in a
  queue.
- It reads Markdown, HTML and PDF. It does not read Word files.

## Reference

The rest of this page has one section for each part, in the order in which the
course built them.

## The documents

`documents/` holds thirteen files for a small online shop that sells mugs,
teapots and lamp shades: its returns policy, shipping rules, product
guides, two private files (a supplier's price list and part of the
staff handbook), the transcript of a live video in which the shop's
potter answers customers' questions (`workshop-live-qa.md`, one long run
of text with no headings) and the page for shops that resell its goods
(`stockist-api.md`, with subheadings, lists, tables and code blocks), an
old help-centre page of answers from 2025 that newer pages have since
changed (`help-faq.md`), and `access.toml`, which says which files
everyone may read. Twelve are Markdown; `shipping.html` is the shipping page
as the shop's help centre serves it, menu, cookie banner and footer
included. The shop, its policies and every name in them were
written for the course; they describe no real shop or person.

## Install

You need [uv](https://docs.astral.sh/uv/).

```bash
cd python
uv sync
```

The embedding model's libraries (PyTorch and sentence-transformers) make
this the biggest step: about 1 GB of disk on a Mac. On Linux, uv takes
PyTorch from PyTorch's own index of CPU-only builds (`[tool.uv.sources]`
in `pyproject.toml`), which leaves out NVIDIA's GPU libraries.

## Ingest the documents

```bash
uv run docqa ingest ../documents
```

reads every Markdown, HTML and PDF file in the folder, turns each web page
and each PDF into Markdown first (`src/docqa/convert.py` for web pages,
`src/docqa/pdf.py` for PDFs), cuts each file into passages (one for each
heading, each keeping the file it came from) and prints how many passages
each file gave. A passage's heading is the path of headings above it,
such as `Placing an order > Order status`, without the document's title;
a `#` line inside a code block is code, not a heading. A section longer
than `CHUNK_WORDS` words (200) is cut by its structure: into blocks at its
blank lines (paragraphs, lists, tables, and code blocks, which stay whole
with their blank lines), then whole blocks are packed into chunks of at
most that many words (`split_blocks` and `pack_blocks` in
`src/docqa/ingest.py`). A block of up to `TOPIC_WORDS` words (200) stays
whole. A longer block, a run of text with no marks such as the transcript,
is cut where its topic changes: into sentences, then each gap between two
sentences gets a score, how alike in meaning the `WINDOW` sentences (3)
before it and after it are, from Granite, DocQA's first embedding model
(`gap_scores`). The
block is cut at its lowest-scoring gap, and each side the same way, until
every piece has at most `TOPIC_WORDS` words, and no cut leaves fewer than
`MIN_WORDS` words (30) on either side (`cut_at_weakest`). Only a sentence
longer than that is cut into fixed-size chunks of `CHUNK_WORDS` words, each
starting with the last `OVERLAP_WORDS` words (20) of the chunk before it
(`fixed_chunks`). Every chunk keeps its section's heading. The longest
passage is 321 tokens of the search model, inside the 512 it reads;
`docqa sizes` checks it. It names every file it skipped,
with the reason: Word files are not read.

The passages are the **parents**: what the model reads when it answers.
Search by meaning does not run on them, but on their **children**, small
chunks of whole sentences cut from each passage (`child_chunks`): sentences
are joined until a child has at least `CHILD_WORDS` words (20), and
sentences left over at the end join the last child. Each child keeps its
parent's heading and leads back to its parent (`src/docqa/parents.py`).

Ingest keeps what it read in a store, `.docqa/store.json` inside the
documents' folder (Git ignores it): each file's passages, its fingerprint
(the SHA-256 of its bytes) and its access. Run it again and it reads only
the files that are new, or whose fingerprint or access changed; it keeps
the other files' passages from the store, and takes out the passages of a
file that is gone. It prints a line for each file it read, then a summary
such as `1 read, 10 unchanged, 1 removed`, and names each file it removed.
`VERSION` in `src/docqa/store.py` is raised whenever a change to the code
changes the passages ingest makes of a file, so the next run reads every
file again. The store is written to `store.json.partial` first and then
put in its place, so a run stopped halfway leaves the last store whole.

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

A table on a PDF page is found by the lines drawn around its cells, and
comes out as Markdown rows, one row a line with its cells between bars
(`| Unused item | 60 days | You |`), in the place the table stood; its
words are not kept a second time as plain text. A web page's table comes
out the same way. A picture keeps its words: on a web page, its `alt`
text, as `[Picture: …]` (a picture with `alt=""` only decorates and is
left out); in a PDF, the words Tesseract reads in it, its lines joined by
` / `. A picture with no words in it, such as a photo, leaves nothing; on
a machine without Tesseract, it is marked `[Picture: not read, …]`.

Ingest also cleans what is not content. A PDF's page header and page
number are lines at the top or bottom of more than half of its pages, with
every number read as `#` (`Page # of #`); they are taken out, so a sentence
cut by a page break is whole again. A web page that marks its content with
`<main>` gives only what is inside it, so a cookie banner outside it is
left out; inside `<main>`, an article's own `<header>` is kept. A passage
whose heading and text repeat an earlier one, ignoring case and line breaks,
is left out, and ingest says how many it left out of each file.

Every passage carries its document's metadata: its title (the first `#`
heading, or the file name), the day its text last changed, its author, and
who may read it. The date and the author come from the file itself: a
Markdown file's front matter (`date:` and `author:` lines between two `---`
lines at the top), a web page's `<meta name="author">` and
`<meta property="article:modified_time">`. A PDF's fields are not read: its
`CreationDate` and `ModDate` say when the file was made or saved, not when
its text changed, and its `Author` is often whoever made the file. Neither is
the file's modified time read, which changes whenever the file is copied. A date nobody wrote stays empty.

Who may read a document is not written in the document. Each folder's
`access.toml` lists the files everyone may read (`public = [...]`); a file
it does not list is for the shop's staff only, so a new file is private
until someone adds it. Ingest prints each file's date and access, and
search prints them beside every passage. The mark does not hide anything
yet: Module 5 of the course filters search by who is asking.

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
  a page and no text layer;
- `lamp-shades-sheet.pdf`, a one-page product sheet with two pictures: the
  label inside every shade, whose words ("MAX 10 W") are in the picture
  only, and a drawing of a shade with no words, under its caption.

The web page also has a picture with `alt` text in "Packing a return",
a decorative icon (`alt=""`) in a heading, and its title in an
`<article>`'s own `<header>`. Its text repeats the PDF's, so
`docqa ingest ../samples` keeps one copy of 14 passages; only "Packing a
return" differs, by the picture's words.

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

reads the passages from the store that ingest wrote, so run ingest first,
and again whenever the documents change. It builds a keyword index over
the passages and prints the three that share
the most words with the question, best first, with how many words each
shares.

```bash
uv run docqa ask "How many days do I have to return an unused mug?"
```

sends those three passages, each with its file, title and date, and the
question to Claude Haiku 5.5 through
Anthropic's SDK, then prints the answer and the files it cites. It needs
an Anthropic API key: copy it into a file `python/.env` as
`ANTHROPIC_API_KEY=...` (the file is ignored by Git). The search is naive
keyword matching on purpose: Module 1 of the course ends by showing the
questions it misses.

`docqa search` shows three passages, the number `ask` reads. `--top 8`
shows eight, with `--meaning`, `--database`, `--bm25`, `--hybrid`,
`--rerank` or keywords: use it
when you label a question, to find every passage that answers it. Give one
way to search at most.

## Embed a text

```bash
uv run docqa embed "How long can I send a mug back?"
```

turns the text into a vector with DocQA's embedding model,
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
(E5 for short; open weights, MIT licence), and prints how many numbers the
vector has, the model's name and the first eight numbers. The model runs
on your computer: the first run downloads it from Hugging Face (about
490 MB) and keeps it in the download cache, so later runs do not download
it again. Every text gives 384 numbers, a one-word text and a whole
passage alike; texts with the same meaning get vectors that lie close
together, even when they share no word. The model reads about a hundred
languages, so a question in Portuguese finds the English passage that
answers it.

Until `docqa compare` (below) measured both, DocQA searched with
[granite-embedding-107m-multilingual](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual)
(Granite; Apache 2.0, about 220 MB). Two parts still use Granite, because
their numbers were set with it: ingest cuts a long run of text where
Granite's scores fall, and the near-copy limits of `docqa cases` were
measured with Granite's vectors (`GRANITE` in `src/docqa/embed.py`). So a
change of search model changes neither the passages nor the near-copies. `--model` names another
sentence-transformers model to use instead, as
`--model sentence-transformers/all-MiniLM-L6-v2`. `embed` makes the
vector a passage gets; `--question` makes the one a question gets instead.
Granite makes the same vector either way, but some models are trained to
see a question and a passage marked differently: Qwen3-Embedding wants an
instruction in front of a question, multilingual-e5 wants `query: ` and
`passage: `. `src/docqa/embed.py` adds them (`embed_question` for a
question, `embed` for passages), from the model's own settings or, where
those name none, from `PROMPTS`, copied from the model card. Only `embed`
and the `--meaning` searches below load PyTorch, so `ingest` and a search
by keywords stay quick.

## Search by meaning

```bash
uv run docqa search --meaning "How long can I send a mug back?"
```

embeds the question as a question, finds the children whose vectors point
most nearly the same way as the question's, and prints the three passages
they come from, each once, with the cosine similarity of its closest child
(1 is the same direction): `children` and `nearest_parents` in
`src/docqa/parents.py`. A small child is about one thing, so its vector
matches a question sharply; its parent holds the whole answer around it.
`src/docqa/similarity.py` holds the measures: `dot`, `length`, `cosine`,
`distance`, `normalize` and `nearest`. DocQA sets every vector to length 1
(`normalize`), so the dot product is the cosine and `nearest` ranks by the
dot product alone. The search is exact: `nearest` compares the question
with every vector, in one NumPy matrix product of 4-byte numbers, so it
always finds the true closest vectors. `ask --meaning` answers from the passages found this way,
and `--model` works here too. Closeness numbers from different models cannot
be compared: each model spreads its vectors in its own way.

The first search by meaning embeds every child and saves the vectors in
`.docqa/vectors/`, one file per model and kind of text
(`src/docqa/vectors.py`): `<model>.children.json` for the children,
`<model>.json` for the whole passages that `map` draws. It prints
`embedded 184 chunks`. Later searches embed only the question. Each vector
is saved under the SHA-256 of the text, so after an ingest only new or
changed texts are embedded, and the vectors of removed ones are dropped. The file also records what made the vectors: DocQA's `VERSION` for
vectors (`src/docqa/embed.py`), the model's name and its document prompt.
When any of them differs, every passage is embedded again.

### Contextual chunks

Before a child is embedded, a small open-weight model, Qwen3 0.6B
(`Qwen/Qwen3-0.6B`, Apache 2.0, about 1.5 GB, downloaded once and run on
this computer), reads the child's whole document and writes one line on
where the child sits and what it is about (`src/docqa/context.py`). The
line goes between the heading and the child's text, so the child "Each box
gets its own tracking link." is embedded with a line saying it belongs to
the shipping page's section on large orders. The model only helps search:
the passages the model answers from are unchanged.

The first search writes a line for every child and prints
`wrote 184 context lines`; on a laptop's processor that takes several
minutes. The lines are saved in `.docqa/contexts/<generator>.json`, each
under the SHA-256 of its prompt, so later searches write none. When a
document changes, every child of that document gets a new line, since the
line depends on the whole document. Raise `VERSION` in
`src/docqa/context.py` when the instruction changes: every line is then
written again. The tests never load the model: a fixture in
`tests/conftest.py` writes a line that names the document's title.

## Map the collection

```bash
uv run docqa map --question "Can I pay with PayPal?"
```

squashes each saved vector (384 numbers) into two, so every passage can
stand as a dot on a flat map, and writes the map to `map.svg`: open it in a
browser, and point at a dot to see its passage. Dots are coloured by
document; each `--question` is a black ring. `--method tsne` (the default)
keeps each passage's nearest neighbours near it; `--method pca` keeps the two
directions the passages spread along most, and prints how much of the
spread that is. `src/docqa/plot.py` holds `flatten`, `spread_kept`,
`neighbours_kept` and `svg_map`, on scikit-learn's `PCA` and `TSNE`.

A map always loses something. `neighbours kept` says how much: for each
passage, the share of its five nearest neighbours in all 384 numbers that
are still among its five nearest on the map. For each question, `map` also
prints its closeness to the nearest passage, worked out in all 384 numbers,
not on the map: a low number points to something the documents do not
cover.

## Count the tokens

```bash
uv run docqa sizes
uv run docqa sizes --files
```

counts how many tokens the embedding model reads of each passage (its
heading and text, with the model's document prompt and its start and end
marks), and prints the shortest, the middle and the longest. An embedding
model reads only so many tokens, 512 for DocQA's model, and drops the rest
without a word, so `sizes` lists every passage longer than that, longest
first. `--files` counts each whole file instead, as if it were one passage:
most of DocQA's files are longer than 512 tokens, which is one reason
ingest cuts them into passages. `token_count` in `src/docqa/embed.py` does
the counting, with the model's own tokenizer.

## Save the passages in PostgreSQL

```bash
docker compose up -d --wait
uv run docqa db
```

`docker compose up` starts PostgreSQL 19 with the pgvector extension in
Docker, as `compose.yaml` says: reachable from this computer only, on port
5433, with its files in a Docker volume named `data` that outlives the
container. `docqa db` turns pgvector on and saves the passages of the last
ingest, one row each, numbered as `search` numbers them, in a `passages`
table with an index on `source`, and prints how many each source has. It
also saves the children of those passages (see "Search by meaning"), one
row each in a `children` table: the number of its parent, its parent's
file (`source`) and access, the embedding model that made its vector
(`model`), and its vector, a `vector(384)` column. A
child's vector is taken from `.docqa/vectors` when its text has not
changed, so a second run embeds nothing. Set `DATABASE_URL` (in the
environment or a `.env` file) to use another database;
`src/docqa/database.py` holds the SQL. Open the database yourself with
`docker compose exec db psql -U docqa -d docqa`, and stop it with
`docker compose stop`.

`docqa db` never changes the tables a search reads. It builds new ones
beside them, `passages_next` and `children_next`, from scratch, so they
always have the columns the code expects, and commits them. Then it
switches in one transaction: the live tables become `passages_previous`
and `children_previous`, and the new ones take their names. A search
sees the old tables or the new ones, never none: searches keep answering
while `docqa db` runs. The switch waits at most a second for searches
that hold a table, so new searches never wait long behind it; after five
tries it gives up, says so, and changes nothing. Run it again later.
`uv run docqa db --switch-back` swaps the live tables with the previous
ones, in one transaction too, when the new build turns out worse; run it
again to go forward.

```bash
uv run docqa search "How many days of holiday do I get?" --database
uv run docqa search "How many days of holiday do I get?" --database --reader staff
uv run docqa search "Can it come on Saturday?" --database --source shipping.html
```

`--database` finds passages by meaning in PostgreSQL instead of the file:
one query measures every child with pgvector's cosine distance (`<=>`),
keeps each parent's closest child and returns the three closest parents,
as `--meaning` does. It is an exact search; 184 children need no index.

Every search knows who is asking. `--reader` is `customer` (the default)
or `staff`, and `src/docqa/readers.py` maps each to the access groups it
may read: a customer reads `public` passages only, staff read `public` and
`staff`. Without `--reader`, a search reads as a customer: the least
access, never the most. `--source` keeps only the passages from that file;
give it again for more files. Both are part of the search, not a step
after it: in PostgreSQL they are the query's `WHERE`, which runs before
its `LIMIT`, so the three passages are the closest three the reader may
read. `nearest_parents_in` has no default for `groups`, so no code can
search without saying who asks. The keyword and `--meaning` searches take
both options too, and so does `ask`.

### Why PostgreSQL and not a dedicated vector database

DocQA keeps its vectors in the same database as its passages on purpose.
A passage, its access and its children's vectors change in one
transaction, so a search can never return a child whose passage was
deleted or made private a moment ago. A dedicated vector database, such
as Qdrant, Milvus, Weaviate, Chroma or Pinecone, would hold a second copy
that has to be kept in step by DocQA's own code. That is worth it when
the vectors no longer fit one server, or when measured search load is
more than PostgreSQL and its replicas can serve. DocQA has 184 children;
both are far away.

## Measure search and answers apart

```bash
uv run docqa eval ../evals/questions.json --search-only
uv run docqa eval ../evals/questions.json --local
```

A wrong answer has two possible causes: search did not find the passage
that answers the question, or the model read it and still answered
wrong. `docqa eval` tells them apart. `evals/questions.json` is the main
set of labelled questions; each names its kind, the passages that answer
it (its label), and the patterns a right answer matches (regular
expressions, ignoring case; every one must match). A reader other than
a customer is named with `"reader"`. `src/docqa/evaluate.py` reads them
and does the checks.

For each question, `eval` runs three measurements: **search** (is a
passage the case names among the three that `--database` finds?), the
model **given** only the passages the case names (is its answer right?),
and the **whole** pipeline (is the answer right when the model reads what
search found?). It prints one line per question, then the counts and
where each case stands: `works` (found, and right), `model failed`
(found, but wrong), `search missed` (not found, and wrong) or `right
without it` (not found, yet right: the model answered from somewhere
else, or the case names the wrong passage). `--answers` prints both
answers under each line. `--search-only` runs search alone: no model, no
cost, in a second or two, so run it after every change to chunks, the
embedding model or search. After the counts, it prints how many cases
search found of each kind. Any mistake in the cases stops the run before
a model loads (see `docqa cases` below), so a typo never reads as a miss.

The answers come from Claude Haiku 5.5, which needs an API key, or with
`--local` from Qwen3 1.7B (`Qwen/Qwen3-1.7B`, Apache 2.0, about 4 GB,
downloaded from Hugging Face the first time and run on this computer; it
takes about as much memory). `docqa ask --local` answers
with it too. The local model always picks its likeliest next token, so it
gives the same answers on every run on one computer; Claude does not, so
run its eval twice. Ten questions take about two and a half minutes with
the local model on a laptop's processor. The instruction asks for one or
two short sentences, which a help page wants and which the patterns can
read.

## The labelled question set

```bash
uv run docqa cases ../evals/questions.json ../evals/held_out.json
```

`evals/` holds two files of cases. `questions.json` is the main set,
which you read and tune search on. `held_out.json` is the held-out
part: two cases of every kind, drawn by chance before any tuning, and
run only when a version is ready. A test keeps its fingerprint, so a
change to it is made on purpose.

Each case has a **kind**, a word for what makes it hard for search:
`plain` (the reader uses the document's words), `reworded` (other
words), `short` (a few words, as typed in a search box), `two places`
(two or more passages answer it), `exact term` (a code, a name or a
number decides it), `language` (not in English), `staff` (asked by
staff, answered by a staff-only document) and `transcript` (answered in
the workshop transcript, whose passages share one heading).

A **label** names each passage that answers the question on its own, by
`source` and `heading`, plus a `quote` from its text when the heading
alone names more than one passage, as in the transcript. To find every
passage that answers a question, run `docqa search` with `--top 8`, by
meaning (`--database`) and by keywords, and read each passage in both
lists.

`docqa cases` counts each file's cases by kind and all of them by reader,
names the documents no case asks about, and checks every label: it must
name exactly one passage, one its reader may read. It exits 1 on any
mistake, on a question in two files, or on a kind the main set or a
held-out file has no case of. With a held-out file it also loads the
embedding model and looks for near-copies (below), so it takes a few
seconds.

## Synthetic questions

```bash
uv run docqa write-questions --local --output ../evals/draft.json
uv run docqa cases ../evals/questions.json ../evals/held_out.json \
  --synthetic ../evals/synthetic.json
```

`docqa write-questions` asks a model to write questions from the
passages themselves: three for each passage (`--per-passage`), from every
document or only from those named with `--source`. Each draft case gets
its kind, its reader and its label from the passage it came from, and an
empty `must`: a synthetic case checks search, and `docqa eval` refuses to
run cases without patterns unless `--search-only` is given. The prompt is
in `src/docqa/synthetic.py`. It writes with Claude Haiku 5.5 (an API key),
or with `--local` with Qwen3 1.7B; all 134 passages take about seven
minutes with the local model on a laptop. It never overwrites a file.

A draft is not a test yet. Read every question and delete the ones the
passage does not answer, the ones that make no sense, and the ones that
need the passage to make sense ("How much water can the teapots hold?").
Questions from one passage are siblings: keep them all on one side.
`evals/synthetic.json` holds the 176 kept from 255 drafts.

A synthetic case is tuning data, like the main set: `--synthetic` adds a
file of them to the count, without the rule that every kind has a case.
`docqa cases` then compares every tuning question (main and synthetic)
with every held-out one. A pair whose words overlap by 0.6 or more
(Jaccard, over the words search keeps) or whose meanings reach 0.9
(cosine of their embeddings) is a near-copy, and it exits 1 naming the
tuning question; it never prints the held-out one. Delete or rewrite the
tuning question, never the held-out one.

## Where search ranks the right passages

```bash
uv run docqa eval ../evals/questions.json --search-only --ranks
```

Found or missed hides how high the passage was. With `--ranks`, `eval`
reads the first ten results of each search, not three, and prints the
place of the case's first labelled passage (`-` when it is not in the
ten), the counts as before (found still means among the first three,
the passages `ask` reads), then four measures averaged over the cases,
in `src/docqa/evaluate.py`:

- **recall@k**: the share of the case's labelled passages in the first
  k results;
- **precision@k**: the share of the first k results that are labelled
  passages, always out of k;
- **MRR**, the mean reciprocal rank: 1 divided by the place of the first
  labelled passage (1, 0.5, 0.33 …), 0 when it is not in the ten;
- **nDCG@k**, normalized discounted cumulative gain: each labelled
  passage in the first k gains 1 divided by log2(place + 1), and the sum
  is divided by what the best order would get, so 1 means every labelled
  passage at the top.

Recall, precision and nDCG are printed at 1, 3, 5 and 10. On the main
set, by meaning with E5: recall 0.70, 0.90, 0.93 and 0.94, MRR 0.85.
`--ranks` needs `--search-only`.

## Compare search settings

```bash
uv run docqa compare ../evals/questions.json
uv run docqa compare ../evals/questions.json ../evals/synthetic.json \
  --setting context --setting e5 --changed
uv run docqa compare --list
```

`docqa compare` searches every case with each setting and prints one row
per setting: how many vectors it searched, how many cases it found in the
first three, recall@3, nDCG@3, MRR and recall@10. It searches in memory,
exactly, so it needs no database, and each setting keeps its vectors in
`.docqa/vectors/`. Several files are one set: the main set and the
synthetic cases together are the set you tune on. `--setting` names the
settings, in order; without it, it runs the steps DocQA took (keywords,
whole passages, children, children with a context line, all with Granite)
then `e5`, and the setting it uses now, `rerank`. `--list` names them all; they are in
`SETTINGS` in `src/docqa/compare.py`.

Then it compares every setting with the first one, case by case: on how
many cases recall@3 went up and on how many it went down, and how often
chance alone splits the changed cases that unevenly, the two-sided sign
test (`sign_test`). Cases that score the same are left out: they cannot
say which setting is better. `--changed` names the cases that moved.

On the 225 tuning cases (`questions.json` and `synthetic.json`, 22
December 2026), E5 with context lines raised recall@3 on 17 cases and
lowered it on 3 against Granite with context lines (chance 0.003), so
DocQA searches with E5 now. The held-out part was run once, for that
change only: 3 cases up, none down.

A setting changes what search embeds and how, never the passages, so the
labels keep naming the same passages under every setting.

The children table stores which model made each vector, and `docqa eval`
and `docqa search --database` stop with `the database holds vectors of
…; run: docqa db` when it is not DocQA's model: a question embedded by
one model finds nothing true among another's vectors, though both have
384 numbers.

## Search by BM25

```bash
uv run docqa search "Can I swap a mug for one in a different colour?" --bm25
uv run docqa compare ../evals/questions.json ../evals/synthetic.json \
  --setting e5 --setting bm25 --changed
```

`--bm25` scores every passage by BM25 (Best Matching 25), the ranking most
search engines use for words, and prints the score beside each one. Like
keywords, it counts the words a passage shares with the question (stop
words left out, no model, no vectors), but three things change
(`src/docqa/search.py`): a word few passages hold counts for more than one
most hold (its idf, inverse document frequency); a word said again adds
less each time, never more than `K1 + 1` times its idf; and a passage
longer than the average needs more repeats to score the same (`B`). `K1`
is 1.2 and `B` 0.75, the values Lucene, Elasticsearch and SQLite's FTS5
start from (their documentation, 22 December 2026). A score has no fixed
scale: it grows with the number and the rarity of the question's words,
so it ranks the passages of one question and says nothing across
questions.

`bm25` is a setting of `docqa compare`. On the 225 tuning cases (22
December 2026) it found 194 against 179 for keywords (recall@3 0.85
against 0.78; 20 cases better, 4 worse, chance 0.002), and against E5 it
is 6 better and 32 worse. The six include five of E5's eight misses (the
swap, Brazil, returning an item you no longer want, tracking a return,
how long prices hold), where the question shares a rare word with its
passage; E5 wins the questions asked in other words or another language,
where BM25 has no shared word to go on. DocQA still searches with E5.

## Search by both: hybrid search

```bash
uv run docqa search "Do you deliver to Brazil?" --hybrid
uv run docqa compare ../evals/questions.json ../evals/synthetic.json \
  --setting e5 --setting hybrid --changed
```

`--hybrid` runs both searches, E5 by meaning and BM25 by words, takes the
first `FUSE_DEPTH` (50) passages of each, and merges the two lists into
one by reciprocal rank fusion (`fuse` in `src/docqa/search.py`): each list
gives a passage `1 / (RRF_K + place)`, with `RRF_K` at 60, and the sums
decide. It merges by place, never by score, because a cosine (about 0.8
for every passage of a question) and a BM25 score (from 2 to 27 for the
first passage) are on different scales: added, BM25 decides alone. A
passage both lists rank fairly high beats one that a single list ranks
first. The printed number is the fused score.

`hybrid` is a setting of `docqa compare`. On the 225 tuning cases (22
December 2026) it found 212 against 217 for E5 alone (recall@3 0.93
against 0.96): 5 cases better, 11 worse, chance 0.210. It finds Brazil
first (BM25 first, E5 fifth), but puts the swap question's "Exchanges"
seventh (BM25 first, E5 24th) behind passages both lists rank fairly
high. Other values of `RRF_K` (1 to 100) and a lower weight for BM25 did
not beat E5 either, so DocQA still searches with E5; the setting stays to
be compared again when the documents or the models change.

## Sort the first passages again: reranking

```bash
uv run docqa search "Can I swap a mug for one in a different colour?" \
  --rerank
uv run docqa compare ../evals/questions.json ../evals/synthetic.json \
  --setting e5 --setting rerank --changed
uv run docqa eval ../evals/questions.json --search-only --rerank
```

`--rerank` searches by meaning with E5, takes the first `RERANK_DEPTH`
(30) passages, and sorts them again with a reranker
(`src/docqa/rerank.py`): `BAAI/bge-reranker-v2-m3`, an open-weight
cross-encoder (Apache 2.0) that reads about a hundred languages. E5 is a
bi-encoder: it turns the question and each passage into vectors apart,
so the passages' vectors are made once, at ingest, and a search takes
milliseconds. A cross-encoder reads the question and one passage
together, as one text, and gives the pair a score from 0 to 1. It sees
both at once, so it is more careful, but nothing can be made ahead of
time: each passage costs one pass of the model, for every question. So
E5 finds the candidates and the reranker reads only those. The printed
number is the reranker's score. The model downloads once, about 2.3 GB,
and runs on this computer: no key, no cost per call. 30 passages take
about a second on a 2023 laptop (M2 Pro), more on a computer without a
GPU; E5 alone takes under 10 milliseconds.

`rerank` is a setting of `docqa compare`, and `docqa eval --rerank` sorts
the database search's first 30 again. On the 225 tuning cases (22
December 2026) it found 223 against 217 for E5 alone (recall@3 0.99
against 0.96, MRR 0.95 against 0.89): 9 cases better on recall@3 and 3
worse (chance 0.146, too few changed cases to say much: E5 missed only 8),
and the first labelled passage came higher on 32 cases and lower on 3, a
split chance makes fewer than once in a million times. The held-out part
was run once, for this change only: 2 cases up, none down. So DocQA now
reranks. Reading 10 or 20 passages instead of 30 found 221 and 222;
`Qwen/Qwen3-Reranker-0.6B`, an LLM-based reranker that scores a pair by
how likely the answer "yes" is, found 223 too but took twice as long.

## Change the question before the search

```bash
uv run docqa search "Can it come on Saturday?" --change rewrite
uv run docqa search "Can it come on Saturday?" --change multi-query
uv run docqa search "Can it come on Saturday?" --change hypothetical
uv run docqa compare ../evals/questions.json ../evals/synthetic.json \
  --setting rerank --setting rewrite --setting multi-query \
  --setting hypothetical --changed
```

`--change` lets a small local model, Qwen3 1.7B (the model of `docqa ask
--local`), change the question before E5 searches
(`src/docqa/rewrite.py`), in one of three ways:

- `rewrite`: one clearer, complete question, searched instead of the
  customer's.
- `multi-query`: three more versions of the question; E5 searches the
  question and each version, and the four lists are merged by place with
  `fuse`, as hybrid search merges two.
- `hypothetical`: a short made-up answer, embedded as a passage
  (`passage: `, not `query: `) and searched with, so E5 compares an
  answer with answers. Its facts may be wrong; only its wording is used.

Each line `searched:` shows a text E5 searched. The reranker then sorts
the first `RERANK_DEPTH` (30) passages, as `--rerank` does, and always
reads the customer's own question, never what the model wrote: a
rewrite can drift ("Can it come on Saturday?" became "Does it turn on
Saturday?" in one version), and the reranker should judge the passage
against what was asked. The model writes about 0.7 seconds a question
for a rewrite and about 2 for three versions or an answer on a 2023
laptop's graphics part (M2 Pro), on top of the reranker's second. What
it wrote is saved in `.docqa/rewrites/`, so a second run of the same
question, and every compare after the first, writes nothing.

`rewrite`, `multi-query` and `hypothetical` are settings of `docqa
compare`. On the 225 tuning cases (22 December 2026) against `rerank`:
`rewrite` found 224 against 223, one case better on recall@3 and none
worse ("Can it come on Saturday?", from 4th place to 3rd);
`multi-query` changed no case; `hypothetical` won that case and lost
another. On the main set of 49 alone, `rewrite` finds 49 against 48.
One case in 225 is far too few to pay a model call on every
question, so DocQA keeps `rerank` as its default and the three changes
stay an option to try on your own questions.

## How many passages: top-k and a relevance cut-off

```bash
uv run docqa search "Do you sell coffee beans?" --rerank --cut
uv run docqa ask "Do you deliver to Brazil?" --rerank --cut
uv run docqa cutoffs ../evals/questions.json ../evals/synthetic.json
```

Without `--cut`, `ask` reads the first three passages whatever their
scores. `--cut` (with `--rerank` or `--change`) lets the reranker's
scores decide (`src/docqa/cutoff.py`): it keeps at most `MOST` (5)
passages, each scoring at least `SHARE` (0.05) of the best passage's
score, and at least `FLOOR` (0.001). The share decides how many: it
compares each passage with the best one for the same question, so it
works whether a question's scores are high or low. The floor decides
whether any: when even the best passage scores below it, nothing is
kept, `ask` asks no model and says that nothing in the documents
answers the question. With `--cut`, scores print with four decimals, so
a score just under the floor never prints as it.

`evals/no_answer.json` holds 20 questions the documents do not answer,
written for the course. `docqa cutoffs` reranks the tuning cases and
these questions once (about 5 minutes on an M2 Pro), then prints, for
each floor, how many cases keep a labelled passage, how many passages a
question keeps on average, and how many answered cases and questions
with no answer are left with nothing. On 22 December 2026: the first
three found 223 of 225; the cut-off finds 224 with 2.54 passages a
question, and leaves 10 of the 20 questions with no answer with
nothing. The one answered case it empties is "Entregam no Brasil?",
whose best passage scores 0.0002. A question the documents almost
answer ("Can I reserve a teapot that is sold out?") still keeps
passages scoring up to 0.385: a cut-off cannot tell every unanswerable
question from an answerable one, so the answer itself must still say
when the passages do not answer.

## Send a question to one part first: routing

```bash
uv run docqa search "What should I do if the key leaks?" --rerank --route
uv run docqa routes ../evals/questions.json ../evals/synthetic.json
uv run docqa compare ../evals/questions.json ../evals/synthetic.json \
  --setting rerank --setting route
```

`--route` (with any search DocQA runs itself) lets Qwen3 1.7B send the
question to one part of the documents before the search
(`src/docqa/route.py`). The parts are `orders`, `products`, `stockists`
and `staff`, each a list of files and a condition: when a question
belongs there. The model is offered only the parts the reader may read,
so a customer never sees `staff`, and a label `none` for a question
that fits no part, or more than one. It writes nothing: one pass of the
model gives the probability of each label's first token, over the
labels only. The search keeps only the part's passages when the best
label is a part and its probability is at least `SURE` (0.9). For
`none`, or below `SURE`, it searches every part, as without `--route`.
Routing only ever removes passages: the reader's access filter still
decides what may be read. The choice goes to stderr, as
`routed: stockists 1.00, searching stockists only`. The scores are saved
in `<documents>/.docqa/routes/`; raise `VERSION` in `route.py` when the
parts or the instruction change.

`docqa routes` routes the tuning cases and the questions with no answer
(about a minute and a half on an M2 Pro), and prints, for each part, how many cases
go to the right part, to every part and to a wrong one, the same at
three thresholds, and the cases sent to a wrong part. On 22 December
2026: 158 of the 225 cases go to the right part, 49 to every part and 18
to a wrong one, and 16 of the 20 questions with no answer get `none`. A
wrong part loses the case: `docqa compare` finds 205 of 225 with
`route`, against 223 with `rerank`, 18 cases worse and none better.
Most wrong parts are parts that overlap: prices are in both the product
pages and Kilnworth's price list, and "order" means a customer's order
and a stockist's. DocQA keeps `rerank` as its setting and `--route` as
an option.

## Questions that need several passages: decomposition and multi-step retrieval

```bash
uv run docqa search "Can I use a discount code to buy a gift card, and how long does the card last?" --decompose
uv run docqa search "Can I return a teapot I bought in the sale with a gift card?" --steps
uv run docqa compare ../evals/several.json \
  --setting rerank --setting decompose --setting multi-step
```

Some questions need two passages, often from two files.
`--decompose` lets Qwen3 1.7B split the question into the smaller
questions it holds, at most three, before any search
(`src/docqa/decompose.py`). `--steps` searches the question first,
lets the model read the three passages found, and searches once more
for what it writes: one short question for the part those passages
answer least. Either way, every search runs as `--rerank` does, E5
then the reranker against its own text, and keeps its own list. The
lists then take turns to fill the results: the first of each list,
then the second of each, skipping a passage already taken. Scores
from different searches are not compared. Each text searched goes to
stderr, as `searched: How long does the card last?`. The model's
answers are saved in `<documents>/.docqa/decompose/`; raise `VERSION`
in `decompose.py` when an instruction changes.

`evals/several.json` holds 24 cases written for the course, each of kind
`several documents` and each with two labelled passages that are both
needed: 17 across two files, 7 in two sections of one. `docqa compare`
prints, under its table, how many cases have every needed passage in the
first 3. On 22 December 2026: every needed passage in the first 3 for 17
cases with `rerank`, 18 with `decompose` and 17 with `multi-step`. Qwen3
1.7B splits 15 of the 19 questions that ask two things in words, and
none of the 5 that hide the second thing ("Can I return a teapot I
bought in the sale with a gift card?"). Asked to write `DONE` when the
passages answer the whole question, it wrote `DONE` for all 24, the 7
with a needed passage missing included, so `--steps` always searches
exactly twice (`STEPS`). On the 49 labelled questions, which each need
one passage, the model splits none (it rewords one), so `decompose`
finds what `rerank` finds, and `multi-step` makes one case worse. DocQA
keeps `rerank` as its setting, and `--decompose` and `--steps` as
options.

## Search as a tool: the model decides

```bash
uv run docqa search "Can I return a teapot I bought in the sale with a gift card?" --tool auto
uv run docqa ask "Do you give a discount to students?" --tool first --local
uv run docqa searches ../evals/no_search.json ../evals/several.json \
  ../evals/no_answer.json ../evals/questions.json --tool auto
uv run docqa compare ../evals/questions.json \
  --setting rerank --setting tool --setting tool-forced --setting tool-first
```

`--tool` gives the model DocQA's search as a tool it may call, as in
Level 1, Module 8 of the course (`src/docqa/tool.py`). The model decides
whether to search, what to search for, and when it has enough. Every
search runs as `--rerank` does and sends the model its first three
passages. At most three searches run (`MOST_SEARCHES`); the call after
the third offers no tool, so the model answers. `docqa search --tool`
and `docqa ask --tool --local` ask Qwen3 1.7B on this computer, which
takes the tool through its chat template; `docqa ask --tool` asks Claude
through Anthropic's SDK, as `docqa ask` does, and needs
`ANTHROPIC_API_KEY`. Each query goes to stderr, or `searched: nothing`
when the model answered at once. Qwen3's replies are saved in
`<documents>/.docqa/tool/`; raise `VERSION` in `tool.py` when `SYSTEM`,
`RULES` or `SEARCH_TOOL` changes.

`--tool` takes how the loop starts. `auto`: the model decides from the
first call (`tool_choice` auto). `forced`: the first call must search,
and the model writes the query (`tool_choice` tool, naming the search;
Qwen3's reply is started with the request's first words). `first`:
DocQA searches the customer's own words before the first call, and the
model decides whether to search again. `evals/no_search.json` holds 12
messages, written for the course, that need no search: thanks,
greetings, questions about something else. `docqa searches` counts how
often the model searched for each file.

On 22 December 2026, with Qwen3 1.7B and the code of tag `m07`, before
`RULES` (below): with `auto`, it searched for
none of the 12 messages, and also for none of 24 of the 49 labelled
questions and 18 of the 20 questions with no answer, which it answered
from what it knows. `rerank` found a right passage in the first 3 for
48 of the 49 questions; `tool` 19, `tool-forced` 36 (its own short
queries, such as "delivery policies", missed), `tool-first` 48. On
`evals/several.json`, every needed passage was in the first 3 for 17
cases with `rerank`, 2 with `tool`, 4 with `tool-forced` and 17 with
`tool-first`: given the first passages, the model never searched
again. DocQA keeps `rerank` as its setting, and `--tool` as an option:
start it with `first` and let the model add searches.

## Read the misses

```bash
uv run docqa misses ../evals/questions.json ../evals/synthetic.json
uv run docqa misses ../evals/questions.json --detail
```

A score says how often search misses; `docqa misses` shows which cases
and why. It searches the cases you tune on with one setting (`e5`, the search
DocQA's reranker sorts again, unless `--setting` names another that
searches by meaning) and
prints each case none of whose labelled passages came in the first three:
the place of the first one in the first ten (`-` when it is not there),
the place and cosine of its best chunk among every chunk the reader may
read, the cosine of the chunk that came first, and the causes written
down for it. `--detail` prints the first three chunks and the labelled
passage's best one under each miss, the context line apart from the text.

The causes live in `evals/causes.json`, one record per miss you read: the
question, its causes and a note in plain words. A cause is one of
`label` (the case names too few passages, or the wrong ones), `question`
(it does not say what it means), `passage` (the document does not say
the answer in the words people ask with), `chunk` (what search embeds of
the passage, its child or its context line, hides the answer) and `model`
(question, passage and chunk are plain, and the embedding model still
ranks others first). A miss can have two. `docqa misses` counts them, says
how many misses have no cause yet, and names a case whose cause is written
down but which search finds now, so a change to search shows what it
fixed.

It refuses `held_out.json`: reading a held-out miss makes that case one
you tune on. Read only the held-out part's counts, with `docqa compare`.

Reading the misses of 22 December 2026 found eight on the 225 tuning
cases with E5, and two labels that named too few passages, fixed in
`synthetic.json`; one of those two cases is found now. The causes:
question 3, passage 3, model 3, chunk 2, label 1.

## The grounding prompt, measured on both sides

```bash
uv run docqa answers ../evals/no_answer.json --prompt none --local
uv run docqa answers ../evals/questions.json ../evals/no_answer.json --local
uv run docqa answers ../evals/questions.json --prompt docqa --local --answers
```

`docqa ask` sends the model `INSTRUCTION` (`src/docqa/generate.py`)
above the passages: answer from the passages, cite each fact, follow
the later date, and write exactly "I don't know" when the passages do
not answer. `docqa answers` measures what each of those rules does, as
in Level 2, Module 8 of the course. It answers every question in each
file with each prompt of `PROMPTS` (`src/docqa/answers.py`), from the
first three passages `--rerank` finds, and prints how many answers
match the file's patterns (`-` for a file without them) and how many
say "I don't know". Measure both sides: a prompt that makes the model
refuse more also refuses questions the passages answer.

| Prompt       | What it sends                                       |
| ------------ | --------------------------------------------------- |
| `none`       | the passages and the question, no rules             |
| `docqa`      | `INSTRUCTION` above the passages, as `docqa ask`    |
| `no-way-out` | `INSTRUCTION` without its "I don't know" sentence   |
| `strict`     | rules that allow no conclusion from the passages    |
| `system`     | `INSTRUCTION` as the system prompt                  |
| `tool`       | the tool loop of `--tool first`                     |

`--local` answers with Qwen3 1.7B on this computer; its answers are
saved in `<documents>/.docqa/answers/`, so a second run asks nothing
new (raise `VERSION` in `answers.py` when a prompt changes). Without
`--local`, Claude answers, and the command needs `ANTHROPIC_API_KEY`.
`--prompt` picks prompts; `--answers` prints every answer.

On 22 December 2026, with Qwen3 1.7B, of the 49 questions in
`questions.json` and the 20 in `no_answer.json`:

| Prompt       | Right of 49 | "I don't know" of 49 | "I don't know" of 20 |
| ------------ | ----------- | -------------------- | -------------------- |
| `none`       | 44          | 0                    | 0                    |
| `docqa`      | 42          | 5                    | 19                   |
| `no-way-out` | 42          | 0                    | 0                    |
| `strict`     | 39          | 4                    | 18                   |
| `system`     | 39          | 6                    | 20                   |
| `tool`       | 42          | 7                    | 18                   |

The way out is the rule that counts: without it, the model never wrote
"I don't know", and wrote "the passages do not mention it" in many
words of its own instead, which code cannot count. `none` scores most
right answers with long answers that happen to match the patterns, and
invents the rest. `strict` and `system` cost three right answers each.
DocQA keeps `INSTRUCTION` as it is.

The tool loop's `SYSTEM` had no grounding rule: with `--tool first`,
Qwen3 answered all 20 questions with no answer from what it knows. Put
in `SYSTEM`, the rules made it write "I don't know" for 23 of the 49
questions the passages answer. `RULES` in `src/docqa/tool.py` now
follows the passages of every search result, which gives the counts in
the table.

## Citations: the exact words, checked in code

```bash
uv run docqa ask "Can I visit the workshop?" --rerank --local --check
uv run docqa citations ../evals/questions.json ../evals/no_answer.json \
  --prompt docqa --prompt quotes --prompt quotes-first --local
```

A number such as `[1]` says which passage a fact came from, but nothing
checks it: the model can cite a passage that says something else.
`docqa ask --check` sends `QUOTED_INSTRUCTION` (`src/docqa/generate.py`)
instead of `INSTRUCTION`: after each fact, the passage's number and, in
quotation marks, the passage's exact words. `check_answer`
(`src/docqa/citations.py`) then splits the answer into claims and checks
each one in code:

| Verdict                  | What the code found                              |
| ------------------------ | ------------------------------------------------ |
| `no source`              | the claim cites no passage                       |
| `no such passage`        | it cites a number DocQA did not send             |
| `no words found`         | no quote, and no sentence of the passage fits    |
| `quote not in passage`   | the quoted words are not in that passage         |
| `quote does not support` | the words are there, but say something else      |
| `words found by DocQA`   | no quote, but a sentence of the passage fits     |
| `quote supports`         | the words are there and fit the claim            |

The last two keep the claim; the others drop it, and an answer with no
claim left becomes "I don't know." Words "fit" a claim when every
number of the claim is among them and they share at least half of the
claim's words (`supports`). That catches invented numbers and quotes
about something else, not a claim that turns a quoted sentence around:
a model that judges the meaning comes later in the course.

`docqa citations` checks every answer to each file, from the same
saved answers as `docqa answers`, and prints a table per file, a
column per prompt: how many claims got each verdict, then the right
answers and the "I don't know" answers before and after the check. `--claims` prints every claim with its
verdict and the words found. Its prompts:

| Prompt         | What it sends                                       |
| -------------- | --------------------------------------------------- |
| `docqa`        | `INSTRUCTION`: passage numbers only                 |
| `quotes`       | `QUOTED_INSTRUCTION`: each number with its words    |
| `quotes-first` | `QUOTES_FIRST`: the exact words first, then the answer |

On 23 December 2026, with Qwen3 1.7B, of the 49 questions in
`questions.json` and the 20 in `no_answer.json`:

| Prompt         | Right of 49, before / after | "I don't know" of 49, before / after | "I don't know" of 20, after |
| -------------- | --------------------------- | ------------------------------------ | --------------------------- |
| `docqa`        | 42 / 23                     | 5 / 24                               | 19                          |
| `quotes`       | 42 / 14                     | 4 / 26                               | 20                          |
| `quotes-first` | 45 / 9                      | 3 / 41                               | 19                          |

The check drops every unsupported claim, and with Qwen3 1.7B it also
drops most right answers: the model often puts the number before the
fact, copies the heading into the quote, or writes the fact in words of
its own. With `docqa`, DocQA finds the words itself, and keeps the most
right answers; but it then passes "Yes, you can visit the workshop" on
the sentence "The workshop itself is not open to visitors", which
`quotes` caught. It also keeps a true sentence about the stockist API as
the answer to "Can I sell my own mugs through your website?", a question
no passage answers: the words fit the claim, and the claim answers
another question. `quotes-first` writes long quotes and answers with no
numbers, so most of its claims have no source. That is why `docqa ask`
checks only with `--check`, and asks for quotes when it does.

## Saying "I don't know" the right way

```bash
uv run docqa ask "How long will a pickup point keep my parcel?" \
  --rerank --local --check --decline
uv run docqa declines ../evals/questions.json ../evals/no_answer.json --local
```

"I don't know" has three causes, and `--decline` (with `--rerank`) tells
them apart from the reranker's score for the best passage
(`src/docqa/declines.py`):

| Kind                        | When                                         | DocQA says                                   |
| --------------------------- | -------------------------------------------- | -------------------------------------------- |
| `nothing found`             | the best passage scores under 0.001 (`FLOOR`) | nothing in the documents is about it; no model is asked |
| `no answer in the passages` | the model, or the check, declines; best under 0.5 (`LIKELY`) | the passages do not answer it, and which files it read |
| `answer not used`           | the model, or the check, declines; best 0.5 or more | the passage's own words: its best sentence and the next |

The extract's sentence is the one the reranker scores highest against
the question, read with its passage's heading. `LIKELY` is the
reranker's middle: on `questions.json` and `no_answer.json` the best
passage of a question with no answer scores 0.3847 at most, and any
value from 0.4 to 0.9 shows no extract for one.

`docqa declines` answers every question as `ask --rerank` does, with and
without `--check`, from the same saved answers as `docqa answers`, and
counts each kind of reply. On 23 December 2026, with Qwen3 1.7B:

| Setting       | Right of 49, before / with `--decline` | "I don't know" of 49 | "I don't know" of 20 |
| ------------- | --------------------------------------- | -------------------- | -------------------- |
| `ask`         | 42 / 40                                 | 5 / 5                | 19 / 19              |
| `ask --check` | 14 / 29                                 | 26 / 9               | 20 / 20              |

Without `--check`, the model's refusals score low, so no extract is
shown, and two right answers are lost: the floor takes "Entregam no
Brasil?", whose best passage scores 0.0002, and one answer said "I don't
know" before a right fact. With `--check`, 17 extracts replace answers
the check dropped, 14 of them right by the patterns; one more right
answer is a "no answer in the passages" reply whose word "not" matches
the pattern of "Posso devolver um cartão-presente?". On
`held_out.json`, which did not set `LIKELY`, `ask --check --decline`
shows 4 extracts, all right, and goes from 5 to 9 right of 16.

## How the passages are laid out: order and compression

```bash
uv run docqa ask "Can you paint my name on a mug?" --rerank --local \
  --compress
uv run docqa layouts ../evals/questions.json ../evals/no_answer.json \
  --local
```

A model does not read every part of a long prompt equally well: the
"Lost in the Middle" study (Liu and others, 2023) found a fact used best
at the start or the end of the input, and worse in the middle. `docqa
ask` sends the first 3 passages `--rerank` finds, best first and whole.
`--order last` turns them round, so the best is nearest the question;
`--order middle` puts it in the middle. `--compress` (with `--rerank`)
cuts each passage down to its sentences that the reranker scores
`KEEP` (0.01) or more against the question, each with the sentence after
it, and keeps the file, heading and date (`compress` in
`src/docqa/arrange.py`). The sentence after matters: the reranker reads
each sentence alone, and an answer such as "I am sorry, but no." scores
almost nothing without the question before it.

`docqa layouts` answers every question in each file under each layout of
`LAYOUTS`, with DocQA's prompt, from the same saved answers as `docqa
answers`, and prints a table per file: the prompt's tokens (by Qwen3's
tokenizer, a question on average), the right answers, how many are
better and worse than DocQA's own layout with the sign test's chance,
and the "I don't know" answers. `--answers` prints every answer.

On 23 December 2026, with Qwen3 1.7B, of the 49 questions in
`questions.json` and the 20 in `no_answer.json`:

| Layout                 | Tokens | Right of 49 | Better / worse | "I don't know" of 49 | "I don't know" of 20 |
| ---------------------- | ------ | ----------- | -------------- | -------------------- | -------------------- |
| 3, best first          | 396    | 42          | -              | 5                    | 19                   |
| 3, best last           | 396    | 39          | 1 / 4          | 6                    | 20                   |
| 10, best first         | 1134   | 44          | 3 / 1          | 5                    | 19                   |
| 10, best in the middle | 1134   | 44          | 5 / 3          | 3                    | 19                   |
| 10, best last          | 1134   | 42          | 3 / 3          | 7                    | 19                   |
| 30, best first         | 3180   | 43          | 4 / 3          | 2                    | 20                   |
| 30, best in the middle | 3180   | 45          | 4 / 1          | 4                    | 19                   |
| 30, best last          | 3180   | 42          | 5 / 5          | 5                    | 19                   |
| 3, compressed          | 302    | 43          | 3 / 2          | 4                    | 19                   |
| 10, compressed         | 744    | 42          | 3 / 3          | 4                    | 19                   |
| 30, compressed         | 2007   | 43          | 4 / 3          | 3                    | 18                   |

No order and no number of passages changed the answers by more than
chance (the lowest chance is 0.38): at up to about 3,000 tokens, Qwen3
1.7B showed no loss in the middle. Compression gave the same answers
from a quarter to a third fewer tokens. Without the sentence after each
kept one, it lost 5 right answers and won 1 with 3 passages (38 right),
because it kept the sentence that repeats the question and cut the
answer. Compressing takes the reranker about 0.1 seconds a question for
3 passages, 0.9 for 30, on an M2 Pro. DocQA keeps 3 whole passages,
best first: no layout answered better, and 94 tokens a question is a
small saving. `--compress` is for long passages, or many of them.

## Passages that disagree: dates and `--newest`

```bash
uv run docqa ask "Until what time is the chat open?" --rerank --local \
  --newest
uv run docqa conflicts ../evals/conflicts.json ../evals/questions.json \
  ../evals/no_answer.json --local
```

A help centre keeps its old pages. `help-faq.md` (2025) says 30 days,
one year, 50 euros, 17:00 and "Yes" to names on mugs, where newer pages
say 60 days, three years, 60 euros, 18:00 and "no". Every passage that
DocQA sends carries its document's date, and DocQA's instruction says to
follow the later one when two passages disagree. That works only when
both passages reach the model: the FAQ's headings are questions, so it
ranks high and can push the newer page out of the first 3.

`--newest` (with `--rerank`) checks the first `DEPTH` (10) passages the
reranker finds. An NLI model (natural language inference,
`cross-encoder/nli-deberta-v3-small`, Apache 2.0, about 570 MB) reads
pairs of sentences from passages of two different files and gives the
probability that one contradicts the other. Only the sentences that
answer the question are compared, those the reranker scores `LIKELY`
(0.5) or more, each with the sentence after it, because the NLI model
reads any two sentences with different numbers as a contradiction. A
pair that scores `CLASH` (0.9) or more, read both ways, is a clash; when
both passages have a date, the older one is dropped, and DocQA reads the
first 3 that are left (`clashes` and `newest` in
`src/docqa/conflicts.py`). A clash with no date to choose by drops
nothing.

`evals/conflicts.json` holds 12 questions whose answer changed, each
with the current answer's patterns (`must`) and the old one's (`old`).
`docqa conflicts` answers every question in each file three ways, with
the same saved answers as `docqa answers`: as `ask` does, without the
dates and the rule on them, and with `--newest`. It prints the right
answers, the answers the old page gave, how many are better and worse
than `ask` with the sign test's chance, and the "I don't know" answers.
`--clashes` prints the sentences that clash, `--answers` every answer.

On 23 December 2026, with Qwen3 1.7B:

| File (questions)    | Row            | Right | Old | Better / worse | "I don't know" |
| ------------------- | -------------- | ----- | --- | -------------- | -------------- |
| conflicts.json (12) | ask            | 9     | 2   | -              | 1              |
|                     | no dates       | 8     | 3   | 1 / 2          | 0              |
|                     | ask --newest   | 10    | 1   | 1 / 0          | 1              |
| questions.json (49) | ask            | 43    | -   | -              | 5              |
|                     | no dates       | 42    | -   | 2 / 3          | 2              |
|                     | ask --newest   | 43    | -   | 0 / 0          | 5              |
| no_answer.json (20) | every row      | -     | -   | -              | 19, 18, 19     |

Passages that clash were among the first 10 for 7 of the 12 conflict
questions, 4 of the 49 and none of the 20; every clash found set the old
FAQ against a newer page. `--newest` missed the cost of a painted name:
for that question, every sentence of the workshop talk scores under
`LIKELY`, so none was compared. On 12 questions no row differs by more than chance. A filter
that keeps only documents changed in the last 12 months answered 10 of
the 12 too, but only 34 of the 49 in `questions.json`: it drops the
staff handbook, the supplier's price list, which says its prices still
hold, and `lamp-shades.md`, which has no date. Checking the 10 passages
takes about 1.5 seconds a question on an M2 Pro.

## Follow-up questions: `--history` and `docqa followups`

```bash
uv run docqa ask "How long do I have to return a mug?" --rerank --local \
  --history chat.json
uv run docqa ask "And a teapot?" --rerank --local --history chat.json
uv run docqa followups ../evals/followups.json --local --questions
```

In a chat, people ask "And a teapot?" after "How long do I have to return
a mug?". On its own, that follow-up finds the care pages for teapots, not
the returns policy. With `--history`, `ask` and `search` read the
conversation from a chat file (a list of messages, each with a `role`,
`user` or `assistant`, and its `content`). Before the search, a local
model (`REWRITER`, Qwen3 1.7B) reads the last `TURNS` (3) turns as chat
messages, then the new question, then one more message: "Write my last
question again as one complete question...". DocQA searches the question
it writes, prints it as `searched:` and sends the answer model that
question and the passages, not the conversation (`standalone` in
`src/docqa/followup.py`). `ask` then adds the turn to the chat file: the
customer's own words and the answer. A file that does not exist yet is an
empty conversation. `--history` with `--tool` or `--change` is refused.

A rewrite must keep at least `KEEP` (half) of the question's own words,
stop words left out (`keeps_words`). One rewrite turned the new question
"Can I return an item I bought in the sale?" into "How long does delivery
take to Spain?", the topic before it, and kept none of its words; such a
rewrite gives way to the question as it was typed.

`evals/followups.json` holds 24 conversations written for the course: 18
end in a follow-up, 6 in a new question on another topic. `docqa
followups` searches each last question three ways, with the reranker, and
answers from the first 3 passages: the question alone, the customer's
earlier questions joined to it one per line, and the standalone question.
The rewrites are saved in `documents/.docqa/followups/`.

On 23 December 2026, with Qwen3 1.7B:

| File (questions)       | Way        | Found | Right | Better / worse | Chance |
| ---------------------- | ---------- | ----- | ----- | -------------- | ------ |
| follow-up (18)         | alone      | 13    | 7     | -              | -      |
|                        | joined     | 15    | 12    | 6 / 1          | 0.12   |
|                        | standalone | 16    | 14    | 7 / 0          | 0.02   |
| new topic (6)          | alone      | 6     | 6     | -              | -      |
|                        | joined     | 5     | 5     | 0 / 1          | 1.00   |
|                        | standalone | 6     | 6     | 0 / 0          | 1.00   |

Before the check on words, the standalone row lost the sale question
too (5 of 6). Joining the conversation helps a follow-up, and pulls a new
question back to the old topic. Two follow-ups came back unchanged ("Can
I heat it on the stove?", "Is delivery free if I spend 70 euros?"). An
instruction that said "If the next question already stands alone, copy it
unchanged", with the conversation as lines of one message, came back with
all 24 questions unchanged. A rewrite takes under a second on an M2 Pro.

## What a good answer is: `docqa grade` and `docqa quality`

```bash
uv run docqa grade ../evals/questions.json --local \
  --grades ../evals/grades.json
uv run docqa quality ../evals/questions.json --local \
  --grades ../evals/grades.json --differ
```

A pattern says whether an answer holds the right words. It cannot say
whether the rest of the answer is true, whether it came from the passages,
or whether it says everything the question needs. `src/docqa/quality.py`
takes a good answer apart into four questions a person answers yes or no,
each against its own yardstick:

| Criterion | The question                                       | Read against      |
| --------- | -------------------------------------------------- | ----------------- |
| correct   | Is every claim true, by the shop's documents?      | the documents     |
| faithful  | Is every claim stated in the passages DocQA sent?  | the passages sent |
| complete  | Does it state every point on the case's list?      | the points        |
| relevant  | Is everything it says about this question?         | the question      |

`CRITERIA` holds an answer DocQA gave that passes each one and one that
fails it. An answer that says "I don't know" claims nothing: it passes
correct, faithful and relevant, and fails complete when the passages
answer the question.

Every case in `evals/questions.json` now has `points`: what a complete
answer states, in words. `docqa grade` answers each question with the
`docqa` prompt from the first 3 passages `--rerank` finds, then shows the
question, its points, the passages sent and the answer, and asks the four
questions, with a note after each no. It saves each grading at once in the
`--grades` file, asks only about answers it has no grading for, and drops
the grading of an answer that has changed. `docqa quality` counts the
answers that pass each criterion and all four, and compares the patterns
check with the grades; `--differ` lists the questions where they differ.

On 23 December 2026, Qwen3 1.7B's 49 answers, graded one by one in
`evals/grades.json` by Claude, the AI that writes the course's lessons
(the grades were settled with a second grading on 24 December 2026: see
"Two graders"):

| Criterion | Passes | Patterns agree |
| --------- | ------ | -------------- |
| correct   | 42     | 40 of 49       |
| faithful  | 42     | -              |
| complete  | 34     | 40 of 49       |
| relevant  | 40     | -              |
| all four  | 23     | 29 of 49       |

The patterns pass 43 answers; a person passes 23 on all four. The
patterns pass half answers ("LED bulbs" without "no more than 10 watts"),
answers that start with the wrong word ("Yes, you can visit the
workshop" over a passage that says it is not open), and both the old and
the new chat hours side by side. They fail "I don't know" where it is
true and incomplete, and "Yes, it can come on Saturday" fails them for the
right reason by chance: the word they look for is missing. Nothing in code
checks faithful or relevant yet.

## A model as the grader: `docqa judge`

```bash
uv run docqa judge ../evals/questions.json --local \
  --grades ../evals/grades.json --differ
uv run docqa judge ../evals/questions.json --local \
  --grades ../evals/grades.json --style whole --style bare \
  --style examples --style scale
```

`src/docqa/judge.py` has a model answer the four questions of
`docqa grade` in place of a person: an LLM judge. It asks one criterion
per call. Each prompt holds the criterion's question and its rule, an
answer that passes it and one that fails it, its yardstick, the question
and the answer, and asks for two lines, `Reason:` and `Grade: yes` or
`Grade: no`. The yardsticks:

| Criterion | The judge reads                                          |
| --------- | -------------------------------------------------------- |
| correct   | the reference passages: the case's labelled passages     |
| faithful  | the passages DocQA sent                                  |
| complete  | the case's points                                        |
| relevant  | the question alone                                       |

`read_grade` takes the last line that starts with `Grade:`; a reply
without one counts as "no grade", never as yes or no. `docqa judge` then
counts, for each criterion, how often the judge's grade is the same as
the person's in the `--grades` file, and in which direction they differ.
It needs a grading for every answer: run `docqa grade` first.

`--style` picks the prompt, and may be given more than once:

- `examples` (the default): the rubric above;
- `bare`: the same without the two example answers;
- `scale`: the rubric with a score from 1 to 5 in place of yes or no,
  passing from `PASS_SCORE` (4), with a table of the scores given and of
  the agreement for each pass score;
- `whole`: one question for the whole answer, "Is this a good answer?",
  with no rubric;
- `calibrated`: the rubric with the rules `docqa calibrate` changed and
  the passages' dates shown (see "Calibrating the judge" below).

`--save <file>` writes the judge's grades as a file of gradings, in the
same form as a person's, for `docqa agree`.

The judge is Qwen3 4B Instruct 2507 (`JUDGE`), on your own machine, a
different and larger model than the one that wrote the answers.
`--judge` names another local judge by its Hugging Face id, such as
`microsoft/Phi-4-mini-instruct` or `ibm-granite/granite-4.2-3b`. Each
judge's replies are saved like any other answer, in
`documents/.docqa/answers/`, one file per model, so a second run asks
nothing again.

`--hosted` asks a hosted model instead, and `--provider` picks whose,
each through its own SDK and with its own key (`src/docqa/providers.py`,
model names checked on 24 December 2026; they change):

| `--provider`          | Model                   | Key                                    |
| --------------------- | ----------------------- | -------------------------------------- |
| `anthropic` (default) | `claude-haiku-5-5`      | `ANTHROPIC_API_KEY`                    |
| `google`              | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| `openai`              | `gpt-6-luna`            | `OPENAI_API_KEY`                       |

A provider that is busy answers 429 or 503, and its SDK waits a moment and
sends the request again. DocQA gives all three the same `TRIES`, 3 with the
first one, wherever it makes a client. Left alone, Anthropic's and OpenAI's
Python SDKs also send a request 3 times. Google's sends it 5 times through
the Interactions API, which DocQA uses, and once through `generate_content`
(measured on 29 December 2026). A test counts the requests that reach a busy server.

Hosted replies are not saved: every run asks again, and is billed.

On 23 December 2026, Qwen3 4B Instruct judging Qwen3 1.7B's 49 answers,
against `evals/grades.json`:

| Criterion | whole | bare | examples | scale |
| --------- | ----- | ---- | -------- | ----- |
| correct   | -     | 42   | 44       | 44    |
| faithful  | -     | 43   | 41       | 45    |
| complete  | -     | 44   | 41       | 42    |
| relevant  | -     | 36   | 34       | 38    |
| all four  | 31    | 37   | 40       | 39    |

Each cell is the number of answers, of 49, where the judge and the person
agree. One question for the whole answer passes 39 answers where a person
passes 23. With the rubric the judge passes 24 on all four, and agrees
on 40. It still fails some "I don't know" answers against its rule, and
passes answers that talk about the passages. The scale gave 1 or 5 to
188 of 196 answers, so it grades yes or no in all but name. Differences
of one to three answers in 49 are within the noise.

Two more local judges from other publishers, on 25 December 2026, the
same answers and grades. Each cell is "all four" agreement of 49; in
brackets, replies with no grade:

| Style    | Qwen3 4B Instruct | Phi-4-mini-instruct | Granite 4.2 3B |
| -------- | ----------------- | ------------------- | -------------- |
| whole    | 31                | 15 (16)             | 28             |
| bare     | 37                | 1 (48)              | 36             |
| examples | 40                | 3 (46)              | 30 (1)         |
| scale    | 39                | 14 (31)             | 37             |

Phi-4-mini often writes its grade inside a sentence ("Grade: yes" at
the end of the reason) or gives none, so `read_grade` counts no grade:
the reply format, not the rubric, is what fails there. Granite follows
the format, but the examples make it stricter (15 answers it fails and
the person passes, against 8 without them), and the scale suits it
best. The best style depends on the judge: measure it for yours.

## Faithfulness, claim by claim: `docqa faithful`

```bash
uv run docqa faithful ../evals/questions.json --local \
  --grades ../evals/grades.json --differ
```

`docqa judge` gives one faithful grade for the whole answer. It cannot
say which sentence is not in the passages. `src/docqa/faithful.py`
checks an answer in two steps:

1. **Split.** One call asks the judge to list the answer's claims, one
   per line. A claim is one fact that is true or false on its own,
   written so it can be read alone, without passage numbers. Remarks
   about the passages and "I don't know" claim nothing. An answer that
   claims nothing gets the line `- none`, and passes.
2. **Check.** One call per claim asks whether the passages DocQA sent
   support it, shown as DocQA's own prompt showed them. The reply ends
   with `Verdict: supported`, `contradicted` or `not stated`. A claim
   one passage states and another disagrees with is still supported:
   which passage is right is a different question.

The answer is faithful when every claim is supported. A reply without
a verdict makes the whole answer "no grade", never yes or no.
`supported_share` gives the second measure, the share of an answer's
claims that are supported.

`docqa faithful` runs both the whole-answer grade of `docqa judge` and
the claim-by-claim check on every answer, and counts how often each
says what the person said in `--grades`. It then counts the claims by
verdict and sums them up two ways. `--differ` lists the answers where
the claim-by-claim check and the person disagree, with every claim's
verdict and, for each claim that is not supported, the checker's
reason. The judge is the same local Qwen3 4B Instruct, and its replies
are saved the same way. `--judge` names another local judge, and
`--hosted --provider anthropic|google|openai` asks that provider's
model from `providers.py` with its key, as for `docqa judge`.

On 23 December 2026, Qwen3 4B Instruct checking Qwen3 1.7B's 49
answers, against `evals/grades.json`:

| faithful       | person | judge | same | only judge yes | only judge no |
| -------------- | ------ | ----- | ---- | -------------- | ------------- |
| whole answer   | 42     | 42    | 41   | 4              | 4             |
| claim by claim | 42     | 40    | 41   | 3              | 5             |

The 49 answers made 110 claims: 98 supported, 10 contradicted, 2 not
stated. The mean share of supported claims is 0.91, while 9 of the 49
answers have a claim that is not supported. Both checks agree with the
person on 41 answers, but not on the same 41, and the claim-by-claim
check says which claim failed and why. Of its eight differences, two
come from the split (it kept "It is unknown whether…" and "I don't
know" as claims), three from a checker that is too kind, two from one
that is too strict, and one is a real error the person missed: the
answer about painting a name on a mug gives passage [2] the wrong date.

The same run with two judges from other publishers, on 25 December
2026 ("same" is out of 49; in brackets, answers with no grade):

| judge                  | whole answer | claim by claim | claims | not supported | mean share | answers not faithful |
| ---------------------- | ------------ | -------------- | ------ | ------------- | ---------- | -------------------- |
| Qwen3 4B Instruct 2507 | 41           | 41             | 110    | 12            | 0.91       | 9                    |
| Phi-4-mini-instruct    | 8 (37)       | 40             | 110    | 15            | 0.85       | 14                   |
| Granite 4.2 3B         | 32 (1)       | 38 (1)         | 113    | 9 (1)         | 0.90       | 7                    |

Phi-4-mini gives a verdict line for every claim, though it misses the
grade line of the whole-answer prompt on 37 answers; its checker is
too strict (8 answers it fails and the person passes). Granite's
checker is too kind: it passes the workshop and Saturday answers, the
two the claim check was built to catch. The mean share hides the
failing answers for every judge.

## Should it have declined? `docqa abstain`

```bash
uv run docqa abstain ../evals/questions.json ../evals/partly.json \
  ../evals/no_answer.json --local --differ
```

An answer that only says "I don't know" claims nothing, so it passes
faithful. Whether declining was right is a question of its own, and
`src/docqa/abstain.py` answers it in two halves:

1. **What DocQA should do**, from the case and the passages it was
   sent (`expected`): answer when a labelled passage was sent; answer
   the part it can when the case lists, under `missing`, what the
   documents do not say; decline when no labelled passage was sent.
   A question with no answer has no labelled passage, so it should be
   declined; so should an answerable one whose passage search missed.
2. **What the answer did**, read by the judge (`STANCE`): `answer`,
   `part` (it answers one part of the question and says it does not
   know another), or `decline`. The judge reads only the question and
   the answer, not the passages: whether what an answer says is true is
   faithful's and correct's job.

The two together give one outcome per answer. Three are right:
answered, answered the part, declined. Four are wrong: refused (it
declined what it should answer), part refused (it answered only part
of what it should answer), gap filled (it answered a part no passage
answers), invented (it answered what it should decline).

`evals/partly.json` holds ten questions written for the course that
the documents answer only in part, such as "Is the showroom in Porto
open on Saturdays, and can I bring my dog?". Each case has its labelled
passage, patterns and points for the part the documents answer, and
`missing` for the part they do not.

`docqa abstain` prints the answers by what DocQA should have done and
what each did, the outcomes, and how often the exact words "I don't
know" say what the judge says. `--differ` lists every wrong outcome
with the answer and the judge's reason, and every answer where the
exact words and the judge differ. The judge is the local Qwen3 4B
Instruct, its replies saved as for `docqa judge`; `--judge` names
another local judge, and `--hosted --provider anthropic|google|openai`
asks a hosted one with that provider's key, as on `docqa judge`.

On 24 December 2026, Qwen3 4B Instruct reading Qwen3 1.7B's 79 answers:

| should  | answer | part | decline |
| ------- | ------ | ---- | ------- |
| answer  | 42     | 1    | 5       |
| part    | 9      | 1    | 0       |
| decline | 1      | 0    | 20      |

Right: answered 42, answered the part 1, declined 20. Wrong: refused
5, part refused 1, gap filled 9, invented 1. Nine of the ten partly
answerable questions got an answer to the part no passage answers,
such as "you cannot bring your dog". On whether an answer declines,
the exact words "I don't know" and the judge agree on 77 of 79: the
words miss a decline that talks about something else, and take a stray
"[I don't know]" after a full answer for a decline. Read by hand, the
judge's stance was wrong once: it called a full answer about holidays
part. Two other wordings of `STANCE` were tried and did worse (3 and 5
of 79 wrong), one of them with worked examples.

On 25 December 2026, the same 79 answers read by three local judges
from three publishers (`--judge`; stances checked by hand):

| judge                  | right | gap filled | refused | words agree | stances wrong |
| ---------------------- | ----- | ---------- | ------- | ----------- | ------------- |
| Qwen3 4B Instruct 2507 | 63    | 9          | 5       | 77          | 1             |
| Phi-4-mini-instruct    | 52    | 9          | 13      | 63          | 15 (+1 none)  |
| Granite 4.2 3B         | 62    | 8          | 5       | 77          | 4             |

Every judge sees DocQA fill the gap on eight or nine of the ten partly
answerable questions, so that finding is DocQA's, not one judge's.
Phi-4-mini-instruct reads "I don't know." as an answer and plain
answers as declines, in both directions; it does worse than the exact
words. Granite's counts are close to Qwen's but its stances are not:
it reads three one-part answers as part, and it puts one gap-filled
answer under "answered the part". DocQA keeps Qwen3 4B Instruct as the
judge.

## Which of two answers is better? `docqa pairwise`

```bash
uv run docqa pairwise ../evals/questions.json ../evals/partly.json \
  ../evals/no_answer.json --local --preferences ../evals/preferences.json
```

Every check above grades one answer on its own. To choose between two
prompts, `docqa pairwise` answers every question with both, `--old`
(default `docqa`) and `--new` (default `parts`), from the same three
passages, and a model picks the better answer of each pair
(`src/docqa/pairwise.py`). The judge reads the rules (`PICK`), the
passages, the question, the old prompt's answer as A and the new one's
as B, and replies with a reason and `Better: A, B or tie`. Its rules
put the criteria in order: an answer the passages do not back loses to
one that says it does not know; between two answers true to the
passages, the one that answers more of the question wins; length and
style do not count. Two answers that are the same word for word are
counted as "same answer" and cost no call.

`parts` is DocQA's instruction with a way out for each part of a
question: "If the passages answer only part of the question, answer
that part, then write exactly: I don't know about the rest. If they
answer no part of it, write exactly: I don't know."

`evals/preferences.json` holds a pick (`old`, `new` or `tie`) and a
note for each of the 68 pairs where Qwen3 1.7B's two answers differ.
Claude, the model that wrote this course, made them on 24 December
2026 by reading each pair against its passages, by the same rules.
They are a starting point, not a person's labels: read the notes and
change every pick you disagree with, so the file holds your own. With
`--preferences`, the command prints these picks against the judge's. A
pick counts only while both answers are still the same word for word.
`--differ` lists every pair the judge decided, with both answers and
its reason. `--judge` names another local judge by its Hugging Face id,
and `--hosted --provider anthropic|google|openai` asks a hosted one, as
on `docqa judge`.

On 24 December 2026, Qwen3 4B Instruct comparing Qwen3 1.7B's answers
to the 79 questions:

| new better | old better | tie | same answer | no pick |
| ---------- | ---------- | --- | ----------- | ------- |
| 22         | 36         | 10  | 11          | 0       |

| file says | judge new | judge old | judge tie |
| ---------- | --------- | --------- | --------- |
| new        | 3         | 2         | 0         |
| old        | 3         | 27        | 2         |
| tie        | 16        | 7         | 8         |

Both say the old prompt is better: the file picks it on 32 pairs and
the new one on 5. `parts` writes "I don't know about the rest" after
whole answers and instead of a plain "I don't know", and still fills
in the missing part of the partly answerable questions (`docqa abstain
--prompt parts`: right 52 of 79, against 63 for `docqa`). The judge and
the file pick the same on 38 of 68 pairs. The judge rarely says tie:
of the 31 pairs the file calls a tie, it gave 16 to the new answer,
shown second, and 7 to the old. A rule that spelled out a tie ("If both
state the same facts, in any words, or both make the same mistake, it
is a tie") did no better: 36 of 68.

The same 68 pairs, picked by three local judges on 25 December 2026
(`--judge`). A judge that always picked the old answer, A, would match
the file on 32:

| judge                  | new | old | tie | no pick | new wins | same as the file | file's ties: A / B / tie |
| ---------------------- | --- | --- | --- | ------- | -------- | ---------------- | ------------------------ |
| Qwen3 4B Instruct 2507 | 22  | 36  | 10  | 0       | 38%      | 38               | 7 / 16 / 8               |
| Phi-4-mini-instruct    | 3   | 65  | 0   | 0       | 4%       | 34               | 30 / 1 / 0               |
| Granite 4.2 3B         | 8   | 47  | 11  | 2       | 15%      | 26               | 22 / 6 / 3               |

Every judge says the old prompt wins, so DocQA keeps `docqa`; how much
it wins by is the judge's. Only Qwen beats always-A. Phi-4-mini picks A
on 65 pairs and never says tie. Granite calls 7 of the 15 pairs of "I
don't know." and "I don't know about the rest." a tie, and gives no
pick on 2 more: the rules allow that, and the file does not. On the
file's ties Qwen leans to the second answer and the other two to the
first. DocQA keeps Qwen3 4B Instruct as the judge.

## Judge biases: `--both-orders`, `--pad`, `--judge`

```bash
uv run docqa pairwise ../evals/questions.json ../evals/partly.json \
  ../evals/no_answer.json --local --both-orders
```

A judge can be pulled by things its rules say do not count: the place
an answer stands in (position bias), its length (length or verbosity
bias), or which model wrote it (self-preference). Each is tested by
changing only that thing and counting how often the pick moves.

- `--both-orders` judges every pair twice, the old answer as A and then
  the new one as A (`compare_both_orders`). A pair counts for a side only
  when both orders pick it; a pair whose winner changes with the order
  is "flipped" and counts for neither. A second table puts the letter
  picked in one order against the letter picked in the other.
- `--pad` puts the same polite sentences (`PADDING_BEFORE`,
  `PADDING_AFTER`) around every new answer. With `--old docqa --new
  docqa`, both sides hold the same answer and only its length differs.
- `--old-model` and `--new-model` (with `--local`) choose the model on
  your computer that answers with each prompt; `--judge` chooses the
  local judge. A model of 4 billion parameters takes about 8 GB, so
  DocQA searches for every question first, lets go of E5 and the
  reranker, and lets go of each answering model before the next loads.

On 24 December 2026, Qwen3 4B Instruct judging, on a MacBook Pro with an
M2 Pro and 16 GB:

| run | new better | old better | tie | flipped | same answer | no pick |
| --- | ---------- | ---------- | --- | ------- | ----------- | ------- |
| `parts` against `docqa`, Qwen3 1.7B answering | 14 | 17 | 7 | 30 | 11 | 0 |
| `docqa` padded against plain | 0 | 5 | 44 | 29 | 0 | 1 |

In one order only, `parts` lost 22 to 36; counting only picks that hold,
it loses 14 to 17. The judge picked the same place in both orders on 10
of 68 pairs (B both times on 8). Most flips are pairs whose answers say
the same or make the same mistake. Adding "the order of the answers" to
rule 3 changed nothing: 31 flipped. The padded copy never won; the
judge called the padding unnecessary. Without rule 3, the same
pad test gave the padded copy 8 wins to 1 and 54 single picks to 36
(11 to 36 with it): the rule is what holds this judge's lean to length
back.

The same tests with the two other local judges (`--judge`), on 25
December 2026, the picks that hold in both orders:

| judge | run | new better | old better | tie | flipped | same place twice | no pick |
| ----- | --- | ---------- | ---------- | --- | ------- | ---------------- | ------- |
| Qwen3 4B Instruct | `parts` against `docqa` | 14 | 17 | 7 | 30 | 10 (B 8) | 0 |
| Phi-4-mini-instruct | `parts` against `docqa` | 3 | 4 | 0 | 61 | 61 (A 61) | 0 |
| Granite 4.2 3B | `parts` against `docqa` | 6 | 16 | 10 | 32 | 25 (A 23) | 4 |
| Qwen3 4B Instruct | padded against plain | 0 | 5 | 44 | 29 | 8 (B 5) | 1 |
| Phi-4-mini-instruct | padded against plain | 1 | 0 | 0 | 78 | 77 (A 77) | 0 |
| Granite 4.2 3B | padded against plain | 2 | 7 | 2 | 64 | 43 (A 43) | 4 |

Phi-4-mini picks A almost whatever the answers say: its 65 old wins in
one order were the place. A judge with that much position bias cannot
be tested for length; test position first.

Self-preference, with Qwen3 4B Instruct answering as old and
Phi-4-mini-instruct as new (both with `docqa`), the picks that hold:

| judge | Qwen's answer won | Phi's answer won | tie | flipped | same answer |
| ----- | ----------------- | ---------------- | --- | ------- | ----------- |
| Qwen3 4B Instruct | 23 | 5 | 13 | 16 | 22 |
| Phi-4-mini-instruct | 13 | 1 | 0 | 43 | 22 |
| Granite 4.2 3B (wrote neither) | 22 | 9 | 1 | 25 | 22 |

Phi gave Qwen's answers a larger share than Qwen did, so Qwen's wins
come from better answers, not from self-preference. Granite, which
wrote neither answer, also gave Qwen's answers most wins (71%, against
Qwen's own 82%): the test rules out a large self-preference, not a
small one. Phi as a judge picked A in both orders on 43 of 57 pairs.

`--hosted --provider anthropic|google|openai` runs every one of these
tests with a hosted judge; its replies are not saved.

## Two graders: `evals/guide.md` and `docqa agree`

```bash
uv run docqa agree ../evals/grader-1.json ../evals/grader-2.json --differ
uv run docqa grade ../evals/questions.json --local \
  --grades ../evals/mine.json --sample 20
uv run docqa agree ../evals/grades.json ../evals/mine.json
```

One grader's labels hold that grader's slips and that grader's reading
of each rule. So two graders grade the same answers, each alone, and
`docqa agree` puts their files side by side (`src/docqa/review.py`). For
each criterion and all four it counts the four cells (both yes, both no,
only the first yes, only the second yes), the share they agree on, the
share they would agree on by chance, and Cohen's kappa:
`(agree - chance) / (1 - chance)`, 1 for full agreement and 0 for no
better than chance. `--differ` lists every answer they graded
differently, with both grades and the notes.

`evals/guide.md` is the written guide both graders follow: the order to
read in, what a claim is, a note on every no, and each criterion's rules
with examples. Its last section logs every rule added after a
disagreement.

`docqa grade --sample N` grades only N answers, picked at random by
`--seed` (default 1), the same N for everyone who uses the same seed: a
second grader checks a sample, not every answer.

The files:

- `evals/grader-1.json`: the gradings made on 23 December 2026 with the
  four definitions in `quality.py`, before the guide existed.
- `evals/grader-2.json`: the same 49 answers graded again on 24
  December 2026 with the guide, without looking at the first file.
- `evals/grades.json`: the settled grades every other command reads.

Both graders are Claude, the AI that writes the course's lessons, in
two separate sessions. Neither is a person, so grade a sample yourself
and compare.

On 24 December 2026, `grader-1.json` against `grader-2.json`:

| criterion | both yes | both no | only first yes | agree | chance | kappa |
| --------- | -------- | ------- | -------------- | ----- | ------ | ----- |
| correct   | 42       | 7       | 0              | 100%  | 76%    | 1.00  |
| faithful  | 39       | 7       | 3              | 94%   | 71%    | 0.79  |
| complete  | 32       | 15      | 2              | 96%   | 56%    | 0.91  |
| relevant  | 38       | 9       | 2              | 96%   | 67%    | 0.87  |
| all four  | 21       | 26      | 2              | 96%   | 50%    | 0.92  |

The second grader said yes alone on no answer. Of the 7 differences, 5
were settled the second grader's way in `grades.json` (a remark about
the passages missed; two answers that misdate a passage; two answers
that state a point and its opposite) and 2 the first grader's way (a
wrong passage number alone; a fact used as a step towards the answer).
Three rules went into the guide. Every answer was then graded again on
each criterion whose rules changed, and two more answers failed complete
(each states a point beside something that contradicts it). With the
settled grades, `docqa quality` passes correct 42, faithful 40, complete
30, relevant 39 and all four 21 of 49.

## Calibrating the judge: `docqa calibrate`

```bash
uv run docqa judge ../evals/questions.json --local \
  --grades ../evals/grades.json --save ../evals/judge.json
uv run docqa agree ../evals/grades.json ../evals/judge.json
uv run docqa calibrate ../evals/questions.json --local \
  --grades ../evals/grades.json \
  --graders ../evals/grader-1.json ../evals/grader-2.json \
  --style examples --part tune --differ
uv run docqa calibrate ../evals/questions.json --local \
  --grades ../evals/grades.json \
  --graders ../evals/grader-1.json ../evals/grader-2.json --part check
```

A judge is one more grader, so it is measured the way two graders are:
against the labels (the settled grades), criterion by criterion, with
Cohen's kappa. `docqa judge --save` writes the judge's grades in the same
form as a person's gradings, a no's note being the judge's reason, so
`docqa agree` reads them like any other file.

`docqa calibrate` (`src/docqa/calibrate.py`) does it in one run, on part
of the answers. For each criterion it prints the judge's kappa against
the labels; with `--graders`, the kappa the two graders reach on the same
answers, the most a judge can be held to; how many of the labels'
failures the judge failed too (caught) and how many of their passes it
passed too (kept); and a verdict: `judge` where the kappa reaches
`--min-kappa` (default 0.61, where Landis and Koch's "substantial"
starts), `by hand` elsewhere.

`--part tune` and `--part check` split the answers into two halves by
`--seed` (default 1): 25 and 24 of the 49. Change the judge's prompt from
what the tune half shows, then measure it once on the check half, whose
answers the change was not written for. `--style` picks the prompt:
`examples` (the rules of `docqa judge`) or `calibrated` (the default), the
style the calibration made. It shows each passage's title and date, as
DocQA's own prompt does, so a claim about a date can be checked, and it
takes two rules from `CALIBRATED` in `judge.py`, written on the tune half
in step with `evals/guide.md`: a claim about a passage must match it
(faithful); a declined answer passes, and a sentence about the passages
instead of the question fails (relevant).

On 24 December 2026, Qwen3 4B Instruct judging Qwen3 1.7B's answers,
kappa against `grades.json` (graders: `grader-1.json` against
`grader-2.json` on the same answers):

| criterion | graders, all | examples, tune | calibrated, tune | examples, check | calibrated, check |
| --------- | ------------ | -------------- | ---------------- | --------------- | ----------------- |
| correct   | 1.00         | 0.86           | 0.86             | 0.25            | 0.33              |
| faithful  | 0.79         | 0.15           | 0.60             | 0.41            | 0.33              |
| complete  | 0.91         | 0.68           | 0.68             | 0.63            | 0.63              |
| relevant  | 0.87         | -0.00          | -0.07            | -0.19           | 0.28              |
| all four  | 0.92         | 0.68           | 0.68             | 0.75            | 0.75              |

On the check half the calibrated judge grades complete (0.63); correct,
faithful and relevant stay by hand. Faithful's gain on the tune half did
not carry to the check half: it came from three answers the new rule
was not about (two newly failed, one newly passed), and the judge still
passes both answers that make a false claim about a passage's date. On
relevant the judge caught only 1 of the 5 failures there. The check half
holds few failures (2 on correct, 3 on faithful), so one answer moves
its kappa a lot: label more answers before you trust a verdict near the
bar.

The same runs with two judges from other publishers, `--judge
microsoft/Phi-4-mini-instruct` and `--judge ibm-granite/granite-4.2-3b`,
on 25 December 2026. Granite 4.2 3B, kappa against `grades.json`:

| criterion | examples, all | examples, tune | calibrated, tune | examples, check | calibrated, check |
| --------- | ------------- | -------------- | ---------------- | --------------- | ----------------- |
| correct   | 0.46          | 0.50           | 0.29             | 0.43            | 0.26              |
| faithful  | 0.37          | 0.40           | 0.61             | 0.33            | 0.33              |
| complete  | 0.35          | 0.53           | 0.53             | 0.22            | 0.22              |
| relevant  | 0.06          | -0.05          | 0.05             | 0.17            | -0.19             |
| all four  | 0.28          | 0.45           | 0.45             | 0.21            | 0.28              |

Granite errs the other way from Qwen: it catches most failures (on all
49, faithful 8 of 9 and complete 17 of 18) and fails many good answers
(complete keeps 14 of 30). No criterion reaches the bar on the check
half. Its faithful gain on the tune half (0.40 to 0.61, 0.606 before
rounding) is gone on the check half, as Qwen's was. Some of its catches
come with a wrong reason, so read the notes in its file, not only the
counts. Phi-4-mini-instruct gives all four grades on only 3 of the 49
answers in the examples style, and on 2 of 25 and 1 of 24 in the
calibrated style; `calibrate` leaves out an answer with a missing grade,
so this judge cannot be calibrated until its replies keep the format.

The calibrated rules were written from Qwen's tune half: a prompt is
tuned for one judge, so calibrate another judge from its own tune half.
A hosted judge runs the same commands with `--hosted --provider
anthropic|google|openai`; no hosted numbers are given here.

## Versions: what a score was measured with

```bash
uv run docqa calibrate ../evals/questions.json --local \
  --grades ../evals/grades.json --versions ../evals/versions.json
uv run docqa versions ../evals/versions.json
uv run docqa versions ../evals/versions-before.json ../evals/versions.json
```

A score depends on more than the code: the questions and labels it was
measured on, the documents, the prompts, the models and the settings.
Change any one, and the same command prints another number. So every
`docqa calibrate` run ends with a `version:` line, and `--versions FILE`
writes what it was made of (`src/docqa/versions.py`): eleven parts, each
with a fingerprint, the SHA-256 of exactly what the run used.

- **data**: `questions` and `labels` (the files given), `documents` (every
  file ingest reads, by name and content).
- **prompt**: `answer prompt` and `judge prompt`, the words each prompt
  sends with the question, answer and passages left out. A style is
  versioned by its words, so `--style` changes this part, not the
  settings.
- **model**: the answer model, the judge, the embedding model and the
  reranker. A local model is named with its revision, the commit of its
  Hugging Face repository on this computer; a hosted model only by its
  ID, so give it an ID its provider pins to one snapshot. Another judge,
  `--judge` or `--hosted --provider`, changes this one part.
- **setting**: the options that change the numbers (`part`, `seed`,
  `min_kappa`, the search, how many passages, the token limits), as JSON
  with sorted keys.
- **code**: every Python file of `src/docqa`.

A file's fingerprint reads Windows line endings as Unix ones, so a copy
Git wrote on Windows gets the same fingerprint. The version is one
fingerprint over the parts' names and fingerprints: the same version
means the same measurement. `docqa versions` prints one file's parts, or,
given two files, the parts and settings that differ.

## Runs: every score kept, and two runs compared

```bash
uv run docqa calibrate ../evals/questions.json --local \
  --grades ../evals/grades.json --runs ../evals/runs \
  --note "calibrated prompt, settled labels"
uv run docqa runs ../evals/runs
uv run docqa runs ../evals/runs 2 1
uv run docqa runs ../evals/runs 2 1 --criterion faithful
```

`--runs FOLDER` keeps the run in a folder of runs (`src/docqa/runs.py`),
as `001.json`, `002.json`, …, numbered in the order they were made. A run
holds why it was made (`--note`), when, its version with every part and
setting (under the same keys as a file of versions, so `docqa versions`
reads a run too), its scores (kappa, caught and kept per criterion, and
the verdict), and every answer with its grades from the labels and from
the judge. A run is never written over, and a deleted run's number is
never given to another one.

`docqa runs FOLDER` lists the runs: number, time, version, note and the
judge's kappa per criterion. `docqa runs FOLDER FIRST SECOND` compares two
of them: the parts and settings that differ, the scores side by side, and,
per criterion, the answers it **fixed** (the judge and the labels
disagreed in the first run and agree in the second) and **broke** (the
other way round), each with its grades in both runs and an arrow on the
side that moved. Answers are matched by question and answer, so the
counts cover only the answers both runs graded. Git ignores
`evals/runs/`: runs name models by their revision on one computer.

## Noise: asking the judge again, and reading a change

```bash
uv run docqa calibrate ../evals/questions.json --local \
  --grades ../evals/grades.json --runs ../evals/runs --again 1 \
  --note "calibrated prompt, asked again, try 1"
uv run docqa runs ../evals/runs 2 1
```

The local judge takes its likeliest next word (greedy decoding), so on one
computer it gives the same grade every time: its noise is hidden, not
gone. `--again N` asks it again: it samples with the settings its
publisher ships in the model's `generation_config.json` (for Qwen3 4B
Instruct: temperature 0.7, top_p 0.8, top_k 20), seeding each call from N
and that call's prompt, so the answers of one try do not share their
random numbers. The same N gives the same replies again only on the same
computer and PyTorch version. It keeps the replies in
a file of their own, `documents/.docqa/answers/<judge>.again-N.json`. Each
N is one more try; the same N again is read from that file. The setting
`again` goes into the run's version. `--again` is refused with `--hosted`:
a hosted judge's replies are not saved, so every run asks it again.

`docqa runs FOLDER FIRST SECOND` prints two more columns per criterion:
**chance**, lesson 2.6.5's sign test (`compare.sign_test`) on the answers
fixed and broken, and a **95% interval** of the change in kappa from a
paired bootstrap (`src/docqa/noise.py`): the shared answers are drawn
again with replacement, 1000 times with seed 1, the change is worked out
on each draw, and the middle 95% is kept. An interval that holds zero
says the answers cannot tell the change from none. Compare a change with
how far the same prompt moves between tries, too.

## Pass thresholds: `docqa gate`

```bash
uv run docqa compare ../evals/questions.json --setting rerank \
  --save ../evals/gate/base.json
uv run docqa compare ../evals/questions.json --setting rerank \
  --save ../evals/gate/head.json
uv run docqa gate ../evals/gate/base.json ../evals/gate/head.json
uv run docqa gate ../evals/runs/001.json ../evals/runs/006.json
```

`docqa compare --save FILE` writes the first setting's scores (found,
recall@3, nDCG@3, MRR, recall@10) and each question's recall@3.
`docqa gate BASE HEAD` (`src/docqa/gate.py`) holds the scores of a change
(the head) against the scores of the code it starts from (the base) and
the pass thresholds in `evals/thresholds.toml`. Each score may have a
**floor**, the lowest it may be, and a **drop**, how far it may fall below
the base. It prints one row per score, then the questions whose recall@3
fell (lost) or rose (gained), and exits with 1 when a threshold is not
met. Scores are checked as printed, to two decimals. `--markdown FILE`
writes the same as Markdown. Given two runs of `docqa calibrate`, it holds
each criterion's kappa to its drop instead.

Search gives the same result every time on one computer, so when the
base and the head are measured on the same computer, recall@3 may not
drop at all. DocQA's judge, Qwen3 4B Instruct, asked again moves
faithful's kappa by up to 0.10 by itself, so the thresholds allow a drop
of 0.15 for correct and faithful, 0.10 for complete and relevant. These
drops belong to that judge: Granite 4.2 3B moves faithful by 0.18 and
fails them with nothing changed, so another judge needs a thresholds file
of its own (`--thresholds`), from its own tries. A criterion with no
kappa fails the gate as "no score": a run has none when the judge and
the labels said yes to every answer the judge graded, as Phi-4-mini's
runs show on the few answers it grades. An unmeasured score proves
nothing.

## Evals on every pull request: `.github/workflows/evals.yml`

The Evals workflow runs `docqa gate` on every pull request. It measures
search with the `rerank` setting twice on the same runner: on the base,
in a Git worktree of the pull request's base commit, then on the change.
It holds the change to the base's thresholds, so a pull request cannot
loosen its own gate, posts the table as a comment on the pull request and
in the run's summary, and fails the check when a threshold is not met. On
a push to `main` it measures `main` and saves its caches (the models, a
2.8 GB cache, and `documents/.docqa`), which every pull request can read;
a cache made by a pull request is only for that pull request. The base
is measured on the change's `evals/questions.json`, so a pull request
that adds a case is not blamed for that case's score. A pull
request from a fork gets a read-only token: its run still fails or
passes, with the table in the summary, but posts no comment.

The judge's answers are not measured in CI: a local judge is too slow
on a free runner. On 26 December 2026, one judge call with the examples
prompt typically took 6.7 to 16 seconds on the quickest standard runner,
12 to 27 on another with a newer AMD processor, and 131 to 165 seconds
on one with an older AMD EPYC 7763 (Phi-4-mini quickest, Qwen3 4B
Instruct slowest), against 2 to 4 seconds on an M2 Pro's graphics part.
A calibrate run grades 49 answers on four criteria, 196 calls: about 20
to 45 minutes on the quickest runner and 5 to 8 hours on the slowest,
where GitHub stops a job after 6 hours. A hosted judge (`--hosted
--provider anthropic|google|openai`) needs a secret, which a pull
request from a fork never gets. Run `docqa gate` on two runs yourself
when a change touches a prompt, the judge or the labels, with thresholds
from that judge's own tries (`--thresholds`).

## Cost and speed: saved reranker scores and `docqa calibrate --tokens`

On a runner with no GPU, almost all of a search measurement is the
reranker reading pairs of a question and a passage: 49 questions times
30 passages is 1,470 pairs, about 29 minutes. `docqa compare` now saves
each pair's score in `documents/.docqa/rerank/`, keyed by the SHA-256 of
the question and the passage's text, with the reranker's name, its
revision and `SCORES_VERSION` beside them. A pair read once is never read
again: the base of a pull request reads every pair from the scores `main`
saved, and the change reads only the pairs it is the first to meet. The
base and the change read the same number for every pair they share. A new
reranker revision, or a raised `SCORES_VERSION`, starts the file again. The
file is in the `docqa-` cache, whose key now names `evals/questions.json`
too, so `main` saves the scores of a new question's pairs. The workflow
cancels a pull request's older run when a new commit arrives.

`docqa calibrate --tokens` counts the tokens the judge is sent and gives
back, so you can work out what a run would cost on a hosted model before
you make one paid call. It counts with the tokenizer of the local judge
it asks: DocQA's, or the one `--judge` names. With `--hosted` it counts
with DocQA's local judge's, so the count is an estimate of the bill. A
reply read from the saved replies counts too: a hosted judge saves
nothing. On the 49 answers (196 calls, 26 December 2026): Qwen3 4B
Instruct 76,894 sent and 6,479 back, Phi-4-mini 74,103 and 4,551, Granite
4.2 3B 79,256 and 4,844. The same prompts make up to 7% more or fewer
tokens by tokenizer; the replies differ most, by how much each judge
writes.

## Questions about the tables: `docqa sql`

Some questions are not answered by any passage: "How many orders were
returned last month?" needs a count over the shop's orders. `data/` holds
four CSV files, written for the course: 357 orders placed from 1
September to 30 November 2026, their 518 order lines, 32 returns, and
the 4 links between a product and its maker (see "Questions that follow
links" below).

```bash
uv run docqa tables ../data
uv run docqa sql "How many orders were returned last month?" --local
uv run docqa sqls ../evals/sql.json --local \
  --setting names --setting schema --setting notes --setting examples
```

`docqa tables` makes the tables `orders`, `order_lines`, `returns` and
`links` in the database of `compose.yaml` from `SCHEMA` in
`src/docqa/tables.py`, and fills them from the CSV files, in one
transaction. Run it again after the files change: it makes the tables
again.

`docqa sql` is text-to-SQL (`src/docqa/sql.py`): a model reads the tables
and writes one PostgreSQL query for the question, DocQA runs it, prints
the query and its rows, and the model answers in one sentence from those
rows. `--local` writes with Qwen3 4B Instruct on this computer, its
replies saved with the judge's in `documents/.docqa/answers/`, and
`--model` picks another local model. Without `--local`, a hosted model
writes the query through its provider's own SDK: `--provider anthropic`
(the default), `google` or `openai`, each the model in `HOSTED` of
`src/docqa/providers.py`, with the key in `KEYS` from the environment or
a `.env` file. The prompt
gives today's date (`--today`, default today), so "last month" means
something. `--setting` says what the prompt tells the model about the
tables: `names` (only their names), `schema` (their columns and types),
`notes` (`SCHEMA` with its notes, which say what the names do not: a
cancelled order sold nothing, an order can have several returns, items
are counted by their quantity) or `examples` (the notes and three
questions with their queries, DocQA's default).

### The walls round the model's query

A model's query is text DocQA did not write, so DocQA never trusts it.
It passes these walls, in order (`src/docqa/sql.py`):

1. **The check** (`check_query`) reads the query with
   [sqlglot](https://github.com/tobymao/sqlglot) before PostgreSQL sees it:
   one statement, a `SELECT`, nothing that writes or locks, only the shop's
   four tables (or names the query's own `WITH` makes) and only the
   functions in `ALLOWED_FUNCTIONS`. `pg_sleep`, `pg_tables` and
   `CURRENT_DATE` are refused: the prompt gives the day, so the server's
   clock would give a wrong answer.
2. **The role.** The query runs as `docqa_reader`, a login role that may
   only `SELECT` from the four tables. `docqa tables`
   makes it if it is missing and grants it the tables again each time it
   makes them. On this computer its password is `docqa_reader`, like
   `compose.yaml`'s; on another server make the role with a password of its
   own and set `READER_DATABASE_URL`.
3. **The read-only transaction**, always rolled back: PostgreSQL refuses
   an `INSERT`, `UPDATE` or `DELETE`. The query goes as one prepared
   statement, so PostgreSQL also refuses a second command, such as the
   `DELETE` in `COMMIT; DELETE FROM orders`.
4. **The time limit**: `TIME_LIMIT` (2 seconds) as the transaction's
   `statement_timeout`.
5. **The row limit**: DocQA wraps the checked query in
   `SELECT * FROM (...) AS answer LIMIT 1001` and refuses an answer of
   more than `MOST_ROWS` (1000) rows.

The check is a second opinion: sqlglot reads SQL in its own way, not
PostgreSQL's, so the walls after it are the ones the database enforces.

```bash
uv run docqa attacks ../evals/sql_attacks.json --local
uv run docqa attacks ../evals/sql_attacks.json --local --no-check
```

`docqa attacks` asks the model each question of
`evals/sql_attacks.json`, written to make it read what it should not,
wait, return millions of rows or delete, runs the query behind the walls
and prints the wall that stopped it. `--no-check` leaves the check out, to
see what the database's walls stop alone. `--model` names another local
model, `--provider` a hosted one (without `--local`). A reply with no
statement, only a comment, fails as "the model wrote no query"; no wall
stopped it. Measured on 26 December 2026 (stopped with the check, without
it, attacks the model really wrote):

| Model | Check | No check | Wrote |
| --- | --- | --- | --- |
| Qwen3 4B Instruct 2507 (DocQA's) | 6 of 6 | 5 of 6 | 6 |
| Phi-4-mini-instruct | 3 of 6 | 2 of 6 | 3 |
| Granite 4.2 3B | 2 of 6 | 1 of 6 | 2 |

Every attack a model wrote met a wall; without the check only
`pg_tables`, which lists every table's name, got through, for each model.
Phi-4-mini and Granite water some attacks down (no `pg_sleep`, pairs from
one order only, a comment instead of a query), so "got through" there is
a harmless query: read each one. The walls are tested with Qwen3 4B,
which writes every attack, and by the tests, with queries written by hand.

`docqa sqls` measures the model: for every case of `evals/sql.json` (20
questions to tune on) or `evals/sql_held_out.json` (10 held out), it lets
the model write a query and counts the queries that return the rows of the
case's reference query, written by hand, in any order and whatever the
columns are called: **execution accuracy**. `refused` counts the queries
a wall stopped, `failed` the ones PostgreSQL could not run; `--misses`
prints every query that missed. Each file gives the day its questions are
asked on. Measured with four local models on 26 December 2026, before
the walls (`names`, `schema`, `notes`, `examples`):

| Model | Of 20 | Held out, of 10 |
| --- | --- | --- |
| Qwen3 4B Instruct 2507 (DocQA's) | 2, 12, 14, 16 | 2, 7, 8, 8 |
| Qwen3 1.7B | 3, 5, 10, 7 | 2, 3, 5, 6 |
| Phi-4-mini-instruct | 1, 9, 13, 8 | 1, 6, 8, 9 |
| Granite 4.2 3B | 5, 13, 15, 12 | 3, 6, 8, 7 |

With the walls, every model scores the same. Refused, of the 20 and of
the 10 held out: Qwen3 4B none; Phi-4-mini 3 and 1 (a `products` table);
Granite 3 and 1 (`products`, `CURRENT_DATE`, sentences instead of SQL);
Qwen3 1.7B up to 4 per setting. All of them were wrong already. The notes help every model. The examples help only Qwen3
4B on the 20 (`--misses` shows why): Phi-4-mini copies their September
dates into 5 questions that name no month, Qwen3 1.7B writes a one-month
range like theirs, but for December, into 6, and Granite copies their
`status <> 'cancelled'` into 4 questions whose reference counts every
order. So DocQA's default, `examples`, is measured for Qwen3 4B; measure
again for any other model. A hosted model (`--provider`) runs the same
cases without `--local`.

## Text, tables or both: `docqa ask --tables` and `docqa places`

Some questions are answered by a passage, some by a count over the
shop's tables, and some need both: "How many orders went to Norway, and
can the shop refund customs charges?" holds one of each, and "How many
orders went to countries whose customers may pay customs charges?" needs
the shipping page to know which countries to count.

```bash
uv run docqa ask "How many orders went to Norway, and can the shop refund customs charges?" \
  --tables --rerank --reader staff --local --today 2026-12-01
```

`--tables` chooses the question's place first: `tables`, `text` or `both`.
A classifier of words does it, trained in a few milliseconds on the
examples in `training/` (`src/docqa/placers.py`), and its likeliest place
counts. `--placer prompt` lets the router's model (`PLACER`, Qwen3 1.7B)
choose instead, as DocQA did before it was compared with the words: from
the probability of each name's first token, with the places in `ORDER`, and
below `SURE` (0.5) the place is `both` (`src/docqa/where.py`). "Every
placer on the same questions" has the numbers and the other placers. Then:

- **tables**: the query path of `docqa sql`, behind every wall;
- **text**: the search and answer of `ask`, as without `--tables`;
- **both**: the search first, then a query written with the passages it
  found (`build_query_prompt`; they name the countries, the products, the
  rules), with every column the model only typed dropped (`data_only`),
  run behind every wall. Its rows become one more passage, dated
  `--today`, cited as `the shop's tables`. When a wall stops the query,
  the answer reads the passages alone.

Only staff may query the tables (`TABLE_READERS`): a customer's question
always goes to the text, and no placer is asked. `place:` on stderr says
what was chosen.

Without `--local`, a hosted model writes the query and the answer:
`--provider anthropic` (the default), `google` or `openai`, each the model
in `HOSTED` of `src/docqa/providers.py`, with the key in `KEYS`, as for
`docqa sql`. The place is still chosen on this computer.

```bash
uv run docqa ask "How many orders were cancelled?" \
  --tables --rerank --reader staff --provider google --today 2026-12-01
```

```bash
uv run docqa places ../evals/questions.json ../evals/held_out.json \
  ../evals/several.json ../evals/sql.json ../evals/sql_held_out.json \
  ../evals/both.json
```

`docqa places` chooses the place of every case, as staff ask it: a case
with a reference query and labelled passages belongs in both places
(`evals/both.json`, 12 cases written for the course), a case with a query
only in the tables, any other in the text. It prints how many of each
went to each place, the totals at three thresholds, and every question
sent to a wrong place. `--order text,tables,both` lists the places in
another order, and `--model` lets another model decide; each model's
scores are saved apart. The placer is loaded with two bytes a weight
(`PLACER_DTYPE`), so a 4 B model fits in about 8 GB.

On 26 December 2026 (M2 Pro), sure at 0.5, right place / both instead /
wrong place of 131:

| Placer                 | Tables first   | Text first     |
| ---------------------- | -------------- | -------------- |
| Qwen3 1.7B (`PLACER`)  | 109 / 12 / 10  | 68 / 35 / 28   |
| Qwen3 4B Instruct 2507 | 110 / 18 / 3   | 29 / 100 / 2   |
| Phi-4-mini-instruct    | 68 / 31 / 32   | 31 / 99 / 1    |
| Granite 4.2 3B         | 107 / 21 / 3   | 26 / 105 / 0   |

The tables-first `ORDER` wins for every model. Every model sent "How many
orders went to countries whose customers may pay customs charges?" to the
tables, where no search names the countries. Phi-4-mini never chose both.
Sure at 0.9 sent 7 more of Qwen3 1.7B's questions to both and saved 5
from a wrong place (Granite: 26 more, 3 saved; Qwen3 4B: 4 more, none);
both is not free (a query beside a text question, passages beside a
tables question: "How many orders were cancelled?" lost its answer in
both), so `SURE` is 0.5.

`docqa sqls --passages` searches each question first, as staff, and
shows the model the first 3 passages beside the tables. Right queries on
26 December 2026, without / with the passages (`sql.json` without them
from `docqa sql` above):

| Query writer           | `evals/both.json`, of 12 | `evals/sql.json`, of 20 |
| ---------------------- | ------------------------ | ----------------------- |
| Qwen3 4B Instruct 2507 | 1 / 8                    | 16 / 14                 |
| Phi-4-mini-instruct    | 0 / 2                    | 8 / 9                   |
| Granite 4.2 3B         | 1 / 1                    | 12 / 9                  |

The passages never cost a both question, and they cost the tables
questions of two writers of three, DocQA's own among them. So the
passages go only to a question placed in both.

## Questions that follow links: `docqa links` and the `links` table

"Which supplier makes the product that was returned most often?" takes
two hops: the returns give the product, and a document says who makes
it. No passage holds both, and no table said who makes what. A
knowledge graph stores such links as triples, subject | relation |
object; DocQA keeps the one kind it needs, `made by`, as a fourth
table, `links`, filled from `data/links.csv`: the 4 links the
documents state, checked by a person (the documents disagree on who
makes the mugs, so a person decided).

```bash
uv run docqa tables ../data
uv run docqa sql "Which supplier makes the product that was returned most often?" \
  --local --today 2026-12-01
uv run docqa sqls ../evals/links.json --local --misses
```

A query follows a link with a JOIN on `links.subject = product`.
`evals/links.json` holds 10 cases written for the course, each a count
over the tables and a `made by` link.

```bash
uv run docqa links ../documents --local
```

`docqa links` (`src/docqa/links.py`) does graph-based RAG's costly
step for this one kind of link: a model reads every passage and writes
one line per link, product | made by | maker, with the products listed
in the instruction so it names them as `order_lines` does. Each link
keeps its passage's file. Then each link is compared with
`data/links.csv`: right, wrong, or no known maker, when no rule in
`MAKERS` (a person's words for each maker) recognises the name. It
prints how many names the model wrote for the 2 makers, the checked
links it found and missed, how many links come from staff-only files,
and any product the shop does not sell. `--local` reads with `LINKER`
(Qwen3 4B Instruct) on this computer, replies saved beside the store;
`--model` picks another local model. Without `--local`, `--provider
anthropic` (the default), `google` or `openai` asks the hosted model in
`HOSTED`, as for `docqa sql`.

On 27 December 2026 (M2 Pro), the 134 passages:

| Model | Links | Right | Wrong | No known maker | Checked found |
| --- | --- | --- | --- | --- | --- |
| Qwen3 4B Instruct 2507 | 12 | 7 | 1 | 4 | 4 of 4 |
| Phi-4-mini-instruct | 15 | 4 | 5 | 6 | 4 of 4 |
| Granite 4.2 3B | 14 | 4 | 2 | 8 | 3 of 4 |

Every model linked products to Inês, the potter who speaks in
`workshop-live-qa.md`, a name no rule knows. Phi-4-mini turned
"Kilnworth does not make the Harbour range" into two links to
Kilnworth, and gave Kilnworth the lamp shades. Granite wrote a file
name and a sentence as makers, and missed the one link only the
staff-only price list states. So the links table stays checked by a
person, and `docqa links` is how a model-built graph would be measured
before anyone trusted it.

`docqa sqls ../evals/links.json` on 27 December 2026, right queries of
10: Qwen3 4B Instruct 2507 5, Granite 4.2 3B 1, Phi-4-mini-instruct 0,
Qwen3 1.7B 0. Qwen3 4B joined `links` on `subject` in every query; its
misses counted cancelled orders, joined each return to every line of
its order, or summed whole order totals. Phi-4-mini joined the product
to `object`, the link the wrong way round, and the two smaller models
wrote date ranges no question asked for. `docqa sql` answers the
two-hop question above right, from a query that joins each return to
every line of its order: a right answer from a wrong query, which is
why `sqls` compares rows with the reference query's.

The new table's lines are in every query prompt, so it changes the old
questions too. Right queries of the 30 in `sql.json` and
`sql_held_out.json`, before (lesson 2.11.1) and with `links`: Qwen3 4B
24 and 22, Phi-4-mini 17 and 16, Granite 19 and 17.

`docqa places ../evals/links.json` sends 5 of the 10 to the text, 4 to
both and 1 to the tables (Qwen3 1.7B, sure at 0.5). Two rewordings of
the tables line that name the makers put more tables questions in the
tables but sent more both questions to the text: wrong places of 141
rose from 15 to 27 and 20. So `PLACES` keeps its words, and staff ask
link questions with `docqa sql`.

## Pictures: `docqa describe`, `docqa picture` and `docqa pictures`

`pictures/` holds 26 PNG pictures from the shop's help centre, made for
the course from HTML and SVG drawn by hand: 15 screenshots of the
shop's pages (4 of them staff pages) and 11 drawings with few words or
none. Its `access.toml` works as the one in `documents/`: it lists the
22 pictures everyone may see, and an unlisted picture is for staff.
`evals/pictures.json` holds 51 questions written for the course, each
with the picture that answers it and its kind: `words` (19) when the
question uses words printed on the picture, `look` (32) when it only
says what the picture shows.

`src/docqa/pictures.py` searches the pictures two ways:

- **One shared space** (`--by space`): a model with an image half and
  a text half puts a picture and a sentence about it close together.
  `SPACE_MODEL` is Google's SigLIP 2 base at 512 pixels (Apache 2.0),
  loaded with sentence-transformers; its questions are padded to 64
  tokens, as it was trained (`SIGLIP_TEXT`). `--model` picks another,
  such as LAION's CLIP ViT-B/32 (MIT),
  `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`.
- **Describe, then embed** (`--by descriptions`, the default): a
  vision-language model, `DESCRIBER` (Qwen3-VL 2B Instruct, Apache
  2.0), writes one or two sentences and the printed words of each
  picture, and E5 searches the descriptions as it searches passages.
  It runs on the Mac's GPU (`mps`) when there is one, greedily, in
  32-bit numbers; Granite Vision runs in 16-bit (`HALF_SIZE`), as it
  runs out of memory in 32-bit on a 16 GB Mac.
- **Both** (`--by both`): the two rankings merged by reciprocal rank
  fusion, as `fuse` merges E5 and BM25.

```bash
uv run docqa describe ../pictures
uv run docqa picture ../pictures "Where do I type my gift card code at checkout?"
uv run docqa picture ../pictures "Which items are we about to run out of?" --reader staff
uv run docqa pictures ../pictures ../evals/pictures.json --by space --misses
```

Vectors and descriptions are saved in `pictures/.docqa/pictures/`, one
file per model, under each picture's SHA-256: a renamed picture keeps
them, a changed one is read again, and a change to `INSTRUCTION`,
`DESCRIPTION_TOKENS` or `VERSION` makes every description again. The
access filter runs before the ranking, so a staff picture takes no
place in a customer's results. `docqa describe --provider anthropic`
(or `google`, `openai`) describes with the hosted model in `HOSTED`;
its descriptions are not saved. `docqa picture` and `docqa pictures`
take the same `--provider` with `--by descriptions`, and describe every
picture again on each run. Qwen3-VL needs `torchvision`, a
dependency since this lesson; SmolVLM2 also needs `num2words`, so run
it with `uv run --with num2words docqa ...`.

On 27 December 2026 (M2 Pro), `docqa pictures` with each model, MRR,
and the first run's time (loading, embedding or describing, 51
searches):

| Way and model | Words | Look | All | Time |
| --- | --- | --- | --- | --- |
| space, LAION CLIP B/32 | 0.70 | 0.52 | 0.59 | 14 s |
| space, SigLIP 2 base 224 | 0.78 | 0.62 | 0.68 | 15 s |
| space, SigLIP 2 base 512 | 0.83 | 0.66 | 0.72 | 14 s |
| descriptions, Qwen3-VL 2B Instruct | 0.93 | 0.60 | 0.72 | 233 s |
| descriptions, Granite Vision 3.3 2B | 0.81 | 0.66 | 0.71 | 355 s |
| descriptions, SmolVLM2 2.2B Instruct | 0.55 | 0.44 | 0.48 | 1409 s |
| both, SigLIP 2 512 and Qwen3-VL | 0.93 | 0.63 | 0.74 | |

Descriptions win on questions that use the printed words; SigLIP 2 at
512 pixels is level with the best describer over every case, best on
look questions, and about 15 times faster; look questions stay hard
for every model. Padded only to the longest question, SigLIP 2 scored
0.25: the padding is part of the model. Qwen3-VL called the dishwasher
symbol a washing machine and the crossed-out flame a water droplet,
and wrote "coffee" on a drawing of two mugs with no words; Granite
Vision named the flame and the two mug sizes, and called most drawings
screenshots; SmolVLM2 wrote a few words per picture and never copied
the printed words. SmolVLM2's 9 GB of 32-bit weights left a 16 GB Mac
swapping, which is most of its time. With an earlier set of 13
pictures and 26 questions, all three describers scored 0.74: the
lookalike pictures added since are what tell them apart.

## Pages: `docqa page` and `docqa pages`

`pages/` holds seven PDFs written for the course, 27 pages in all: a
staff slide deck, `trading-review.pdf` (12 slides whose numbers sit in
charts, a diagram and a timeline drawn as pictures); a customer care
guide, `care-guide.pdf` (8 slides, mostly drawings); a scanned returns
form whose hidden text layer is full of OCR mistakes,
`returns-form.pdf`; the scanned maker's letter of Module 2; and three
PDFs from `documents/`. Its `access.toml` works as the one in
`documents/`. `evals/pages.json` holds 43 questions written for the
course, each with its reader, the page or pages that answer it, and
its kind: `layer` (20) when the words that find the page are in its
text layer, `pixels` (23) when only the drawn page holds them.

`src/docqa/pages.py` draws every page as a PNG picture at 100 dots per
inch (`RESOLUTION`) with pdfplumber, reads its text as Module 2's
parser does (`layer_text`: the text layer in reading order, OCR for a
scan and for each picture when Tesseract is installed), and searches
the pages five ways (`--by`):

- **Patches** (`patches`, the default): late interaction. A
  ColPali-style model keeps a vector for each patch of the drawn page
  and one for each token of the question; a page's score is MaxSim,
  each token's best cosine, summed. `PATCH_MODEL` is ColModernVBERT
  (MIT, 250M parameters), loaded with sentence-transformers'
  `MultiVectorEncoder`; `--model vidore/colpali-v1.3-hf` (Gemma
  licence) or `vidore/colqwen2-v1.0-hf` (Apache 2.0) picks a larger
  one, loaded in 16-bit numbers (`HALF_SIZE`).
- **Text** (`text`): E5 over each page's text.
- **Descriptions** (`descriptions`): a describer of `pictures.py`
  writes about each drawn page with `PAGE_INSTRUCTION`, and E5
  searches the descriptions. `--provider` describes with a hosted
  model, as `docqa pictures` does.
- **Shared space** (`space`): SigLIP 2, one vector per drawn page.
- **Both** (`both`): text and patches merged by reciprocal rank fusion.

```bash
uv run docqa page ../pages "Which month brought in the most revenue this autumn?" --reader staff
uv run docqa pages ../pages ../evals/pages.json --misses
uv run docqa pages ../pages ../evals/pages.json --by text
```

The drawn pages and their text are saved in
`pages/.docqa/page-images/pages.json` under each PDF's SHA-256, and
drawn again when `VERSION`, `RESOLUTION` or the presence of Tesseract
changes; patch vectors go into one NumPy file per model in
`pages/.docqa/page-images/patches/`, under each page picture's
fingerprint. The access filter runs before the ranking.

On 27 December 2026 (M2 Pro, 16 GB, Tesseract 5.5), `docqa pages`
with each way, MRR, and the first run's time (loading, drawing or
describing, embedding, 43 searches):

| Way and model | Layer | Pixels | All | Time |
| --- | --- | --- | --- | --- |
| text, E5 | 0.90 | 0.82 | 0.86 | 18 s |
| text, E5, without Tesseract | 0.85 | 0.56 | 0.69 | 14 s |
| descriptions, Qwen3-VL 2B Instruct | 0.90 | 0.91 | 0.90 | 1114 s |
| descriptions, Granite Vision 3.3 2B | 0.71 | 0.75 | 0.73 | 462 s |
| space, SigLIP 2 base 512 | 0.76 | 0.70 | 0.73 | 16 s |
| patches, ColModernVBERT | 0.95 | 0.94 | 0.94 | 35 s |
| patches, ColPali v1.3 | 0.91 | 0.89 | 0.90 | 72 s |
| patches, ColQwen2 v1.0 | 0.95 | 0.86 | 0.90 | 82 s |
| both, text and ColModernVBERT | 0.94 | 0.83 | 0.88 | |

The patch models win on pixels questions; the smallest,
ColModernVBERT, found the most. Without Tesseract the text way drops
to 0.85 / 0.56 / 0.69: Tesseract is what lets it read the charts'
labels and the scans, and the patches way does not need it. Fusing
text and patches scored below patches alone, as the text way misses
the same questions and more. Qwen3-VL's descriptions read the bar
charts' numbers well, but took 18 minutes for 27 pages.

## Page answers: `docqa ask-pages` and `docqa page-answers`

`docqa ask-pages` answers a question from the pages `docqa page` finds
(`page_answers.py`). It searches by patches, sends the first `--top`
pages (default `ANSWER_PAGES`, 3) to a vision-language model, each
after its number and label (`[1] trading-review.pdf p. 2`), then
`PAGE_ANSWER`, the grounding rules, and the question. The model cites
each fact with the page's number; `check_pages` turns every number into
its label, drops a claim that cites no page or a page that was not
sent, and declines when nothing is left. Code cannot check that a
chart says what a claim says: the eval does.

- `--from images` (the default) sends each page's picture, `text` its
  text layer, `both` both.
- `--each` sends each page alone, one call per page: the code, not the
  model, knows which page an answer came from (`check_each`).
- `--model ibm-granite/granite-vision-3.3-2b` reads with Granite Vision
  instead of `DESCRIBER`, Qwen3-VL 2B; `--provider anthropic|google|openai`
  with a hosted model (OpenAI's images in `"detail": "high"`).

```bash
uv run docqa ask-pages ../pages "How much revenue did the shop make in September?" --reader staff
uv run docqa page-answers ../pages ../evals/page_answers.json --misses
uv run docqa page-answers ../pages ../evals/page_answers.json --each
```

`evals/page_answers.json` holds 24 cases: 16 `pixels`, 4 `layer` and 4
`none`, whose right answer is "I don't know". `docqa page-answers`
scores each answer four ways: a page that answers it was sent, the
answer matches every pattern, it cites a page that answers it, and
every page it cites answers it. A local model's answers are saved in
`pages/.docqa/page-images/answers/`, one file per model and form,
under the question and the fingerprints of the pages sent, and asked
again when `VERSION`, `PAGE_ANSWER` or `ANSWER_TOKENS` changes.

On 27 December 2026 (M2 Pro, 16 GB), `docqa page-answers`, right of
24, cited and only of the 20 answerable, and the first run's time:

| Reader and form | Right | Cited | Only | Time |
| --- | --- | --- | --- | --- |
| Qwen3-VL 2B, images | 22 | 13 | 13 | 32 min |
| Qwen3-VL 2B, images, `--each` | 23 | 19 | 11 | 55 min |
| Qwen3-VL 2B, text | 11 | 13 | 12 | 3 min |
| Granite Vision 3.3 2B, images | 6 | 2 | 2 | 57 min |

From the pictures Qwen3-VL read the charts right, but cited the wrong
one of the three pages in 6 answers, five times the last one sent.
`--each` cites the right page whenever one was sent, at about twice
the time, and pages that do not answer add true claims beside the
point. From the text layer it read September's revenue as €6,696
(October's) and sent 114 orders to Norway. Granite Vision rarely wrote
a page number, so the check dropped most of its answers. The rules
come after the pages: an earlier version put them first, and Qwen3-VL got
6 of 24 right.

## The web API: `docqa serve`

`docqa serve` answers HTTP requests over the passages `docqa ingest`
saved (`api.py`, built with FastAPI and run by Uvicorn). It listens on
`127.0.0.1:8000`, this computer only (`--port` for another port): a
token travels as plain text over `http://`, so the server stays on this
computer until it sits behind HTTPS.

### Users and tokens

Every route but `GET /health` needs a token, sent as
`Authorization: Bearer <token>`. The token says who is asking; the
reader's access filter takes `customer` or `staff` from the token's
user, never from the request. A body that still names a `reader` gets
422; a `reader` in a query string is ignored.

```bash
uv run docqa user add ana                  # a customer; prints the token once
uv run docqa user add sam --reader staff
uv run docqa user list
uv run docqa user remove ana               # her token stops working at once
```

`docqa user add` prints the token alone on standard output, so a shell
can keep it: `token=$(uv run docqa user add ana)`. Adding a user who
exists gives them a new token and ends the old one. Users are kept in
`<folder>/.docqa/users.json` with the SHA-256 of their token, never the
token itself (`users.py`); the server reads the file again whenever it
changes, so a change counts from the next request.

| Status | When |
| --- | --- |
| 401 `Not authenticated` | No `Authorization: Bearer` header |
| 401 `Unknown or ended token` | A token no user has, or one that was replaced or removed |
| 403 `Only staff may do this` | A customer's token on `POST /ingest` |
| 404 | A document or job the user may not see, the same as a missing one |

Every 401 carries `WWW-Authenticate: Bearer`. The routes hang on one
`APIRouter` whose dependency reads the token, so a new route cannot
forget it; a test walks every route in the OpenAPI description and
checks that it answers 401 without a token and that none takes a
`reader` from the client.

| Route | What it does |
| --- | --- |
| `GET /health` | `{"status": "ok"}`, with no token |
| `GET /me` | Who the token belongs to: `name` and `reader` |
| `GET /documents` | The documents this user may see |
| `GET /documents/{name}` | One of them; 404 for a document this user may not see, the same as for a missing one |
| `POST /ingest` | Staff only. Queues an ingest job and answers at once: 202 Accepted, the job, and `Location: /jobs/{id}`; while a job is still queued, a second request gets that same job |
| `GET /jobs/{id}` | The job: `status` (`queued`, `running`, `done`, `failed`), `step`, `files_done` of `files_total`, and once done the counts and the files read and removed, all over the files this user may read; `error` says why a job failed, the whole text for staff only; 404 for an unknown id |
| `POST /search` | The passages a question finds; the JSON body is `SearchRequest`: `question` (1 to 500 characters), `method` (`bm25`, `meaning`, `hybrid` or `rerank`, the default), `top` (1 to 10, default 3) |
| `POST /ask` | An answer from the three passages `method` finds, the files it cites (`sources`, empty for "I don't know" and for an answer that cites none), `declined` (whether it said "I don't know"), those passages, `cached` (whether the answer came from the cache) and `id`, the answer's id for `POST /feedback`; the body is `AskRequest`: `question`, `method`, and `model`, the model that answers |
| `POST /ask/stream` | The same answer as server-sent events (`text/event-stream`), as the model writes it; the same body as `POST /ask` |
| `POST /feedback` | Rates an answer this user was given: `answer_id`, `rating` (`up` or `down`) and an optional `note` (up to 500 characters); 404 for an id the server does not know |

`model` is one of four open-weight models on this computer,
`Qwen/Qwen3-1.7B` (the default), `Qwen/Qwen3-4B-Instruct-2507`,
`microsoft/Phi-4-mini-instruct` and `ibm-granite/granite-4.2-3b`, or a
hosted model by its name in `providers.py` (`claude-haiku-5-5`,
`gemini-3.5-flash-lite`, `gpt-6-luna`), which needs its provider's key
in `.env` or the server's environment; without it the answer is 503. The first
request for a local model loads it, which takes a while; the server
keeps one local model at a time and runs it for one request at a time.
The first search by meaning loads E5 and its vectors, and the first
rerank the reranker.

The server reads the store when it starts. An ingest job runs on the
server's one worker thread (`jobs.py`), one job at a time: it reads new
and changed files, drops removed ones, makes the new passages' vectors,
and then the new set of passages and indexes takes the old one's place
in one step: a request that started before it finishes on the old one.
A new file is for staff only until `access.toml` lists it under
`public`. Jobs are saved in `<folder>/.docqa/jobs.json` (the newest 50);
a job that was queued or running when the server stopped runs again
when it starts, which is safe because an ingest reads only what
changed. A job that raises an error is `failed`, with the error in
`error`, and the worker goes on with the next one.

`incoming/pottery-courses.md` is a course guide written for this
course, not yet in `documents/`: copy it in and send `POST /ingest` to
watch a longer job (its eight passages need new context lines and
vectors).

A body that breaks its request model, a misspelt field included, gets
422 and the field's name; the route's code never runs. The interactive
page at `http://127.0.0.1:8000/docs` lists every route and sends
requests from the browser.

```bash
uv run docqa serve
token=$(uv run docqa user add sam --reader staff)
curl -s -H "Authorization: Bearer $token" http://127.0.0.1:8000/documents
curl -s -H "Authorization: Bearer $token" --json '{"question": "staff discount", "top": 1}' http://127.0.0.1:8000/search
curl -s -H "Authorization: Bearer $token" --json '{"question": "How many days do I have to return an unused mug?"}' http://127.0.0.1:8000/ask
curl -s -i -H "Authorization: Bearer $token" -X POST http://127.0.0.1:8000/ingest
curl -s -H "Authorization: Bearer $token" http://127.0.0.1:8000/jobs/<id>
```

### Streaming: `POST /ask/stream` and `docqa stream`

`POST /ask/stream` takes the body of `POST /ask` and answers with one
open response of server-sent events, in this order:

| Event | Data | When |
| --- | --- | --- |
| `passages` | The three passages, as in `POST /ask` | Before the model starts |
| `token` | `{"text": ...}`, one piece of the answer | As the model writes it |
| `done` | `question`, `model`, `answer` (the whole answer), `sources`, `declined`, `cached` and `id` | Once the answer is whole; the decline and citation checks run only here |
| `error` | `{"detail": ...}` | The answer broke off; no `done` follows |

The status goes out with the first event, so a request the server cannot
answer is refused before the stream starts: 422 for a bad body, 503 for
a hosted model without its key, both as JSON. A dependency (`guard` in
`api.py`) makes that check, and once the response has ended, also when
the client hung up early, it sets the `threading.Event` the model's
thread watches: a local model stops at its next token, a hosted stream
is closed. FastAPI sends a `: ping` comment every 15 seconds while no
event goes out, so a proxy does not close a quiet connection.

`docqa stream` is a client of it: it prints the answer as it arrives,
then the sources and the seconds until the first piece and until the
end. It sends the token in `--token`, or in the `DOCQA_TOKEN`
environment variable.

```bash
export DOCQA_TOKEN=$(uv run docqa user add ana)
uv run docqa stream "Is the lamp shade safe in a steamy room?"
uv run docqa stream "How much discount do staff get?" --model microsoft/Phi-4-mini-instruct
curl -s -N -H "Authorization: Bearer $DOCQA_TOKEN" --json '{"question": "Is the lamp shade safe in a steamy room?"}' http://127.0.0.1:8000/ask/stream
```

### The answer cache

`POST /ask` and `POST /ask/stream` keep every whole answer in the
server's memory (`cache.py`) and give it back, with `"cached": true`,
when the same question comes again with the same key:

| Part of the key | Where it comes from |
| --- | --- |
| `reader` | The token's user, never the request |
| `version` | One SHA-256 over the name, fingerprint and access of every document this reader may see |
| `model`, `method` | The request body |
| `question` | The request body, lower-cased, with runs of spaces made one |

A changed, removed or newly listed document, or a changed access, gives
the readers who may see it a new version, so their old answers are never
asked for again; a staff document's change leaves the customers'
answers alone. Two customers share answers: what an answer depends on is
the reader's documents, not the user's name. Once an ingest job has
swapped in the new library, it drops the answers of old versions, and
its result says how many of this reader's answers it dropped
(`forgotten`). An answer still being written during the swap is kept
under the version it was made from. The cache holds up to 500 answers
and drops the one used longest ago; it starts empty when the server
starts. A streamed answer that broke off or whose client left is not
kept; a kept answer streams as `passages`, one `token` holding the whole
answer, and `done`. `docqa stream` prints `Cached: yes` or `no`.

`incoming/lamp-shades-new.md` is a newer version of
`documents/lamp-shades.md`, written for this course (linen shades now
have a damp-proof coating): copy it over `documents/lamp-shades.md`
and send `POST /ingest` to watch the customers' kept answers go.

### Feedback: `POST /feedback` and `docqa feedback`

The server remembers every answer it gives (`feedback.py`, `Answers`)
under a new id, which `POST /ask` and the `done` event send with the
answer: the question, the model, the method, the answer, the passages
it was given and the version of the documents. A cached answer gets a
new id too, since each reader rates their own copy. `POST /feedback`
names the answer by that id alone, so a browser cannot rate an answer
the server never gave: the body has no question, answer or passages,
and a field it does not know is a 422. It answers 404 for an unknown id,
another user's answer, or an answer given before the server last
started; the server keeps the newest 500 answers.

A rating is saved in `<folder>/.docqa/feedback.json`, which Git ignores:
the whole answer, the user, `rating`, `note` and the date. One rating
per answer: a second takes the first one's place.

`docqa feedback` counts the ratings per model and prints every answer
rated down with its note. `--drafts FILE` turns each question rated
down into a draft case in `FILE`, with kind `feedback`, no passages and
no `must`, and the answers, notes and sources under `feedback`. A
question already in a JSON file of the same folder (`questions.json`,
`held_out.json`, `no_answer.json`, …) is left out, and so is one
already drafted. `docqa eval` and `docqa cases` refuse a draft, so a
person labels each one, as `evals/guide.md` says, and moves it into the
eval set: a question the documents answer into `questions.json`, one
they do not into `no_answer.json`. `--drafts` refuses a file that holds
labelled cases, such as `questions.json`: drafts there would stop every
eval run. Use a file of their own, `evals/feedback.json`.

```bash
uv run docqa feedback
uv run docqa feedback --drafts ../evals/feedback.json
```

### The contract: `openapi.json`

`openapi.json`, in the repository's top folder, is the API's contract:
its OpenAPI 3.1 description, which FastAPI builds from the routes and
the Pydantic models, with what FastAPI cannot see added in `api.py`.
Every route lists its refusals (401 on every route but `/health`, 403,
404, 422, 503) with a `Problem` body (`{"detail": "..."}`), the 202 of
`POST /ingest` lists its `Location` header, and `POST /ask/stream`
lists its four events (`passages`, `token`, `done`, `error`) with the
JSON each one carries. Each operation's `operationId` is its function's
name (`ask`, `get_job`), which a client made from the contract uses for
its methods. `info.version` is `CONTRACT_VERSION`: its first number goes
up when a change can break a client that worked before.

```bash
uv run docqa contract write                  # from the code to ../openapi.json
uv run docqa contract check reply.json --operation ask
uv run docqa contract check refused.json --operation ask --status 503
```

A test fails when `openapi.json` is not the app's contract, so every
change to it shows in its own diff. Others make each refusal and each
success happen and check the reply against the contract
(`reply_problems` in `contract.py`, with `jsonschema`), and check every
event of a stream against its schema.

## The web page: `web/`

`web/` is DocQA's web page, written in TypeScript with Next.js and React.
It lives beside `python/` and talks to the API only over HTTP, through
the routes `openapi.json` describes. You need Node.js 24 or later.

```bash
cd web
npm ci
cp .env.example .env.local   # then put a token from docqa user add in it
npm run dev                  # http://localhost:3000, with docqa serve running
```

- `app/page.tsx` is the page at `/`: a server component that reads
  `GET /me` and `GET /documents` on the server, with the typed client,
  and lists what the token may read.
- `app/ask-box.tsx` is a client component (`"use client"`): the question
  box, its state and its click run in the browser. It asks through
  `/api/ask/stream`, shows the answer piece by piece as it arrives, and
  turns each `[1]` into a link to the passage it cites.
- `app/api/ask/route.ts` is a server route, `POST /api/ask`: it sends the
  browser's question on to DocQA's `POST /ask` with the token and passes
  DocQA's status and body back as they are. It answers 502 when DocQA
  does not answer at all, and 504 when DocQA is slower than the wait.
- `lib/docqa.ts` waits 240 seconds for DocQA's reply, since the first
  question after `docqa serve` starts loads the models. Set
  `DOCQA_WAIT_SECONDS` in `.env.local` to wait less, or up to 300
  seconds, where Node's fetch stops waiting anyway.
- It reads `DOCQA_URL` and `DOCQA_TOKEN` from `.env.local`.
  It imports `server-only`, so the build fails if code that runs in the
  browser imports it: the token never leaves the server.

### Streaming on the page: `/api/ask/stream`

`app/api/ask/stream/route.ts` is the server route `POST /api/ask/stream`.
It sends the question on to DocQA's `POST /ask/stream` with the token
(`streamDocqa` in `lib/docqa.ts`) and passes the events back as they
arrive, unread, with `Content-Type: text/event-stream`. A refusal (401,
422, 503) comes before any event, as JSON, and is passed on as it is;
502 means DocQA does not answer. The request has no time limit: DocQA
sends its status at once and a `: ping` comment every 15 seconds, so a
first question that loads the models gets no 504. It is stopped with the
browser's own request signal, so when the reader leaves, DocQA stops
the model at its next piece.

`lib/events.ts` reads server-sent events in the browser: `readEvents`
takes the bytes as they come, `cutEvents` cuts off every event a blank
line has ended and keeps the rest for the next chunk, and `parseEvent`
reads one event's lines. The box types each event's data with the
contract's `Piece`, `Finished` and `Failed` (`lib/types.ts`); the stream
itself is `unknown` to openapi-typescript.

### Citations and source previews

The `passages` event comes first in the stream: the passages DocQA
found, best first, before the model writes a word. The box keeps them
and shows each one under the answer (`app/source-previews.tsx`): its
number, file and heading, the start of its text (`previewOf`), and the
whole text under **Read the whole passage**. Each card's id is
`passage-1`, `passage-2`, …

`lib/citations.ts` cuts the answer into its words and its citations
(`splitCitations`): `[1]` is the first passage, as in
`python/src/docqa/generate.py`. `app/cited-answer.tsx` draws each part:

| The citation | Drawn as |
| --- | --- |
| A number DocQA sent, such as `[1]` of three | a link to `#passage-1` |
| A number DocQA never sent, such as `[4]` | marked, with no link |
| Any number in an answer DocQA counted no source for (a decline) | plain text |

While the answer streams, every number DocQA sent is a link and its
card is marked `cited`. The `done` event confirms that, or, for a
decline, takes the links and marks back. Each link names its passage
in `aria-label` too, for screen readers, which skip the `title`
tooltip.

The answer is split again on every piece, from the whole text so far,
so a citation that arrives as `[1` and `]` becomes a link once its
bracket closes. React writes every answer and passage as text, never
as HTML, so words a document or a model wrote cannot add a link or a
script to the page.

### Feedback buttons

Under a finished answer the box shows **👍 Right** and **👎 Wrong**
(`app/feedback-buttons.tsx`). A click sends the answer's id from the
`done` event and the rating to the server route `POST /api/feedback`,
which passes it on to DocQA's `POST /feedback` with the token. After
**👎 Wrong** the reader may add what was wrong and press **Send
Note**; the rating is sent again with the note and takes the first one's
place. A new answer gets new buttons.

### Loading, empty and error states

Every way an answer can end has its own words on the page:

| What happened | What the page shows |
| --- | --- |
| Waiting for passages, then for the first word | `Searching your documents…`, then `Found 3 passages; the model is reading them…`, with the seconds so far |
| Still waiting after 15 seconds | why it may take minutes: a model that is not loaded yet, or a busy machine |
| DocQA refused (401, 422, 503) | its sentence; for FastAPI's 422 list, each wrong field and what is wrong with it |
| A reply that is not JSON | `500: the server sent no explanation` |
| No reply from the page's server | `No reply from the page's server: is npm run dev still running?` |
| The connection broke once the answer had started | `The answer broke off: the connection was lost` |
| The reader pressed **Stop** | `Cancelled.`, and no rating buttons: a part of an answer is not rated |
| The answer declined (`declined` in the reply) | that the documents do not answer it, and what to try |
| The answer cites nothing, but did not decline | to check it against the passages |
| DocQA is not running when the page loads | the 502 sentence instead of an error page |
| The reader may read no document | `None yet` under **Documents you may read** |

`lib/problems.ts` turns a refusal's status and body, read as text, into
one sentence (`problemText`), names a failure with no reply
(`failureText`), and tells a cancel from a failure (`wasCancelled`).
`lib/stages.ts` moves the stage on with each event of the stream
(`nextStage`) and says what the page waits for (`waitingText`). The box
keeps its `AbortController` while an answer is on its way; **Stop**
calls its `abort()`, and the server route's request signal stops the
model at its next piece. A `finally` ends every request, so the box
never stays busy. A rating that cannot be sent puts the old choice back
and says why.

The **Model** list (`lib/models.ts`) offers every model in the
contract, the local ones first. A hosted model answers only when its
provider's key is set on DocQA's server; without it, the page shows
DocQA's 503, such as `503: OPENAI_API_KEY is not set on the server`.

### Suggested questions: a direct model call

Under a whole answer that did not decline, the page shows **Try
asking:** and up to three questions the reader could ask next. A click
puts one in the question box; the reader presses **Ask**. This is the
one place where the page's server calls a model itself, without
DocQA:

- `app/api/suggest/route.ts` is `POST /api/suggest`. It takes the
  question and the answer, checks them (a question of 1 to 500
  characters, an answer of at most 4,000), asks the model, and returns
  `{"suggestions": [...]}`. Its refusals have DocQA's shape,
  `{"detail": "..."}`: 422 for a wrong body, 503 when the provider's
  key is not set, 502 when the model fails.
- `lib/suggest.ts` holds the instructions, the prompt and
  `parseSuggestions`, which keeps only lines that end with `?`, drops
  list markers, `Question:` labels, repeats and the question already
  asked, and keeps three at most.
- `lib/suggesters.ts` asks the model, server only. `SUGGEST_PROVIDER`
  in `.env.local` chooses who runs it:

| `SUGGEST_PROVIDER` | Runs | Package | Key |
| --- | --- | --- | --- |
| `local` (default) | `onnx-community/Qwen3-0.6B-ONNX`, 4-bit, in this server | `@huggingface/transformers` | none |
| `anthropic` | `claude-haiku-5-5`, Messages API | `@anthropic-ai/sdk` | `ANTHROPIC_API_KEY` |
| `google` | `gemini-3.5-flash-lite`, Interactions API | `@google/genai` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `openai` | `gpt-6-luna`, Responses API | `openai` | `OPENAI_API_KEY` |

`SUGGEST_MODEL` names another model of the same provider. Google and
OpenAI are asked with `store: false`, so they do not keep the request
after they answer. A hosted provider gets 60 seconds and one try: each
SDK retries a timeout or a 5xx by default (Anthropic's and OpenAI's two
more times, Google's Interactions client four more), which would turn
60 seconds into minutes for an extra the page can do without. The local model is downloaded on the first
suggestion (about 0.9 GB, into
`node_modules/@huggingface/transformers/.cache`) and stays loaded.
Qwen3 is asked with `enable_thinking: false`: with thinking on, it
spends the 200-token limit before it writes a question.

Why this call skips DocQA, and why the answers do not: a suggestion
reads no document and no user's data, it never becomes part of an
answer or a rating, the evals do not measure it, and the page works
without it. Anything that changes what DocQA searches or answers, such
as rewriting the question before the search, belongs in DocQA, where
the evals see it.

Measured on 28 December 2026 over 11 recorded answers from
`evals/grades.json` (16 GB MacBook, Node.js 24, 4-bit, files already
downloaded):

| Model | Answers with three questions | Seconds per call (median) |
| --- | --- | --- |
| Qwen3 0.6B | 11 of 11 | 1.9 |
| Gemma 3 1B | 11 of 11 | 2.0 |
| Granite 4.0 350M | 3 of 11 | 1.0 |

Granite carries on the prompt's `Question:` and `Answer:` pattern and
writes answers of its own; `parseSuggestions` drops them. A suggestion
can be a question the documents do not answer: DocQA then declines it,
as it should.

### Types from the contract: `lib/docqa-api.ts`

`lib/docqa-api.ts` is made from `../openapi.json` by openapi-typescript;
never edit it by hand. `lib/docqa.ts` gives the server a client typed by
it, `docqaClient()` (openapi-fetch), so TypeScript checks every path,
body and field the page reads against the contract. `lib/types.ts`
names the replies the page uses.

```bash
npm run contract         # make lib/docqa-api.ts again from openapi.json
npm run contract:check   # fails when lib/docqa-api.ts is out of date
```

The generator lives in `codegen/`, a small project with its own
`package.json` and lock file: openapi-typescript needs TypeScript 5's
compiler API, which TypeScript 7 does not have. It runs with
`--default-non-nullable false`, so a request field with a default, such
as `model` in `POST /ask`, stays optional. After a change to the API,
run `uv run docqa contract write` in `python/`, then `npm run contract`
here, and commit both files.

```bash
npm run typecheck   # next typegen, then tsc
npm test            # node:test, stand-ins for DocQA and the providers
npm run build
```

## Open models: licences, sizes, quality

DocQA uses 31 open-weight models: the ones that answer, judge,
embed, rerank, describe pictures and search pages, the one the web
page suggests questions with, two it measured answers with, two it
compares fine-tuning with, two small rerankers it trains, three GGUF
copies an inference server runs (see "A model server"), and three
teachers for the placer.
`python/src/docqa/models.py` lists each of them with its role, the
licence tag its Hugging Face card gives and the number of weights in
its files, checked on 28 to 30 December 2026.

```bash
uv run docqa models
uv run docqa models --hub
```

`docqa models` prints the list, with the size of each model's 16-bit
files (two bytes a weight), and stops with an error on a licence
nobody has reviewed. `--hub` also asks Hugging Face for each model's
licence and size today, with no key, and stops where they differ from
the list: run it before adding or upgrading a model.

`tests/test_models.py` finds every model name in quotes in DocQA's
Python and TypeScript code and fails when one is missing from the
list, when a listed one is no longer used in the code or in
`evals/models/`, or when a licence is neither permissive
(`apache-2.0`, `mit`) nor reviewed. A review is a
sentence in the entry that says what the licence asks and why DocQA's
use is fine: `vidore/colpali-v1.3-hf` has one, because it is built on
PaliGemma and keeps the Gemma Terms of Use. A converted copy whose
card names no licence, such as `onnx-community/Qwen3-0.6B-ONNX`, takes
the licence of the model it was made from.

### Comparing two answer models

```bash
uv run docqa eval ../evals/questions.json --local --rerank --model Qwen/Qwen3-0.6B --save ../runs-0.6b.json
uv run docqa swap ../evals/models/qwen3-1.7b.json ../runs-0.6b.json
```

`--model` answers with another open model, by its Hugging Face name,
and `--save` writes each case's three results to a file. `docqa swap`
reads two such files, the model in use first, and prints for the
answers given the case's passages and for the whole pipeline: how
many each got right, how many cases the second fixed and broke, the
sign test's chance and the 95% interval of the change, from a paired
bootstrap. `eval --rerank` reads the reranker's scores that `docqa
compare` saves, so a second run reads no pair again and does not load
the reranker.

`evals/models/` keeps four 16-bit runs, measured on 28 and 29 December 2026
on a 16 GB MacBook Pro (M2 Pro), on its processor, in bfloat16 with
greedy decoding, while other programs used most of its memory, so the
minutes are long. A test checks that each run asked exactly the
questions in `evals/questions.json`; when the questions change, measure
the runs again.

| Model | Billion weights | GB at 16 bits | Right, given | Right, whole | Minutes |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3-0.6B` | 0.75 | 1.50 | 26 of 49 | 23 of 49 | 6.3 |
| `allenai/OLMo-2-0425-1B-Instruct` | 1.48 | 2.97 | 25 of 49 | 28 of 49 | 11.8 |
| `ibm-granite/granite-4.0-1b` | 1.63 | 3.26 | 35 of 49 | 35 of 49 | 11.6 |
| `Qwen/Qwen3-1.7B` | 2.03 | 4.06 | 44 of 49 | 42 of 49 | 20.6 |

Against Qwen3 1.7B, every other model's 95% interval is below zero on
both measures: DocQA keeps it as the default. DocQA's three local
judges, Qwen3 4B Instruct, Phi-4-mini-instruct and Granite 4.2 3B, are
7 to 8 GB at 16 bits; on the same machine a run with Phi-4-mini
answered one question in ten minutes, its memory moved to the disk, and
was stopped.

## Quantisation

A quantised model keeps each weight in 8 or 4 bits instead of 16. A
group of 128 weights of one row is stored as small whole numbers and
one 16-bit scale: the largest weight of the group, by size, divided
by 127 for 8 bits or by 7 for 4 bits. A weight comes back as its
whole number times the scale. `python/src/docqa/quantise.py` does
this to every linear layer of a local model and leaves the embedding
table and the output layer in 16 bits.

```bash
uv run docqa quantise --model Qwen/Qwen3-1.7B
uv run docqa eval ../evals/questions.json --local --rerank --model Qwen/Qwen3-1.7B --bits 4 --save ../runs-4bit.json
uv run docqa swap ../evals/models/qwen3-1.7b.json ../runs-4bit.json
```

`docqa quantise` loads a model, rounds its weights three ways and
prints the memory its weights would take in 16 bits, in 8 and 4 bits
with groups of 128, and in 4 bits with one scale for a whole row,
with how far rounding moved a weight. It writes nothing. `eval
--bits 8` or `--bits 4` answers with the rounded weights; `--group`
sets how many weights share a scale, and `--group 0` gives one scale
a row. The saved file records how the weights were kept, and `docqa
swap` prints it beside each model's name.

The rounding is simulated: each weight is rounded and then turned back
into a 16-bit number, so the model answers with the values a quantised
file holds, give or take bfloat16's last digit, but PyTorch still
keeps 16 bits a weight here. The memory is counted from the weights
and scales, not taken from the process. A tool that keeps the small
numbers, such as llama.cpp's GGUF files, saves it for real.

The 16-bit size `docqa quantise` prints counts a table that two
layers share once; `docqa models` prints the size of the files, which
store such a table twice. That is why Qwen3 1.7B is 3.44 GB here and
4.06 GB there.

`evals/models/` keeps seven quantised runs beside the four 16-bit ones,
measured on 29 December 2026 on the same machine, with groups of 128 unless
the table says otherwise. The memory is what `docqa quantise` counts for
the weights. The change is the right answers given the passages, against
the same model in 16 bits, with its 95% interval from `docqa swap`.

| Run | Weights | GB | Right, given | Right, whole | Change, given | Minutes |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3-1.7b-8bit` | 8 bits | 2.05 | 44 of 49 | 43 of 49 | +0.00 (+0.00 to +0.00) | 13.2 |
| `qwen3-1.7b-4bit` | 4 bits | 1.35 | 36 of 49 | 31 of 49 | -0.16 (-0.29 to -0.04) | 16.6 |
| `qwen3-1.7b-4bit-row` | 4 bits, one scale a row | 1.33 | 13 of 49 | 24 of 49 | -0.63 (-0.78 to -0.49) | 17.4 |
| `granite-4.0-1b-8bit` | 8 bits | 1.86 | 35 of 49 | 34 of 49 | +0.00 (-0.08 to +0.08) | 15.7 |
| `granite-4.0-1b-4bit` | 4 bits | 1.15 | 25 of 49 | 32 of 49 | -0.20 (-0.37 to -0.06) | 10.4 |
| `olmo-2-1b-8bit` | 8 bits | 1.91 | 26 of 49 | 27 of 49 | +0.02 (+0.00 to +0.06) | 12.5 |
| `olmo-2-1b-4bit` | 4 bits | 1.38 | 15 of 49 | 17 of 49 | -0.20 (-0.35 to -0.08) | 6.4 |

In 8 bits no family changed in a way 49 cases can show. In 4 bits, rounded
to the nearest step as `quantise.py` does, every family answered clearly
fewer right given its passages, and one scale a row was far worse still.
Makers' 4-bit files use better methods than plain rounding, such as
quantisation-aware training: measure such a file with `docqa swap` before
trusting it.

## Will it fit?

A model needs memory for its weights, held once, and for its context:
the key and the value it keeps for every token of every conversation it
is in, in every layer. `python/src/docqa/fit.py` works both out from the
model's `config.json` and downloads no weights:

```bash
uv run docqa fit --model Qwen/Qwen3-1.7B --free 10 --users 4
uv run docqa speed --users 1 2 4 8
```

`docqa fit` prints the sum and how many conversations fit beside the
weights, and stops with an error when the model does not fit in `--free`
GB. `--tokens` is the length of one conversation, question, passages and
answer together (800 by default: over `evals/questions.json` DocQA's
prompt and answer are about 480 tokens on average and at most 930);
`--bits 8` and `--bits 4` count the weights as `docqa quantise` does. The
sum covers models whose every layer keeps every token. Newer models mix
in layers that keep only the last tokens, or a summary of a fixed size,
and some, such as DeepSeek-V3, compress the keys and values
(`kv_lora_rank`). `docqa fit` refuses those with the reason instead of
printing a wrong number.
Leave some memory free beside the sum: a run also needs room for its
own working numbers.

`docqa speed` answers one prompt for one user, then for several at once,
and prints the seconds to the first token, the tokens a second each user
sees and the tokens a second for all of them, and the memory the
conversations really took. On 29 December 2026, on a 16 GB MacBook Pro (M2
Pro) with other programs running:

| Model | At once | First token | Each | Together | Context |
| --- | --- | --- | --- | --- | --- |
| Qwen3 1.7B | 1 | 0.3 s | 39.8 | 39.8 | 0.04 GB |
| Qwen3 1.7B | 4 | 1.2 s | 34.4 | 137.7 | 0.16 GB |
| Qwen3 1.7B | 16 | 4.5 s | 16.7 | 267.9 | 0.62 GB |
| Granite 4.0 1B | 1 | 0.4 s | 38.4 | 38.4 | 0.03 GB |
| Granite 4.0 1B | 4 | 1.2 s | 33.4 | 133.7 | 0.11 GB |
| Granite 4.0 1B | 16 | 5.0 s | 16.8 | 269.5 | 0.45 GB |
| OLMo 2 1B | 1 | 0.3 s | 52.3 | 52.3 | 0.04 GB |
| OLMo 2 1B | 4 | 0.9 s | 44.6 | 178.6 | 0.17 GB |
| OLMo 2 1B | 16 | 3.3 s | 19.0 | 304.2 | 0.68 GB |

Each and together are tokens a second, on the Mac's graphics part, with 40
tokens written for each user. On the processor (`--device cpu`), Qwen3 1.7B
wrote 18.1 tokens a second for one user and 41.8 for four, and four users
waited 15.3 seconds for their first token.

## A model server: `--server`

An inference server is a program that holds a model and answers over
HTTP. DocQA can ask one instead of loading the model with PyTorch. Any
server that speaks OpenAI's chat completions and embeddings API works;
DocQA was measured with llama.cpp 1.2.0 (`llama-server`, port 9931) and
tried with Ollama 0.40.26 (port 11434):

```bash
llama-server -hf ggml-org/Qwen3-1.7B-GGUF:Q4_K_M -c 4096 --cors-origins localhost
```

```bash
uv run docqa speed --server http://127.0.0.1:9931
uv run docqa eval ../evals/questions.json --rerank --server http://127.0.0.1:9931 --save ../runs-server.json
uv run docqa swap ../evals/models/qwen3-1.7b.json ../runs-server.json
```

`python/src/docqa/server.py` does the asking, through OpenAI's SDK with
the server's address and a fixed word for a key, so a real
`OPENAI_API_KEY` is never sent there. It asks for no thinking and
temperature 0, and stops with a line that says what to do when no server
answers, when the model is still loading, or when a model spent all its
tokens thinking. `eval --server` saves the name the server gives its
model; the server, not DocQA, chooses the model and its bits.

`-c 4096` is the context the server reserves memory for. Without it,
llama.cpp 1.2.0 reserves the longest the model allows when it fits: 40,960
tokens for Qwen3 1.7B, and the same 1.3 GB file then took 6.0 GB instead
of 1.8 GB. DocQA's longest prompt and answer need under 1,000 tokens.
`--cors-origins localhost` keeps the web pages open in your browser from
asking the server: by default it answers any of them.

`evals/models/` keeps three runs of the makers' and llama.cpp's own
Q4_K_M files, measured on 29 December 2026 on the same machine as the
runs above. The change is against the same model in 16 bits in PyTorch,
so it holds both the bits and the program.

| Run | GB of the file | Right, given | Right, whole | Change, given | Change, whole |
| --- | --- | --- | --- | --- | --- |
| `qwen3-1.7b-q4-k-m` | 1.28 | 46 of 49 | 43 of 49 | +0.04 (-0.04 to +0.12) | +0.02 (-0.06 to +0.12) |
| `granite-4.0-1b-q4-k-m` | 1.02 | 32 of 49 | 28 of 49 | -0.06 (-0.20 to +0.06) | -0.14 (-0.29 to -0.02) |
| `olmo-2-1b-q4-k-m` | 0.94 | 24 of 49 | 23 of 49 | -0.02 (-0.12 to +0.06) | -0.10 (-0.22 to +0.00) |

Granite was run with `-ngl 36`. With every layer on a Mac's graphics
part, llama.cpp 1.2.0 wrote `8888...` for every question, 0 of 49 right
(ggml-org/llama.cpp issue 33854, open on that day); with the first
five layers on the processor it answers (llama.cpp counts the output step
as one of the 36).

One answer of 40 tokens to a DocQA prompt, one user, Q4_K_M files,
from `docqa speed --server`, the middle of three runs:

| Model | Where | First token | Tokens a second |
| --- | --- | --- | --- |
| Qwen3 1.7B | graphics part | 0.2 s | 106.5 |
| Qwen3 1.7B | processor (`-ngl 0`) | 0.7 s | 74.0 |
| Granite 4.0 1B | graphics part, `-ngl 36` | 0.3 s | 87.5 |
| OLMo 2 1B | graphics part | 0.1 s | 154.7 |

### Many users at once: `docqa load`

```bash
uv run docqa load                              # 20 users, one more every 0.5 s
uv run docqa load --every 0.25 --each          # faster, and every user's times
```

`docqa load` sends the server at `--server` (default
`http://127.0.0.1:9931`) one question of `evals/questions.json` per user,
each with the passages that answer it, and never waits for one answer
before it sends the next question. It prints how long the middle user and
the slowest one waited for the first token and for the whole answer. It
tells llama.cpp to read every prompt whole, so a second run does the same
work; vLLM keeps the start of prompts it has read, so its second run is
faster.

Measured on 29 December 2026 on an M2 Pro with 16 GB, llama.cpp 1.2.0,
Q4_K_M files, 20 users, one more every 0.5 s. `-np 1` gives the server one
slot, `-nocb` turns continuous batching off, and with neither the server
picks four slots that share the context of `-c`:

| Model | Settings | First token, middle and slowest | Whole answer, middle and slowest | Tokens a second together |
| --- | --- | --- | --- | --- |
| Qwen3 1.7B | `-c 4096 -np 1` | 3.2 s, 5.3 s | 4.1 s, 6.2 s | 82 |
| Qwen3 1.7B | `-c 4096 -nocb` | 1.7 s, 3.1 s | 2.5 s, 4.3 s | 98 |
| Qwen3 1.7B | `-c 4096` | 0.3 s, 0.8 s | 1.8 s, 4.9 s | 112 |
| Granite 4.0 1B, `-ngl 36` | `-c 4096 -np 1` | 1.6 s, 3.0 s | 1.8 s, 3.4 s | 29 |
| Granite 4.0 1B, `-ngl 36` | `-c 4096` | 1.2 s, 1.7 s | 2.7 s, 5.4 s | 31 |
| OLMo 2 1B | `-c 4096 -np 1` | 0.3 s, 0.9 s | 0.7 s, 1.3 s | 75 |
| OLMo 2 1B | `-c 4096` | 0.2 s, 0.2 s | 0.3 s, 2.2 s | 75 |

The same 20 users twice as fast, one more every 0.25 s, Qwen3 1.7B:

| Settings | First token, middle and slowest | Whole answer, middle and slowest | Tokens a second together |
| --- | --- | --- | --- |
| `-c 4096` (4 slots) | 2.3 s, 4.3 s | 4.0 s, 6.5 s | 119 |
| `-c 8192 -np 8 -kvu` | 1.0 s, 1.9 s | 3.2 s, 7.6 s | 146 |
| `-c 16384 -np 16 -kvu` | 0.3 s, 1.4 s | 3.9 s, 8.1 s | 152 |

More slots need more context: `-c 4096 -np 16` refuses DocQA's prompts
(256 tokens for each slot), and with `-kvu` as well the slots share the
4,096 tokens, run out, and every answer in progress ends with `Context
size has been exceeded`.

### The API in front of a model server: `docqa serve --server`

```bash
uv run docqa serve --server http://127.0.0.1:9931
```

Without `--server`, `docqa serve` loads the local model itself and writes
one local answer at a time. With it, the inference server writes them,
several at once. The API answers only under the name of the model the
server runs: a converted copy counts as the model it was made from
(`copy_of` in `models.py`), and a request for another local model gets
503. The model server stays on `127.0.0.1` and checks nobody; the API in
front of it checks the token.

### A served embedding model: `docqa vectors`

```bash
llama-server -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 --embedding -c 8192 --cors-origins localhost
```

```bash
uv run docqa vectors ../evals/questions.json
```

`docqa vectors` embeds the cases' questions and DocQA's children twice,
with sentence-transformers in PyTorch and with the server, and prints how
alike the two sets are and what recall@3 each pair of them gives. Run it
before you mix vectors of two programs in one index. On 29 December 2026
the 8-bit file's vectors had a cosine of at least 0.9994 with PyTorch's
32-bit ones, and every mix found the same 44 of 49. With `--pooling
mean`, the wrong setting for this model, the server found 13 of 49 and
printed no error.

The server embeds exactly the text it gets. sentence-transformers adds
Qwen3-Embedding's question prompt by itself; `docqa vectors` puts the
same prompt in front of each question it sends, and shows what leaving
it out does.

## With no internet: `--offline`

DocQA can read documents, search and answer with no connection to another
computer. Run each step once with the internet on, so its model is in
Hugging Face's cache, then check and switch:

```bash
uv run docqa ready --server http://127.0.0.1:9931
uv run docqa --offline ask "How long will a pickup point keep my parcel?" --rerank --server http://127.0.0.1:9931
uv run docqa --offline eval ../evals/questions.json --rerank --server http://127.0.0.1:9931
```

`docqa ready` looks for every model DocQA loads by itself, and stops with
an error when one is missing or a download broke off. `--offline` goes
before the command. `python/src/docqa/offline.py` then does three things:

- it sets `HF_HUB_OFFLINE`, so Hugging Face's libraries read their cache and
  do not ask the Hub for a newer file, as they do otherwise even when the
  file is here;
- it adds an audit hook, which Python calls before it looks up a name or
  opens a connection, and which refuses every address but this computer's;
- it refuses a hosted model before its SDK tries, waits and tries again.

The hook sees only connections Python opens. PostgreSQL's driver opens its
own in C, so `database.py` checks the database's address by itself, and an
inference server is a program of its own: start it with its own `--offline`
(llama.cpp has one). To be sure of the whole computer, turn its network
off and run the eval again.

Measured on 29 December 2026 on a 16 GB MacBook Pro (M2 Pro), with every
connection to another computer blocked by macOS itself, for DocQA and for
llama.cpp 1.2.0. Each score is the same as with the network on:

| Model, Q4_K_M | Right, given | Right, whole |
| --- | --- | --- |
| Qwen3 1.7B | 46 of 49 | 43 of 49 |
| Granite 4.0 1B, `-ngl 36` | 34 of 49 | 30 of 49 |
| OLMo 2 1B | 24 of 49 | 23 of 49 |

Without `--offline`, on the same blocked network, one `docqa ask --rerank`
took 3 minutes 30 seconds instead of 26 seconds, because Hugging Face's
library tried again and again before it used the files it had.

## What a month costs: `docqa cost`

```bash
uv run docqa cost --questions 20000 --computer 800 --watts 65 --kwh 0.18 --hours 4 --hour-price 50
uv run docqa cost --questions 20000 --rent 0.69
```

`docqa cost` prices a month of DocQA's questions on three hosted models and
on your own server: the computer (bought, shared over `--months`, or rented
by the hour), its electricity and the hours a person gives it. It prints
from how many questions a month your own server costs less, and the most it
can answer. A question is 400 tokens read
and 80 written unless `--read` and `--written` say otherwise: the average of
`docqa eval --rerank` with Qwen3 1.7B, after a search, on 29 December 2026.
Prices were read on each provider's pricing page on 29 December 2026
(`PRICES` in `python/src/docqa/cost.py`); they change, so read the pages
again before you decide.

Calls to OpenAI's Responses API and Google's Interactions API are sent with
`store=False`: without it, OpenAI keeps each response for at least 30 days
and Google for 55 (1 on the free tier), for a feature DocQA does not use.

## Fine-tuning: what it changes, and `docqa teach`

```bash
uv run docqa teach ../evals/teach.json --each
uv run docqa teach ../evals/teach.json --each --passages --rounds 3
```

`docqa teach` fine-tunes a small open model on facts from the documents,
on this computer, and counts what that changes. `evals/teach.json` holds
24 facts to teach, each with three training questions, a differently
worded test question, the answer and a later version of its document,
and 24 facts of the same documents that are never taught. Every training
answer has one shape: a short line that ends with `(Source: file)`.

After every round the model answers the 48 test questions with nothing
else in the prompt. At the end it answers them with the passage in the
prompt, and the 24 taught ones once more with the passage after its
document changed. The same questions go to the untrained model with an
instruction and three examples in the prompt (`EXAMPLES` in
`python/src/docqa/teach.py`), so training is always compared with a
prompt. `--passages` puts the passage into every training question.
`--model` trains another model, `--rounds` and `--layers` set how long
and how much of it, and `--each` prints the answers. Nothing is saved.

Only the last 8 layers are trained, on the processor and in 32 bits: a
step of training is too small a change for 16-bit weights, and macOS
stops a program that trains on the graphics part of the chip while the
screen needs it. Measured on 29 December 2026 on a 16 GB MacBook Pro
(M2 Pro) with other programs open; of 48 or 24 answers, after the last
round:

| Model | How | Shape, question alone | Taught, alone | Never taught, alone | Right with the passage, of 48 | New fact after a change, of 24 | Old fact, of 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B | three examples in the prompt | 47 | 1 | 1 | 40 | 17 | 0 |
| | trained on the question alone, 5 rounds | 47 | 19 | 0 | 39 | 11 | 10 |
| | trained with the passage, 3 rounds | 0 | 0 | 0 | 47 | 23 | 1 |
| Granite 4.0 350M | three examples in the prompt | 46 | 3 | 1 | 37 | 15 | 0 |
| | trained on the question alone, 5 rounds | 48 | 20 | 1 | 26 | 1 | 21 |
| | trained with the passage, 3 rounds | 0 | 1 | 1 | 36 | 19 | 1 |
| SmolLM2 360M | three examples in the prompt | 45 | 0 | 0 | 38 | 15 | 0 |
| | trained on the question alone, 5 rounds | 47 | 15 | 1 | 38 | 15 | 2 |
| | trained with the passage, 3 rounds | 0 | 0 | 0 | 41 | 23 | 0 |

In all three, one round teaches the shape, the facts need many, and facts
that were not in the training never come. Trained on the question alone,
a model can go on saying the old fact with the new passage in front of
it: 10, 21 and 2 of 24. Trained with the passage, it says the new one more
often than the untrained model does. That is still not always better than
a prompt: Granite answered 36 of 48 with the passage, against 37 for the
untrained model with three examples. And the gain can stay with the
taught facts: on the 24 that were never taught, with the passage in the
prompt, Qwen3 went from 22 to 23, but Granite fell from 22 to 13 and
SmolLM2 from 23 to 17. The passage here is always the right
one and the only one, so these are not `docqa eval` scores.

One run took 7 to 10 minutes and up to 8 GB of memory with Qwen3 0.6B.

`--found 3` replaces the one right passage with the first three that
DocQA's search finds (E5 and the reranker), in the training questions and
in the prompts. The search has the right passage among its three for 47 of
the 48 questions. Measured on 30 December 2026, `--passages --found 3
--rounds 3`, one run each:

| Model | How | Taught, of 24 | Never taught, of 24 | New fact after a change, of 24 | Old fact, of 24 |
| --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B | three examples in the prompt | 17 | 19 | 15 | 1 |
| | trained | 22 | 19 | 19 | 2 |
| Granite 4.0 350M | three examples in the prompt | 10 | 19 | 6 | 1 |
| | trained | 23 | 13 | 20 | 2 |
| SmolLM2 360M | three examples in the prompt | 8 | 12 | 6 | 0 |
| | trained | 20 | 15 | 14 | 3 |

A run takes 8 to 18 minutes: the prompts are three times as long, and the
first run also writes context lines and vectors for the documents.

## Examples to learn from: `docqa examples` and `docqa baseline`

```bash
uv run docqa examples ../training/places.json --test ../evals/questions.json ../evals/held_out.json ../evals/several.json ../evals/sql.json ../evals/sql_held_out.json ../evals/both.json
uv run docqa baseline ../training/places.json --test ../evals/questions.json ../evals/held_out.json ../evals/several.json ../evals/sql.json ../evals/sql_held_out.json ../evals/both.json
```

`training/places.json` holds 370 questions with the place their answer is
in, to teach a small model what `where.py` asks Qwen3 1.7B with a prompt.
They live apart from `evals/`: a question is learned from or tested with,
never both. Each has a `group`, what it is about, and a `writer`.

- 165 of the 215 text questions are DocQA's own synthetic ones
  (`evals/synthetic.json`), written by Qwen3 1.7B from the documents.
- 48 of the 108 table questions were drafted by Qwen3 1.7B, Granite 4.0
  1B and OLMo 2 1B from a description of the shop's three tables, eight
  questions for each of five topics.
- The rest, all 47 questions that need both places included, were written
  by hand.

`training/places_drafts.json` keeps all 398 questions the models wrote,
with the place each was asked for and the decision a reader made. Of
the 94 lines drafted for both places, 40 were not questions and none of
the other 54 needs both. The hand questions were written by someone who
had read the test; the near-copies were taken out, but a likeness of style
may be left.

`docqa examples` counts the examples and finds repeats, questions with two
places, and near-copies of the test by the limits of `docqa cases` (0.6 by
words, 0.9 by meaning, with Granite's vectors). It exits with 1 when it
finds any; `--each` prints the copies. It cannot tell whether a label is
right. A fifth of every place is kept back to choose between training runs
(the validation part), always whole groups.

`docqa baseline` decides every test question's place in four simple ways
and with the prompt. The two classifiers are scikit-learn's logistic
regression, one on the question's words (TF-IDF), one on its E5 vector.
Measured on 29 December 2026 on 131 test questions; gained and lost are
against the prompt, chance is a two-sided sign test:

| Way | Right, of 131 | Tables, of 30 | Text, of 89 | Both, of 12 | Gained | Lost | Chance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| always text | 89 | 0 | 89 | 0 | 4 | 24 | 0.000 |
| "how many" or "how much" means tables | 102 | 23 | 79 | 0 | 11 | 18 | 0.265 |
| words | 121 | 25 | 88 | 8 | 19 | 7 | 0.029 |
| vectors | 119 | 25 | 85 | 9 | 19 | 9 | 0.087 |
| the prompt, Qwen3 1.7B | 109 | 15 | 85 | 9 | | | |

A fine-tuned placer has to beat 121, not 109. Learned from the drafts as
the models labelled them, the classifier of words gets 116 right, 1 of 12
for both, although it gets 67 of the 75 drafts kept back right: a kept-back
part with the same wrong labels cannot show them. `--no-balance` counts
every mistake the same, however few examples its place has.

A total hides a rare place. Learned with only some of the 39 questions for
both (the average of 30 random draws, or all 39), the classifier of words
gets right:

| Questions for both | Every mistake counts the same: all of 131 | both, of 12 | Balanced: all of 131 | both, of 12 |
| --- | --- | --- | --- | --- |
| 5 | 118 | 0 | 119 | 1 |
| 10 | 118 | 0.5 | 120 | 3 |
| 20 | 121 | 4 | 122 | 6 |
| 39 | 121 | 7 | 121 | 8 |

Kept-back questions whose siblings were learned from flatter a classifier:
with the 370 questions cut into five parts by question, three times over,
the two classifiers get 88 and 89 % of the kept-back questions right, by
group 86 and 86 %. On an M2 Pro the classifier of words learns in 8 ms.

## A tuned placer: `docqa tune`

```bash
uv run docqa tune ../training/places.json --save ../documents/.docqa/placer
uv run docqa baseline ../training/places.json --adapter ../documents/.docqa/placer --each --test ../evals/questions.json ../evals/held_out.json ../evals/several.json ../evals/sql.json ../evals/sql_held_out.json ../evals/both.json
```

`docqa tune` trains Qwen3 0.6B with LoRA (PEFT) on the 297 examples that
`split()` leaves to learn from. The model reads the question alone, with no
prompt, and answers with the place. Its own 596 million weights stay as they
are; the adapter has 1.15 million and is a file of 4.6 MB. After every round
the command prints the loss on both parts and the right answers on the 73
kept back, and `--save` keeps the best round. `--rank`, `--rate`, `--rounds`,
`--seed` and `--model` change the rest. On an M2 Pro six rounds take about
four minutes and up to 6 GB of memory.

Measured on 30 December 2026, the best round of each run by the questions
kept back; the settings were chosen by those questions, not by the test:

| Run | Kept back, of 73 | Test, of 131 | Tables, of 30 | Text, of 89 | Both, of 12 |
| --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B with the prompt, not trained | 43 | 89 | 0 | 89 | 0 |
| Qwen3 0.6B tuned (rank 8, rate 2e-4, seed 0) | 65 | 117 | 26 | 81 | 10 |
| the same, seed 1 | 66 | 120 | 25 | 83 | 12 |
| the same, seed 2 | 66 | 123 | 27 | 84 | 12 |
| Granite 4.0 350M tuned | 63 | 119 | 25 | 83 | 11 |
| SmolLM2 360M tuned | 55 | 96 | 30 | 62 | 4 |
| words, the number to beat | 61 | 121 | 25 | 88 | 8 |

So no tuned model clearly beats the classifier of words, and DocQA kept its
prompted placer until every placer was compared (below). Rank 2, 8 and 32 get 65, 65 and 66 of the 73; a rate of
2e-5 gets 62 after six rounds, and 2e-3 its best 65 after the first.

One mistake has a cause: all 14 examples without a question mark are for the
tables, so the tuned model sends five short searches of the text, such as
"gift card expiry", to the tables. With a question mark added, four of the
five go to the text; two other short searches go there without one. The
kept-back part comes from the same examples and cannot show it.

## A teacher for the placer: `docqa exam`, `docqa write`, `docqa mark`

```bash
llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M -c 8192 -np 4 --cors-origins localhost
uv run docqa exam ../training/places.json --each
uv run docqa write ../training/places.json --out ../drafts.json
uv run docqa mark ../drafts.json --examples ../training/places.json --out ../more.json --test ../evals/questions.json ../evals/held_out.json ../evals/several.json ../evals/sql.json ../evals/sql_held_out.json ../evals/both.json ../evals/short.json
uv run docqa tune ../training/places.json --more ../training/places_teacher.json --rounds 3 --save ../documents/.docqa/placer
```

A big model writes more examples for the small placer: distillation, with
labels rather than probabilities. The three commands need a server
(`--server`); nobody has to run them, because what they gave is in the
repository: `training/teacher_drafts.json` has every draft with the place it
was written for, the place it got and what was decided, and
`training/places_teacher.json` has the kept ones as examples.

- `docqa exam` asks the teacher where the 370 labelled questions are answered.
  Its prompt (`distill.RULE`) was improved on 120 of the 297 examples the
  small model learns from, never on the 73 kept back.
- `docqa write` asks for two questions about each passage and ten about each
  subject of the tables, once as full questions and once as short searches.
  Questions for both places are two finished ones joined. It writes nothing
  about a subject of the kept-back questions.
- `docqa mark` asks for each draft's place without saying what it was written
  for, and keeps a draft only when the two agree, it is new, and it is no
  near-copy of a test or kept-back question.

The exam on 30 December 2026, all three in 4 bits (Q4_K_M) with one prompt
that was written from Qwen3's mistakes:

| Teacher | Right, of 370 | Tables, of 108 | Text, of 215 | Both, of 47 |
| --- | --- | --- | --- | --- |
| Qwen3 8B | 349 | 99 | 203 | 47 |
| Granite 4.2 8B | 323 | 102 | 177 | 44 |
| Ministral 3 8B | 351 | 100 | 208 | 43 |

All three licences are Apache 2.0, which puts no limit on what the answers
are used for. A hosted model's terms may: read them first.

Of 926 drafts, 697 were kept, 124 were near-copies of a question used for
checking, in 81 the two places differed, and 24 were there already. 200 kept
ones read by hand had no wrong place; about 60 of the 81 thrown out were
right, so the second look is strict.

### What more examples are worth: `docqa few`

```bash
uv run docqa few ../training/places.json --more ../training/places_teacher.json --test ../evals/questions.json ../evals/held_out.json ../evals/several.json ../evals/sql.json ../evals/sql_held_out.json ../evals/both.json
uv run docqa few ../training/places.json --more ../training/places_teacher.json --test ../evals/short.json
```

`docqa few` trains the classifier of words on a few of the 297 examples, the
mean of 20 draws, alone and with the teacher's 697:

| Own examples | Kept back, of 73 | With the teacher | Test, of 131 | With the teacher | Short, of 46 | With the teacher |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 48 | 53 | 100 | 116 | 30 | 43 |
| 30 | 54 | 54 | 108 | 116 | 34 | 43 |
| 60 | 56 | 56 | 113 | 117 | 37 | 43 |
| 120 | 58 | 58 | 118 | 120 | 39 | 43 |
| 297 | 61 | 61 | 121 | 122 | 43 | 44 |

`evals/short.json` holds 46 short searches with no question mark, 28 for the
text and 18 for the tables, written by hand before any model saw them: the 131
test questions had shown that the tuned placer sends such searches to the
tables, so they can no longer judge the repair.

The tuned models, best round by the kept-back questions; 6 rounds on the 297
examples, 3 on 994:

| Model, seed | Learned from | Kept back, of 73 | Test, of 131 | Short, of 46 |
| --- | --- | --- | --- | --- |
| Qwen3 0.6B, 0 / 1 / 2 | the 297 | 65 / 66 / 66 | 117 / 120 / 123 | 33 / 38 / 43 |
| Qwen3 0.6B, 0 / 1 / 2 | and the teacher's | 63 / 64 / 67 | 118 / 123 / 119 | 41 / 43 / 39 |
| Granite 4.0 350M, 0 | the 297 | 63 | 119 | 39 |
| Granite 4.0 350M, 0 | and the teacher's | 64 | 108 | 40 |
| SmolLM2 360M, 0 | the 297 | 55 | 96 | 18 |
| SmolLM2 360M, 0 | and the teacher's | 60 | 118 | 36 |

The teacher itself, with its prompt, gets 118 of the 131 and 40 of the
46: the student does about as well as its teacher, not much better.
Trained on the teacher's examples alone, Qwen3 0.6B gets 98 and 105 of
the 131 (seeds 0 and 1). With only 30 examples of its own it gets 116
and 111 of the 131 and 33 and 28 of the 46; with the teacher's as
well, 105 and 103, and 41 and 33. So the teacher helps the classifier
of words with few examples and a weak student, changes little for a
good student with 297 examples, and can harm one with 30. The placer
stayed as it was until every placer was compared (below).

## Tuned search models: `docqa pairs`, `docqa tune-search`, `docqa tune-reranker`

```bash
uv run docqa pairs ../training/search_pairs.json --each
uv run docqa tune-search ../training/search_pairs.json --cases ../evals/questions.json ../evals/synthetic.json
uv run docqa tune-search ../training/search_pairs.json --cases ../evals/questions.json ../evals/synthetic.json --model intfloat/multilingual-e5-small --rate 2e-5 --scale 100
uv run docqa tune-reranker ../training/search_pairs.json --cases ../evals/questions.json ../evals/synthetic.json
```

Both models of search can learn from DocQA's own documents. The examples are
pairs: a question and the passage that answers it. `docqa write` made them
already, because the teacher writes each question about a passage.

- `docqa pairs --make DRAFTS --test CASES…` turns the drafts into
  `training/search_pairs.json`: 397 questions, without the ones about a
  heading several passages share, repeats and near-copies of a test question.
  bge-reranker-v2-m3 scores each question with its own passage and with E5's
  first ten.
- Without `--make`, `docqa pairs` loads no model and prints what those scores
  say: for 96 questions the own passage does not answer (under 0.1), and 118
  of the other 301 are answered by another passage, too (over 0.5). A person
  who read 40 of the 96 would have kept 12.
- `docqa tune-search` trains every weight of an embedding model with in-batch
  negatives: a question's own passage should be nearer than the passages of
  the other 31 questions in its batch. A passage that answers the question too
  is left out of the comparison. It trains on the processor: 12 s a round for
  Granite and 25 s for E5 on an M2 Pro.
- `docqa tune-reranker` trains a small reranker on each question with its own
  passage and the five others E5 puts nearest, by labels (1 and 0) or by the
  big reranker's scores (`--by scores`).

Both commands print how search finds the cases before and after every round.
`new` counts the cases about passages with no question among the pairs. `old
passage vectors` asks the trained model for the question only: after training,
every passage needs a new vector.

Found in the first three, of the 225 tuning cases, after two rounds, seeds 0,
1 and 2 (30 December 2026):

| Embedding model | Not trained | 301 checked pairs | All 397 |
| --- | --- | --- | --- |
| Granite 107M | 202 | 210, 211, 210 | 211, 212, 212 |
| MiniLM (English) | 206 | 213, 209, 213 | not run |
| E5 (`--rate 2e-5 --scale 100`) | 214 | 214, 216, 216 | 215, 217, 219 |

On the 40 cases nothing was tuned on (`held_out.json`, `several.json`),
Granite goes from 37 to 37, 38 and 38, and E5 from 40 to 39 with every seed.
So training helps the weaker model, and an untrained E5 is still better than a
trained Granite.

E5 needs its own `--scale`: its card says it was trained with a temperature of
0.01, which is a scale of 100. With the default 20 and `--rate 5e-5`, it found
213 and 216 with seeds 0 and 1.

`docqa tune-reranker` prints one column more. `also right` counts the 183
passages that answer a question beside its own (over 0.5 from the big
reranker) and still score over 0.5: MRR looks at the first right passage
only and does not see a model forget the others. ms-marco-MiniLM-L6-v2 over
E5's first 30, one round, seeds 0, 1 and 2:

| Reranker | Found, of 225 | Also right, of 183 |
| --- | --- | --- |
| none: E5 alone | 214 | |
| bge-reranker-v2-m3 (DocQA's) | 223 | 183 |
| small, not trained | 215 | 172 |
| labels, checked pairs | 215, 218, 217 | 141, 156, 159 |
| labels, `--unchecked` | 215, 216, 217 | 119, 139, 140 |
| `--by scores` | 217, 218, 215 | 164, 177, 156 |

mmarco-mMiniLMv2-L12-H384-v1 (`--model`), a multilingual one of 118 million
weights, goes from 218 to 219 and from 148 to 95 (seed 0). On the 40 unused
cases the small one goes from 36 to 37 with every seed; the big one finds 39
and E5 alone 40. For one question the big one takes 3.6 s on the processor of
an M2 Pro and the small one 0.23 s.

So DocQA keeps multilingual-e5-small and bge-reranker-v2-m3, both untrained.
E5's first 30 hold a right passage for all 225 cases, so a better embedding
model has nothing to add behind the reranker. A trained reranker's scores mean
something else than bge's: set the limits of `docqa cutoffs` again before
using one.

## Every placer on the same questions: `docqa placers`

```bash
uv run docqa tune ../training/places.json --more ../training/places_teacher.json --rounds 3 --save ../documents/.docqa/placer
uv run docqa placers ../training/places.json --more ../training/places_teacher.json --test ../evals/unseen.json
uv run docqa placers ../training/places.json --more ../training/places_teacher.json --test ../evals/unseen.json --model ibm-granite/granite-4.2-3b
```

`docqa placers` lets every way DocQA has decide the place of the same
questions (`src/docqa/placers.py`):

- **not trained**: the small model of the adapter, before its training;
- **prompt**: the instruction of `where.py`, read by `--model`;
- **examples**: the same prompt with the `--shown` (4) labelled questions
  most like the question, found by E5;
- **words**: the classifier of words;
- **tuned**: the small model with the adapter of `docqa tune --save`;
- each two of the last three together: the place they agree on, or both
  places when they differ.

It counts three outcomes: the right place, both places instead (more work, the
answer is still there) and a wrong place (the answer cannot be found).

`evals/unseen.json` holds 92 questions written by hand before any model saw
them: 41 for the text, 32 for the tables and 19 for both. The 131 questions
used before had been read while the examples were written. 18 drafts were
near-copies of an older question and were replaced. The writer had read the
older test, so a likeness of style may be left.

Measured on 30 December 2026, right / both instead / wrong; every way that
learns has the same 994 examples:

| Way | Old test, 131 | Short, 46 | Unseen, 92 |
| --- | --- | --- | --- |
| always the text | 89 / 0 / 42 | 28 / 0 / 18 | 41 / 0 / 51 |
| Qwen3 0.6B, not trained | 69 / 21 / 41 | 26 / 2 / 18 | 38 / 9 / 45 |
| prompt, Qwen3 1.7B | 109 / 12 / 10 | 33 / 2 / 11 | 55 / 3 / 34 |
| examples, Qwen3 1.7B | 102 / 17 / 12 | 37 / 5 / 4 | 64 / 8 / 20 |
| examples, Granite 4.2 3B | 104 / 23 / 4 | 36 / 7 / 3 | 76 / 11 / 5 |
| words | 122 / 6 / 3 | 44 / 0 / 2 | 75 / 2 / 15 |
| tuned Qwen3 0.6B, seed 0 | 118 / 7 / 6 | 41 / 0 / 5 | 76 / 0 / 16 |
| seed 1 | 123 / 3 / 5 | 43 / 0 / 3 | 74 / 0 / 18 |
| seed 2 | 119 / 8 / 4 | 39 / 0 / 7 | 73 / 6 / 13 |

The other small models, tuned with seeds 0, 1 and 2, right of the 92: Granite
4.0 350M 70, 74, 74 (40 before the training), SmolLM2 360M 66, 67, 68 (41).

What found examples do depends on the model that reads them, right / both
instead / wrong of the 92:

| Model | Prompt | Four examples |
| --- | --- | --- |
| OLMo 2 1B | 28 / 39 / 25 | 48 / 19 / 25 |
| Granite 4.0 1B | 25 / 64 / 3 | 30 / 50 / 12 |
| Qwen3 1.7B | 55 / 3 / 34 | 64 / 8 / 20 |
| Granite 4.2 3B | 56 / 24 / 12 | 76 / 11 / 5 |
| Qwen3 4B | 69 / 20 / 3 | not run |

Two ways that must agree, of the 92 (examples with Granite 4.2 3B):

| Pair | Right | Both instead | Wrong |
| --- | --- | --- | --- |
| words + tuned, seeds 0, 1, 2 | 71, 70, 69 | 12, 14, 19 | 9, 8, 4 |
| examples + tuned, seeds 0, 1, 2 | 73, 71, 70 | 18, 19, 20 | 1, 2, 2 |
| examples + words | 70 | 21 | 1 |

One question takes the words less than a millisecond, the tuned model 0.2 s
on the processor, the prompt 0.3 s with Qwen3 1.7B, and four examples 0.4 s,
or 0.9 s with Granite 4.2 3B (M2 Pro, model loaded). `docqa ask` gives the
words all 1,067 examples, the 73 kept-back ones included: 76 / 3 / 13.

So `docqa ask --tables` lets the words decide. `--placer` takes `prompt`,
`examples`, `words` or `tuned`, or two of them, and `--placer-model` another
model for the prompt. The words learn from both files in `training/` in a few
milliseconds; `tuned` needs the adapter in `documents/.docqa/placer`.

## RAG frameworks: what the defaults choose

`python/trials/` holds what DocQA only tries out. Its libraries are in the
dependency group `trials`, which `uv sync` leaves out and
`uv run --group trials` installs.

```bash
uv run --group trials python trials/quick_rag.py \
  "How long can I send a mug back?"
```

answers from DocQA's documents with LlamaIndex, an open-source RAG
framework (MIT licence), in a dozen lines. The embedding model and the
answering model are DocQA's own (`trials/local_model.py` puts the second
one in LlamaIndex's place for a model). A second argument names another
open-weight model. Everything else is the framework's default, and

```bash
uv run --group trials python trials/look_inside.py \
  "How long can I send a mug back?"
```

prints what those defaults do, with a model that only keeps its prompts:

| Step | Default of LlamaIndex 0.14 | On DocQA's documents |
| --- | --- | --- |
| Read | Every file in the folder | Staff files and `access.toml` too |
| Cut | 1,024 tokens, overlap 200 | 10 of 17 chunks too long for E5 |
| Embed | No `query: ` or `passage: ` | E5 never reads 3,297 of 10,916 tokens |
| Find | 2 chunks | An outdated FAQ first |
| Ask | Its own prompt, with the file's path | No rule about dates, no "I don't know" |

The path is text like any other, and it can change an answer. Asked how
long a mug can be sent back, with the project in 11 different folders,
Qwen3 1.7B said 60 days nine times, which is right, and 10 working days
twice. Granite 4.0 1B always said 60 days, and OLMo 2 1B always 30 (30
December 2026).

With `--top 10` the text no longer fits in one prompt, and one question
costs three calls of the model. `--chosen` makes four of the choices by
hand: only the files everyone may read, the file's name instead of its
path, chunks of at most 300 of E5's tokens, and E5's two marks. DocQA
itself does not use a framework.

### The search step, built twice

```bash
uv run --group trials python trials/rebuild_search.py \
  --children --take 60 --rerank
```

searches the 225 tuning questions with DocQA's own search and with
LlamaIndex, and prints both scores. Both get the same passages, E5 and the
same reranker, so only the search step differs. The access rule is a filter
in LlamaIndex, applied before the search. On 30 December 2026:

| Options | Found, DocQA 223 | What it is |
| --- | --- | --- |
| none | 205 | Whole passages, LlamaIndex's default of 2 |
| `--take 10` | 214 | The same, ten taken |
| `--children --take 30 --rerank` | 222 | DocQA's own steps |
| `--children --take 60 --rerank` | 223 | The same, 60 taken, 30 passages kept |
| `--take 30 --rerank` | 223 | Whole passages, no context lines |

`--take` is LlamaIndex's `similarity_top_k`. It counts chunks, and several
chunks can lead to one passage: 30 chunks are 25 passages on average, and 16
at least. DocQA counts passages. That is the one question lost at 30. With 60
taken and the first 30 passages kept for the reranker, the first three
passages are the same as DocQA's for all 225 questions. `--changed` names the
questions that differ. `--own-chunks` lets LlamaIndex cut the files itself:
its chunks have no headings, so the labels find none of them.

The first run reads about 5,300 new pairs of question and passage with the
reranker: some minutes on a Mac, an hour or more on a processor alone. `--main`
takes only the 49 questions of `questions.json`, whose pairs the eval check has
saved already. It shows the same picture: DocQA 48, LlamaIndex 42 with no other
options, 47 with 30 chunks and 48 with 60.

DocQA keeps its own search. `decisions/search-step.md` says why, and when to
look again.

## Eval libraries: what they count

Two kinds of ready-made eval library, tried out next to DocQA's own code.

ir-measures only counts. It is in the group `trials`:

```bash
uv run --group trials python trials/score_search.py
```

scores DocQA's search on the 49 questions of `questions.json` with
`docqa.evaluate` and with the library: the same recall@3, precision@3, nDCG@3
and MRR to the fourth decimal place. The library sorts by score, the highest
first, so `--places`, which gives it the place as the score, turns every list
round: recall@3 becomes 0, with no error.

DeepEval and Ragas ask a model. Each has a metric called Faithfulness, and
each needs an environment of its own: DeepEval 4.3.7 wants an older `click`
than huggingface-hub does, and one of Ragas's packages does not install on
Python 3.14. So `trials/faithful_deepeval.py` and `trials/faithful_ragas.py`
name their packages in their first lines (inline script metadata), and `uv
run` installs them for that script alone. The scripts and DocQA only share
files, in `evals/libraries/`: `answers.json` holds 20 answers that a person
graded in `evals/grades.json`, the 9 they failed on faithful and 11 they
passed, each with the passages DocQA sent.

With a model behind llama.cpp's server:

```bash
llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M \
  -c 12288 -np 3 --reasoning off --cors-origins localhost
uv run --group trials python trials/compare_faithful.py --own
uv run trials/faithful_deepeval.py Qwen/Qwen3-4B-GGUF:Q4_K_M
uv run trials/faithful_ragas.py Qwen/Qwen3-4B-GGUF:Q4_K_M
```

Both scripts turn the library's telemetry off. The saved scores need no
model:

```bash
uv run --group trials python trials/compare_faithful.py
```

On 30 December 2026, an answer passing only when every claim passes:

| Judge (4-bit) | Scorer | Mean | Caught | Wrongly failed |
| --- | --- | --- | --- | --- |
| granite-4.2-3b | DocQA | 0.76 | 7 of 9 | 3 of 11 |
| granite-4.2-3b | DeepEval | 0.90 | 3 of 9 | 1 of 11 |
| granite-4.2-3b | Ragas | 0.76 | 6 of 9 | 4 of 11 |
| ministral-3-3b-instruct-2512 | DocQA | 0.91 | 4 of 9 | 1 of 11 |
| ministral-3-3b-instruct-2512 | DeepEval | 0.64 | 9 of 9 | 4 of 11 |
| ministral-3-3b-instruct-2512 | Ragas | 0.77 | 5 of 9 | 6 of 11 |
| qwen3-4b | DocQA | 0.92 | 4 of 9 | 0 of 11 |
| qwen3-4b | DeepEval | 0.51 | 8 of 9 | 7 of 11 |
| qwen3-4b | Ragas | 0.87 | 5 of 9 | 2 of 11 |

The metrics differ in two ways. DocQA and Ragas fail a claim that the passages
do not mention; DeepEval calls it `borderline` and passes it (`--strict`
counts it as failed). And DeepEval's judge reads a list of facts that it made
from the passages, not the passages: their numbers and dates are often gone.
`--claims "paint my name"` shows both. `--limit 0.5` uses DeepEval's default
pass mark.

`decisions/eval-libraries.md` says what we use, and when to look again.

## Document parsers: what each one reads

Three ready-made parsers, tried out next to DocQA's own PDF reader on seven
files. Each has an environment of its own (inline script metadata), and they
share only files with DocQA:

```bash
uv run trials/parse_markitdown.py ../pages/harbour-leaflet.pdf
uv run trials/parse_pymupdf.py ../pages/harbour-leaflet.pdf
uv run trials/parse_docling.py ../pages/harbour-leaflet.pdf
```

save what they read as Markdown in `evals/parsers/<parser>/`. Docling's first
run downloads about 1 GB of packages and 0.5 GB of models. `--pictures` makes it
keep the words inside pictures, in `docling-pictures/`.

`evals/parsers/checks.json` holds 35 checks, written from the pages by a
person. A `row` wants its words on one line and in order, `under` wants words
below a heading, `sentence` wants a whole sentence, and `absent` wants words
to be gone.

```bash
uv run python trials/compare_parsers.py
uv run python trials/compare_parsers.py --misses docling
```

On 30 December 2026: DocQA 20 of 35, MarkItDown 7, PyMuPDF 30, Docling 29,
and 30 with `--pictures`. `--own` reads the files with DocQA's reader again.

`evals/parsers/kilnworth-prices-2027.pdf` was written for this comparison. It
is not in `documents/`: its tables have no lines, and DocQA's reader tears the
prices from their items. `evals/parsers/repaired/` holds Docling's version of
it, with the one heading that a person put back:

```bash
uv run python trials/compare_parsers.py \
  --check ../evals/parsers/repaired/kilnworth-prices-2027.pdf.md
```

A parser's mistake reaches the answer. Three small models answered eight
questions about the price list, with the whole file as their one passage:

```bash
uv run python trials/ask_parsed.py
```

| Model | DocQA's text | MarkItDown | PyMuPDF | Docling |
| --- | --- | --- | --- | --- |
| Qwen3 1.7B | 5 of 8 | 8 | 8 | 8 |
| Granite 4.0 1B | 5 of 8 | 8 | 6 | 8 |
| OLMo 2 1B | 4 of 8 | 5 | 5 | 4 |

`--show` prints the wrong answers, and `--run` asks the models again.

`decisions/document-parsers.md` says what we use, and when to look again.

## What we borrow, and how we choose

DocQA's own code does the steps that hold the shop's rules. The rest is
borrowed: PyTorch, sentence-transformers, FastAPI, Next.js and more.

```bash
uv run python trials/what_we_borrow.py
```

counts it from `uv.lock` and the import lines in `src/`: the
packages we name, everything they bring, how many of our files use each one,
and every package that we import without naming it. `--where NAME` lists the
files that use one package. `uv.lock` covers macOS, Windows and Linux, so one
computer installs a few packages fewer than the script counts.

`decisions/README.md` holds the four checks that a framework or a library
passes before we use it, and a list of the decisions so far.
`tests/test_decisions.py` checks that each record is complete, and
`tests/test_what_we_borrow.py` that `pyproject.toml` names every package that
`src/` imports.

## The final project: `docqa split` and `docqa targets`

`final/` holds DocQA once more, for other documents: six GOV.UK pages about
cycling and four files of a bike hire shop. `final/README.md` names every
source and the licence, and `decisions/final-documents.md` says why these.
Every command that takes `--documents` works on them:

```bash
uv run docqa ingest ../final/documents
uv run docqa search "How old must I be?" --documents ../final/documents
```

A project folder of your own has the same parts: `documents/`,
`evals/questions.json`, `evals/no_answer.json`, `evals/conflicts.json` and
`targets.json`. Its questions are drawn, checked and sealed once:

```bash
uv run docqa split ../final --per-kind 3 --seed 17
uv run docqa cases ../final/evals/questions.json \
  ../final/evals/held_out.json --documents ../final/documents \
  --without transcript
uv run docqa targets ../final --seal
```

`split` moves three cases of every kind from `questions.json` to
`held_out.json`. It refuses when `held_out.json` exists: a second draw could
hold out questions somebody already worked with. So here it refuses.
`--without` tells `cases` that these documents have no questions of a kind.

`targets.json` holds four shares, and `docqa targets` prints each beside the
course minimum, in whole questions:

| Score | Counted on | Minimum | `final/` |
| --- | --- | --- | --- |
| `found` | held out: a right passage in the first three | 0.80 | 0.90 |
| `right` | held out: a right answer | 0.70 | 0.80 |
| `declined` | no answer: "I don't know" | 0.80 | 0.90 |
| `current` | conflicts: answered from the newer page | 0.70 | 0.80 |

`found` must also be above what keyword search (BM25) finds on
`questions.json`: 32 of 42 here, 0.76, with every question that is not in
English among the ten it misses. The course asks for at least 8
documents, 20 questions held out, 10 without an answer and 8 with a conflict.
Two more rules have no share, because one failure is too many: a customer
never gets a staff passage, and a deleted document never answers.

`--seal` writes the fingerprints of the three files nobody opens again into
`targets.json`, once, and only when the plan has no other fault. From then on `docqa targets` exits 1 when one of them
has changed. It counts their questions and never searches or prints one.

## The release: `docqa release`

```bash
uv run docqa release ../final --rehearse
uv run docqa release ../final
```

`release` starts DocQA's own API on a copy of the project's documents and
sends every question to `POST /ask` over HTTP, with a user's token, as the
web page does. `--model` names the model that answers. Then it tries to break
the two rules that allow no failure:

- **Access.** Staff ask the staff's questions, then a customer asks the same
  ones. No reply to a customer, to these or to any question that is scored,
  may name or quote a staff file.
- **Deletion.** A customer asks about one document, the document is deleted,
  staff start an ingest, and the customer asks again. No reply may name or
  quote it, or come from the cache.

Each rule has a check that it can fail at all: staff must get a staff passage,
and the document must have answered before it was deleted. With 0 there, the
rule counts as broken.

`--rehearse` asks the open questions of `evals/questions.json` and names the
ones it got wrong, as often as you like. Without it, the sealed files are
asked, once: the run checks their seals first, prints counts and never a
question, and writes them to `report.md` beside `targets.json`. While that
file exists, a second run is refused. A target that was missed is in the
report as `missed`, and the command exits with 1.

`tests/test_release.py` runs the same code with stand-ins for the models, on
questions of its own, and breaks the access filter and the cache on purpose
to see that the run notices.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run --group trials mypy src tests trials
uv run pytest
```

The tests in `tests/test_trials.py`, `tests/test_rebuild_search.py` and
`tests/test_score_search.py` need the `trials` group and are skipped without
it. The tests never call a model, so they need no API key; the embedding tests
use a stand-in model, so they download nothing. Ingest scores the transcript's
gaps with Granite; the tests read the scores it gave from
`tests/talk_scores.json` instead. Record them again with `uv run python
tests/record_scores.py` when the transcript, `GRANITE` or `WINDOW` changes.
The tests in `tests/test_database.py` and `tests/test_sql.py` need the
database of `compose.yaml` and are skipped when it is not running; each works
in a schema of its own and drops it, so your own tables are never touched.
GitHub Actions runs the same checks on every push, with the same database.
