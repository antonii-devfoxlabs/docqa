# Which parser reads our documents

30 December 2026. Decided: DocQA keeps its own PDF reader. A file that our
reader gets wrong is converted once with Docling, checked, repaired by a
person and saved as Markdown.

## The question

The price list for 2027 has tables without lines and headings as small as the
text. Our reader tears every price from its item. Should a library read our
PDFs from now on?

## The rule

A library takes over if it passes every check that our reader passes, and
more.

## What we measured

35 checks on seven files, written from the pages by a person
(`evals/parsers/checks.json`).

| File | DocQA | MarkItDown | PyMuPDF | Docling | Docling, `--pictures` |
| --- | --- | --- | --- | --- | --- |
| kilnworth-prices-2027.pdf | 2 of 11 | 3 | 9 | 10 | 10 |
| harbour-leaflet.pdf | 6 of 6 | 0 | 6 | 4 | 4 |
| returns-policy.pdf | 5 of 5 | 0 | 4 | 5 | 5 |
| returns-policy.docx | not read | 4 of 4 | 3 | 4 | 4 |
| lamp-shades-sheet.pdf | 3 of 3 | 0 | 3 | 2 | 3 |
| kilnworth-letter.pdf | 2 of 3 | 0 | 2 | 2 | 2 |
| returns-form.pdf | 2 of 3 | 0 | 3 | 2 | 2 |
| all | 20 of 35 | 7 | 30 | 29 | 30 |

MarkItDown 0.1.10, pymupdf4llm 2.3, Docling 2.159.2.

## Why

- No library follows the rule. PyMuPDF is the closest: it loses one check, the
  page footers in the returns policy. Docling mixes up two sections of the
  leaflet.
- PyMuPDF is under the AGPL or a paid licence. DocQA is used over a network,
  so the AGPL can ask us to offer our source code to everybody who uses it.
- Docling is the best on the price list, and its licence is MIT. It brings
  about 1 GB of packages and 0.5 GB of models: too much for a server that reads
  a new file a few times a year. So it runs on one person's computer.

## Look again when

- several hard files arrive each month, and repairing them takes too long;
- a new version of a library passes the checks that it fails today;
- the shop wants Word files in DocQA: all three read `.docx`.

## Found on the way

- Checks find only the mistakes that we thought of. PyMuPDF passes all three
  on the returns form, and still it lost the table of reasons.
- The parser's mistake reaches the answer. From our reader's text of the price
  list, Qwen3 1.7B says that a large mug costs 16.10 euros. From each
  library's text it says 4.30, the right price.
- By default Docling writes `<!-- image -->` where a picture was. In the lamp
  sheet, that picture says "MAX 10 W". `--pictures` keeps the words.
- `returns-policy.docx` has a tracked change, from 30 to 60 days. All three
  libraries read the new number only.
