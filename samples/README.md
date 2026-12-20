# Samples

The shop's returns policy (`documents/returns-policy.md`) in three more
formats, with a short "At a glance" table added after the introduction:

- `returns-policy.html`: as the help centre would serve it, with a menu,
  a cookie banner and a footer around the content.
- `returns-policy.pdf`: three A5 pages with a header and a page number on
  each.
- `returns-policy.docx`: a Word draft with a header and a footer, and one
  tracked change: "30" deleted and "60" inserted in "Unused items".

They were generated from the Markdown file with fpdf2 and python-docx
(the tracked change was added to the XML by hand), so they hold the same
words as the Markdown. They are not part of the documents DocQA answers
from: `docqa ingest ../samples` only shows what ingest reads and skips.
