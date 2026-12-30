# How we choose: framework, library or our own code

We choose for each part of a step, never for the whole project. The shop's own
rules (who may read what, which page counts when two disagree, when to say "I
don't know") are our own code. For the rest of the step we may borrow.

## Four checks before we borrow

In this order. The first "no" ends it.

1. **May we?** The licence allows our use, and we know what the package sends
   to other computers.
2. **Is it good enough?** It does at least as well as our code on our own
   cases. Without code of ours, it reaches the target we wrote down first.
3. **Is there less to look after?** Count the lines that go, the lines of glue
   that come, and the packages that come.
4. **Can we get out again?** Its names stand in one file of ours, or in few.

`uv run python trials/what_we_borrow.py`, from `python/`, counts the packages
and the files.

## What we decided

| Step | Decision | Record |
| --- | --- | --- |
| Search | Our own code. LlamaIndex stops at check 3 | [search-step.md](search-step.md) |
| Search scores | Our own code, checked with ir-measures | [eval-libraries.md](eval-libraries.md) |
| Faithfulness | Our own code. DeepEval and Ragas stop at check 2 | [eval-libraries.md](eval-libraries.md) |
| Reading PDFs | Our own code. Docling once, by hand, for a hard file | [document-parsers.md](document-parsers.md) |
| The final project's documents | Six GOV.UK pages and four files of our own | [final-documents.md](final-documents.md) |

## A new record

One file for each decision, with these parts: the date and the decision, `The
question`, `The rule`, `What we measured`, `Why`, `Look again when`.
`python/tests/test_decisions.py` checks that they are there.
