# Keep our own search step

30 December 2026. Decided: DocQA keeps its own search. LlamaIndex stays in
`python/trials/`.

## The question

Would DocQA's search step be better, or less work to keep, if a RAG
framework did it?

## The rule

We switch if the framework finds the answer to more questions, or if it
finds the same ones and leaves us with less to look after.

## What we measured

225 tuning questions, first three passages. Both searches read the same
passages with the same embedding model and the same reranker.

| Search | Found |
| --- | --- |
| DocQA | 223 |
| LlamaIndex, our children, 30 chunks taken | 222 |
| LlamaIndex, our children, 60 chunks taken, 30 passages kept | 223 |
| LlamaIndex, whole passages, 30 taken | 223 |

The held-out questions were not used: nothing changes, so there is nothing
to confirm.

## Why we keep ours

- The best version finds the same questions, not more. Its first three
  passages are the same ones for all 225.
- It would replace about 160 lines of ours (making and saving the vectors,
  the search, the access filter, the way from child to passage) with about
  110 of glue, and it brings 34 packages that we would have to update.
- Our lines are written, tested and known.

## Look again when

- we need a part that the framework has ready and we do not, such as another
  database;
- somebody starts a new project: with nothing written yet, the framework is
  the shorter way to the same score.

## Found on the way

Whole passages, with no children and no context lines, also find 223 once
the reranker sorts them. So those two parts of our own search may no longer
earn their place. That is a question of its own, with a measurement of its
own.
