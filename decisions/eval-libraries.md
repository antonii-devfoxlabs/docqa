# Which eval libraries we use

30 December 2026. Decided: ir-measures checks our search scores. Our own
checker stays for faithfulness. DeepEval and Ragas stay in `python/trials/`.

## The question

Could a ready-made library score DocQA, so that we do not look after the code?

## The rule

For search, the library must give the same numbers as our code. For answers,
we switch if a library catches more of the answers a person failed and does
not fail more of the answers a person passed.

## What we measured

Search: 49 main questions. ir-measures gives the same recall, precision, nDCG
and MRR as `docqa.evaluate`, to the fourth decimal place.

Faithfulness: 20 answers with a person's grade, 9 failed and 11 passed. An
answer passes when every claim passes.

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

## Why

- With no judge does a library follow the rule. DeepEval catches more with two
  of the three, and then it also fails more good answers.
- DeepEval lets a claim pass that the passages do not mention. For a shop, an
  invented fact is the worst kind of answer.
- Each library needs an environment of its own.

## Look again when

- we use a larger judge: these three have 3 or 4 billion parameters;
- we have more graded answers: 20 are too few to choose between close numbers;
- we want a score that our checker does not have.

## Found on the way

The judge changes the score as much as the library does. So a score is only
worth something together with the name of its judge.
