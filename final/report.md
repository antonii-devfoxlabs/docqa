# Release report

Scored once, on 2026-12-30. Model: Qwen/Qwen3-1.7B. Search: rerank.
Median time of an answer: 8.2 seconds.

## The four scores

| Score    | Got      | Target | Minimum | Result |
| -------- | -------- | ------ | ------- | ------ |
| found    | 21 of 21 | 19     | 17      | met    |
| right    | 19 of 21 | 17     | 15      | met    |
| declined | 11 of 12 | 11     | 10      | met    |
| current  | 8 of 10  | 8      | 7       | met    |

Conflicts answered from the older page: 2.

## Beside keyword search (BM25)

The same held-out questions, the same model; only the search
differs.

| Kind       | DocQA found | BM25 found | DocQA right | BM25 right |
| ---------- | ----------- | ---------- | ----------- | ---------- |
| plain      | 3 of 3      | 3 of 3     | 3 of 3      | 3 of 3     |
| reworded   | 3 of 3      | 0 of 3     | 3 of 3      | 2 of 3     |
| short      | 3 of 3      | 2 of 3     | 3 of 3      | 2 of 3     |
| two places | 3 of 3      | 2 of 3     | 3 of 3      | 2 of 3     |
| exact term | 3 of 3      | 2 of 3     | 2 of 3      | 2 of 3     |
| language   | 3 of 3      | 1 of 3     | 3 of 3      | 1 of 3     |
| staff      | 3 of 3      | 3 of 3     | 2 of 3      | 3 of 3     |
| all        | 21 of 21    | 13 of 21   | 19 of 21    | 15 of 21   |

Found: DocQA alone on 8 of them, BM25 alone on 0.

Right: DocQA alone on 5 of them, BM25 alone on 1.

## The two rules

| Rule                             | Broken  | Can it fail?        | Result |
| -------------------------------- | ------- | ------------------- | ------ |
| a customer gets no staff passage | 0 of 64 | staff got one in 6  | kept   |
| a deleted document never answers | 0 of 10 | it did in 10 before | kept   |

The deleted document: hire-terms.md.
