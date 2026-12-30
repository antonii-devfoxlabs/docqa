# The final project's documents

DocQA once more, for other documents: a bike hire shop answers its
customers' questions about hiring a bike and about the rules of the road.
The shop does not exist. It was made up for the course.

## Where the documents come from

| File | From | Text of |
| --- | --- | --- |
| `highway-code-cyclists.md` | [GOV.UK][rules] | 29 January 2022 |
| `highway-code-cyclists-2019.md` | the same page, [saved in March 2020][old] | 20 August 2019 |
| `highway-code-2022-changes.md` | [GOV.UK][changes] | 29 January 2022 |
| `you-and-your-bicycle.md` | [GOV.UK][bicycle] | 29 January 2022 |
| `first-aid-on-the-road.md` | [GOV.UK][first-aid] | 20 August 2019 |
| `electric-bike-rules.md` | [GOV.UK][electric] | 16 January 2025 |
| `hire-terms.md`, `on-the-road.md`, `staff-handbook.md` | written for the course | 2 November 2026 |
| `hire-terms-2024.md` | written for the course | 15 March 2024 |

Two files are out of date on purpose: the 2019 rules and the 2024 hire
terms. A help centre keeps its old pages, and DocQA must answer from the
new ones. Only the staff may read `staff-handbook.md`.

## The licence

The GOV.UK pages contain public sector information licensed under the
[Open Government Licence v3.0][ogl]. It lets anyone copy, change and publish
the text, also in a product, when they name the source and link the licence.
Pictures, menus and lists of links were left out, and one page
(`highway-code-2022-changes.md`) is only here up to its seventh change. The
government does not endorse this project.

The pages were copied on 30 December 2026 and stay as they are here. They
can be out of date when you read this: for a ride, read GOV.UK.

## The files

- `documents/`: the documents, with who may read each in `access.toml`.
- `evals/questions.json`: 42 questions to work with.
- `evals/held_out.json`: 21 questions, three of every kind, drawn once by
  `docqa split`.
- `evals/no_answer.json`: 12 questions the documents do not answer, for the
  reader who asks. Two of them ask, as a customer, for what only the staff
  handbook says.
- `evals/conflicts.json`: 10 questions that an old and a new page answer
  differently.
- `targets.json`: what DocQA must reach, written before it answered one of
  these questions, with the fingerprints of the last three files.

Nobody opens the last three files of questions before the release.

[rules]: https://www.gov.uk/guidance/the-highway-code/rules-for-cyclists-59-to-82
[old]: https://web.archive.org/web/20200313113622/https://www.gov.uk/guidance/the-highway-code/rules-for-cyclists-59-to-82
[changes]: https://www.gov.uk/government/news/the-highway-code-8-changes-you-need-to-know-from-29-january-2022
[bicycle]: https://www.gov.uk/guidance/the-highway-code/annex-1-you-and-your-bicycle
[first-aid]: https://www.gov.uk/guidance/the-highway-code/annex-7-first-aid-on-the-road
[electric]: https://www.gov.uk/electric-bike-rules
[ogl]: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
