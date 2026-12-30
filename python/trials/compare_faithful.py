"""Three ways to score faithfulness, next to a person's grades: DocQA's
own checker, DeepEval and Ragas.

Each library lives in its own environment, so nothing here imports one.
faithful_deepeval.py and faithful_ragas.py read answers.json and write
their scores beside it, and this script only reads those files."""

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docqa.faithful import Ask, check_answer, faithful, supported_share
from docqa.generate import numbered_passages
from docqa.ingest import Passage
from docqa.quality import Grading, load_gradings
from docqa.server import SERVER, ask_server, connect_server, served_model

DOCUMENTS = Path("../documents")
CASES = Path("../evals/questions.json")
GRADES = Path("../evals/grades.json")
SAVED = Path("../evals/libraries")
ANSWERS = "answers.json"
JUDGE = "qwen3-4b"
# How many of the answers that the person passed go to the libraries.
PASSED = 11
HEAD = ["mean", " caught", "wrongly failed", "no score"]
SCORERS = {"docqa": "DocQA", "deepeval": "DeepEval", "ragas": "Ragas"}


@dataclass
class Scored:
    """What one scorer said about one answer: the share of claims that
    passed, None when it gave no score, and its verdict on each claim.
    DeepEval also has truths: what its judge read, not the passages."""

    question: str
    score: float | None
    claims: list[dict[str, Any]] = field(default_factory=list)
    truths: list[str] = field(default_factory=list)


def sent_passages() -> dict[str, list[Passage]]:
    """The passages DocQA sent with each main question."""
    # These load PyTorch, and the table does not need it.
    from docqa.compare import SETTINGS, search_lists
    from docqa.evaluate import FOUND_TOP, load_cases
    from docqa.ingest import without_duplicates
    from docqa.store import load_store, store_path, stored_passages

    cases = load_cases(CASES)
    store = load_store(store_path(DOCUMENTS))
    passages, _ = without_duplicates(stored_passages(store))
    lists, _ = search_lists(SETTINGS["rerank"], cases, passages, DOCUMENTS)
    return {
        case.question: found[:FOUND_TOP]
        for case, found in zip(cases, lists, strict=True)
    }


def chosen(gradings: list[Grading]) -> list[Grading]:
    """Every answer the person failed, and some that they passed, spread
    over the questions: a judge needs minutes for each twenty."""
    failed = [one for one in gradings if not one.grades["faithful"]]
    passed = [one for one in gradings if one.grades["faithful"]]
    return failed + passed[::3][:PASSED]


def exported(grading: Grading, sent: list[Passage]) -> dict[str, Any]:
    """One graded answer as a library wants it: plain texts. Each passage
    keeps the number, file, title and date DocQA's prompt showed."""
    texts = re.split(r"\n\n(?=\[\d+\] )", numbered_passages(sent))
    return {
        "question": grading.question,
        "answer": grading.answer,
        "passages": texts,
        "faithful": grading.grades["faithful"],
    }


def own_score(
    grading: Grading, sent: list[Passage], ask: Ask
) -> dict[str, Any]:
    """DocQA's checker on one answer. No claims means nothing false, so
    that answer scores 1."""
    checked = check_answer(grading.question, grading.answer, sent, ask)
    share = supported_share(checked)
    if faithful(checked) is None:
        score = None
    else:
        score = 1.0 if share is None else share
    return {
        "question": grading.question,
        "score": score,
        "claims": [
            {"claim": one.claim, "verdict": one.verdict} for one in checked
        ],
    }


def save(path: Path, rows: list[dict[str, Any]]) -> None:
    text = json.dumps(rows, indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def load_scores(path: Path) -> list[Scored]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        Scored(
            row["question"],
            row["score"],
            row.get("claims", []),
            row.get("truths", []),
        )
        for row in rows
    ]


def strict(scored: list[Scored]) -> list[Scored]:
    """The same verdicts, with DeepEval's "borderline" counted as failed:
    what its option penalize_ambiguous_claims does."""
    return [
        Scored(
            one.question,
            sum(claim["verdict"] == "yes" for claim in one.claims)
            / len(one.claims),
            one.claims,
        )
        if any(claim["verdict"] == "borderline" for claim in one.claims)
        else one
        for one in scored
    ]


def file_name(scorer: str, model: str) -> str:
    """ragas, Qwen/Qwen3-8B-GGUF:Q4_K_M: ragas-qwen3-8b.json."""
    short = model.split("/")[-1].lower().split("-gguf")[0]
    return f"{scorer}-{short}.json"


def summary(
    scored: list[Scored], person: dict[str, bool], limit: float
) -> list[str]:
    """One line of the table: the mean score, then what a pass mark of
    limit does with the answers the person failed and passed."""
    given = [one for one in scored if one.score is not None]
    scores = [one.score for one in given if one.score is not None]
    failed = [one for one in given if (one.score or 0.0) < limit]
    caught = sum(not person[one.question] for one in failed)
    bad = sum(not good for good in person.values())
    good = len(person) - bad
    return [
        f"{sum(scores) / len(scores):.2f}" if scores else "-",
        f"{caught} of {bad}",
        f"{len(failed) - caught} of {good}",
        str(len(scored) - len(given)),
    ]


def laid_out(first: str, row: list[str]) -> str:
    return f"{first:<30}" + "".join(
        f"{one:>{len(head) + 3}}" for one, head in zip(row, HEAD, strict=True)
    )


def table(
    folder: Path,
    person: dict[str, bool],
    limit: float,
    borderline_fails: bool = False,
) -> str:
    """Every judge with saved scores, and each scorer under it."""
    judges = sorted(
        path.stem.removeprefix("docqa-") for path in folder.glob("docqa-*")
    )
    lines = [f"pass mark {limit:g}"]
    for judge in judges:
        lines += ["", laid_out(judge, HEAD)]
        for scorer, name in SCORERS.items():
            path = folder / f"{scorer}-{judge}.json"
            if path.is_file():
                scored = load_scores(path)
                if borderline_fails:
                    scored = strict(scored)
                row = summary(scored, person, limit)
                lines.append(laid_out(f"  {name}", row))
    return "\n".join(lines)


def claims_of(folder: Path, judge: str, words: str) -> str:
    """Every scorer's claims and verdicts for the questions that hold
    these words."""
    lines = []
    for scorer, name in SCORERS.items():
        path = folder / f"{scorer}-{judge}.json"
        if not path.is_file():
            continue
        for one in load_scores(path):
            if words.lower() in one.question.lower():
                score = "none" if one.score is None else f"{one.score:.2f}"
                lines.append(f"{name}: {score}  {one.question}")
                lines += [f"  it read: {truth}" for truth in one.truths]
                lines += [
                    f"  {found['verdict']}: {found['claim']}"
                    for found in one.claims
                ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", action="store_true", help=f"write {ANSWERS} again"
    )
    parser.add_argument(
        "--own",
        action="store_true",
        help="score the answers with DocQA's checker and the model that the "
        "local server runs",
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=1.0,
        help="the pass mark: a lower score fails (default: 1)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="count DeepEval's borderline claims as failed",
    )
    parser.add_argument(
        "--claims",
        metavar="WORDS",
        help="print the claims and verdicts for the questions with these "
        "words",
    )
    parser.add_argument(
        "--judge",
        default=JUDGE,
        help=f"whose verdicts --claims prints (default: {JUDGE})",
    )
    options = parser.parse_args()
    gradings = chosen(load_gradings(GRADES))
    if options.export or options.own:
        sent = sent_passages()
    if options.export:
        rows = [exported(one, sent[one.question]) for one in gradings]
        save(SAVED / ANSWERS, rows)
        return
    if options.own:
        client = connect_server(SERVER)
        model = served_model(client)

        def ask(system: str, prompt: str, tokens: int) -> str:
            return ask_server(client, model, f"{system}\n\n{prompt}", tokens)

        rows = []
        for one in gradings:
            rows.append(own_score(one, sent[one.question], ask))
            print(rows[-1]["score"], one.question, file=sys.stderr)
        save(SAVED / file_name("docqa", model.name), rows)
        return
    if options.claims:
        found = claims_of(SAVED, options.judge, options.claims)
        if not found:
            raise SystemExit(
                f"no saved question of {options.judge} has the words "
                f"{options.claims!r}"
            )
        print(found)
        return
    person = {one.question: one.grades["faithful"] for one in gradings}
    print(table(SAVED, person, options.limit, options.strict))


if __name__ == "__main__":
    main()
