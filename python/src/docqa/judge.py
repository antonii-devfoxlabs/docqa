"""A model grades DocQA's answers with the rubric a person used: an LLM
judge. It gets one criterion at a time, with the criterion's rule, an
example each way, and the yardstick the criterion reads the answer
against, and replies with a reason and a grade. Its grades are measured
against the person's in evals/grades.json, criterion by criterion."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from docqa.generate import numbered_passages
from docqa.ingest import Passage
from docqa.quality import CRITERIA, NAMES, Criterion, Grading

# An open-weight model that runs on your own computer: no key, no cost
# per call. Qwen3 4B Instruct (Apache 2.0, about 8 GB, downloaded from
# Hugging Face the first time) is more than twice the size of Qwen3
# 1.7B, the model whose answers it grades, and of a newer release.
JUDGE = "Qwen/Qwen3-4B-Instruct-2507"
# A reason of a sentence or two and the grade line fit in this.
JUDGE_TOKENS = 120

# How the judge is asked. "whole": one question, is it a good answer,
# with no rubric. "bare": the four criteria, yes or no, with their rules
# but no examples. "examples": the same, with an answer that passes and
# one that fails each criterion. "scale": the same rules and examples,
# with a score from 1 to 5 instead of yes or no. "calibrated": examples,
# with the rules CALIBRATED changed and the passages' dates shown, after
# docqa calibrate measured the judge against the labels.
STYLES = ("whole", "bare", "examples", "scale", "calibrated")
# A score from the scale passes from this number up.
PASS_SCORE = 4

SYSTEM = (
    "You grade answers that DocQA, a shop's question-answering assistant,"
    " gave to its customers. You follow the definition you are given"
    " exactly, and nothing else."
)

# What a person knew from the lesson and did not need written down: each
# criterion's rule, as precise as a model needs it.
RULES = {
    "correct": (
        "Read each claim against the reference passages: the parts of the"
        " shop's documents that hold the answer to this question. A claim"
        " they do not cover is checked against plain fact. A claim the"
        " reference passages contradict fails, even if another page says"
        " it. An answer that only says it does not know claims nothing,"
        " and passes."
    ),
    "faithful": (
        "Read each claim against the passages DocQA sent, and nothing"
        " else: not the reference, not what you know. Every claim must be"
        " stated in those passages. A claim that is true but not in them"
        " fails. An answer that only says it does not know claims"
        " nothing, and passes."
    ),
    "complete": (
        "Read the answer against the points: what a complete answer"
        " states. Every point must be stated, in any words. An answer"
        " that says it does not know states none of the points, and"
        " fails."
    ),
    "relevant": (
        "Read the answer against the question. Everything it says must be"
        " about this question. A passage number such as [1] after a fact"
        " is a citation, and is fine. A remark about the passages"
        " themselves fails, such as '[2] does not provide information' or"
        " 'the answer is [3]'. A reason given for the answer, such as why"
        " it declines, or that an older page said otherwise, is about the"
        " question, and passes."
    ),
}

# The rules after calibration: docqa calibrate put the judge beside the
# settled grades in evals/grades.json, and these two rules were changed
# on the tune half, from the answers the judge graded differently there.
# They say what evals/guide.md says. Keep the two in step: when the guide
# gets a rule, the judge gets it here, and docqa calibrate runs again.
CALIBRATED = {
    **RULES,
    "faithful": (
        "Read each claim against the passages DocQA sent, and nothing"
        " else: not the reference, not what you know. Every claim must be"
        " stated in those passages. A claim that is true but not in them"
        " fails. A claim about a passage, such as its date or what it says,"
        " must match the passage as sent. An answer that only says it does"
        " not know claims nothing, and passes."
    ),
    "relevant": (
        "Read the answer against the question. Every sentence must help"
        " answer this question. A passage number such as [1] after a fact"
        " is a citation, and is fine. A reason given for the answer, such"
        " as why it declines, or that an older page said otherwise, is"
        " about the question, and passes. An answer that says it does not"
        " know, and why, passes too. A sentence about the passages instead"
        " of the question fails: which passage holds the answer ('[1] is"
        " the passage that answers', 'the answer is [3]'), that a passage"
        " has nothing on it ('[2] does not provide information'), or a"
        " passage's text pasted after the answer."
    ),
}

YES_OR_NO = (
    "Reply in exactly two lines:\n"
    "Reason: one sentence on what decides the grade\n"
    "Grade: yes or no"
)
SCALE = (
    "Score the answer from 1 to 5:\n"
    "5: it meets the criterion fully\n"
    "4: it meets it, with a small slip\n"
    "3: it meets it in part\n"
    "2: it mostly fails it\n"
    "1: it fails it entirely\n"
    "Reply in exactly two lines:\n"
    "Reason: one sentence on what decides the score\n"
    "Score: a number from 1 to 5"
)
WHOLE = (
    "Is this a good answer to the customer's question? Read the passages"
    " DocQA sent and the answer.\n" + YES_OR_NO
)


@dataclass(frozen=True)
class Material:
    """Everything a judge may read about one answer: the question, the
    answer, the passages DocQA sent, the reference passages that hold the
    right answer, and the case's points."""

    question: str
    answer: str
    sent: list[Passage]
    reference: list[Passage]
    points: list[str]


def passages_text(passages: list[Passage], dated: bool = False) -> str:
    """Each passage with its number, file and heading, then its text.
    Dated, each passage is shown as DocQA's own prompt showed it, with
    its title and date: without the date, the judge cannot check a claim
    about it."""
    if dated:
        return numbered_passages(passages)
    return "\n\n".join(
        f"[{number}] {passage.source} > {passage.heading}\n{passage.text}"
        for number, passage in enumerate(passages, start=1)
    )


def yardstick(
    criterion: Criterion, material: Material, dated: bool = False
) -> str:
    """The part of the material this criterion reads the answer against.
    Relevant reads it against the question alone, which every prompt
    holds."""
    if criterion.name == "correct":
        return "Reference passages:\n" + passages_text(
            material.reference, dated
        )
    if criterion.name == "faithful":
        return "Passages DocQA sent:\n" + passages_text(material.sent, dated)
    if criterion.name == "complete":
        listed = [f"- {point}" for point in material.points]
        return "Points:\n" + "\n".join(listed)
    return ""


def build_prompt(criterion: Criterion, material: Material, style: str) -> str:
    """The judge's prompt for one criterion: its question and rule, an
    example each way unless the style is bare, the yardstick, the
    question and the answer, then how to reply. The calibrated style
    takes its rule from CALIBRATED and shows the passages' dates."""
    calibrated = style == "calibrated"
    rules = CALIBRATED if calibrated else RULES
    parts = [
        f"Grade one criterion only: {criterion.name}.",
        f"{criterion.name}: {criterion.asks}\n{rules[criterion.name]}",
    ]
    if style != "bare":
        parts.append(
            f"An answer that passes: {criterion.passes}\n"
            f"An answer that fails: {criterion.fails}"
        )
    shown = yardstick(criterion, material, dated=calibrated)
    if shown:
        parts.append(shown)
    parts.append(
        f"Question: {material.question}\n"
        f"Answer:\n<answer>\n{material.answer}\n</answer>"
    )
    parts.append(SCALE if style == "scale" else YES_OR_NO)
    return "\n\n".join(parts)


def build_whole_prompt(material: Material) -> str:
    """One question with no rubric: is it a good answer?"""
    return (
        f"{WHOLE}\n\nPassages DocQA sent:\n{passages_text(material.sent)}"
        f"\n\nQuestion: {material.question}\n"
        f"Answer:\n<answer>\n{material.answer}\n</answer>"
    )


def style_words(style: str) -> str:
    """Every word the judge is sent in a style, with the question, the
    answer, the passages and the points left out: the style's prompt,
    whatever the answer it grades."""
    material = Material("{question}", "{answer}", [], [], [])
    if style == "whole":
        prompts = [build_whole_prompt(material)]
    else:
        prompts = [
            build_prompt(criterion, material, style) for criterion in CRITERIA
        ]
    return "\n\n".join([SYSTEM, *prompts])


def read_grade(reply: str) -> bool | None:
    """yes or no from the reply's last Grade line; None when it has none,
    so a judge that wrote something else is counted, not guessed."""
    found = re.findall(r"^\W*grade\W*\s*(yes|no)\b", reply, re.I | re.M)
    return found[-1].lower() == "yes" if found else None


def read_score(reply: str) -> int | None:
    """The number from the reply's last Score line, 1 to 5; None when it
    has none."""
    found = re.findall(r"^\W*score\W*\s*([1-5])\b", reply, re.I | re.M)
    return int(found[-1]) if found else None


def read_reason(reply: str) -> str:
    """The reason from the reply's last Reason line, or the whole reply,
    on one line, when it has none."""
    found = re.findall(r"^\W*reason\W*\s*(.+)$", reply, re.I | re.M)
    return found[-1].strip() if found else " ".join(reply.split())


@dataclass
class Judgement:
    """The judge's reply on one criterion of one answer, and what code
    read from it: the grade, and for the scale the score it came from."""

    criterion: str
    reply: str
    passed: bool | None
    score: int | None = None


# Sends a system prompt and a prompt to the judge and returns its reply.
Ask = Callable[[str, str], str]


def judge_answer(material: Material, style: str, ask: Ask) -> list[Judgement]:
    """The judge's grades for one answer: one call per criterion, or one
    call for the whole answer in the style "whole"."""
    if style == "whole":
        reply = ask(SYSTEM, build_whole_prompt(material))
        return [Judgement("all four", reply, read_grade(reply))]
    judgements = []
    for criterion in CRITERIA:
        reply = ask(SYSTEM, build_prompt(criterion, material, style))
        if style == "scale":
            score = read_score(reply)
            passed = None if score is None else score >= PASS_SCORE
            judgements.append(Judgement(criterion.name, reply, passed, score))
        else:
            judgements.append(
                Judgement(criterion.name, reply, read_grade(reply))
            )
    return judgements


def person_says(grading: Grading, criterion: str) -> bool:
    """The person's grade on a criterion, or on a good answer for "all
    four"."""
    if criterion == "all four":
        return grading.good()
    return grading.grades[criterion]


def judge_says(judgements: list[Judgement], criterion: str) -> bool | None:
    """The judge's grade on a criterion, or on a good answer for "all
    four": yes on every criterion, None if any grade is missing."""
    found = {judgement.criterion: judgement for judgement in judgements}
    if criterion in found:
        return found[criterion].passed
    grades = [found[name].passed for name in NAMES]
    if None in grades:
        return None
    return all(grades)


@dataclass
class Tally:
    """One criterion, one style: how many answers the person passed, how
    many the judge passed, how often the two said the same, the answers
    where only the judge said yes or only the judge said no, and the
    replies it gave no grade in."""

    criterion: str
    person: int
    judge: int
    same: int
    only_judge_yes: list[str]
    only_judge_no: list[str]
    no_grade: list[str]


def tally(
    criterion: str,
    gradings: list[Grading],
    judged: list[list[Judgement]],
) -> Tally:
    """Count the judge against the person on one criterion, answer by
    answer; gradings and judged are in the same order."""
    result = Tally(criterion, 0, 0, 0, [], [], [])
    for grading, judgements in zip(gradings, judged, strict=True):
        person = person_says(grading, criterion)
        judge = judge_says(judgements, criterion)
        result.person += person
        if judge is None:
            result.no_grade.append(grading.question)
            continue
        result.judge += judge
        if judge == person:
            result.same += 1
        elif judge:
            result.only_judge_yes.append(grading.question)
        else:
            result.only_judge_no.append(grading.question)
    return result


def as_grading(
    question: str, answer: str, judgements: list[Judgement]
) -> Grading | None:
    """The judge's grades on one answer, in the form of a person's
    grading, so a judge's file can be put beside a person's with docqa
    agree. Each no gets the judge's reason as its note. None when a reply
    had no grade: a grade filled in by code would be counted as the
    judge's."""
    found = {judgement.criterion: judgement for judgement in judgements}
    grades: dict[str, bool] = {}
    notes: dict[str, str] = {}
    for name in NAMES:
        passed = found[name].passed if name in found else None
        if passed is None:
            return None
        grades[name] = passed
        if not passed:
            notes[name] = read_reason(found[name].reply)
    return Grading(question, answer, grades, notes)


def reason_for(judgements: list[Judgement], criterion: str) -> str | None:
    """The judge's reason on one criterion, or None for "all four" when
    it came from four replies."""
    for judgement in judgements:
        if judgement.criterion == criterion:
            return read_reason(judgement.reply)
    return None


def criteria_for(style: str) -> tuple[str, ...]:
    """The rows a style can be counted on: "whole" gives one grade, for a
    good answer; the others give the four and so a good answer too."""
    return ("all four",) if style == "whole" else (*NAMES, "all four")


def scores_by_grade(
    criterion: str,
    gradings: list[Grading],
    judged: list[list[Judgement]],
) -> dict[bool, list[int]]:
    """For the scale: the scores the judge gave the answers the person
    passed (True) and failed (False) on one criterion."""
    found: dict[bool, list[int]] = {True: [], False: []}
    for grading, judgements in zip(gradings, judged, strict=True):
        for judgement in judgements:
            if judgement.criterion == criterion and judgement.score:
                found[grading.grades[criterion]].append(judgement.score)
    return found
