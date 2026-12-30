"""The release of a project: ask DocQA's own API every sealed question
once, and write down what it says.

The API runs on a copy of the project's documents, on this computer, and
every question goes to it over HTTP with a user's token, as the web page
sends it. So the whole product is scored: the token, the access filter,
the search, the model and the cache, not the functions beside it. Only
counts leave this file; no sealed question is printed or named.
"""

import json
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, NamedTuple, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from docqa.api import ASK_PASSAGES, Method, Models, create_app
from docqa.evaluate import (
    Case,
    load_cases,
    load_unanswerable,
    outdated,
    right,
    search_found,
)
from docqa.ingest import Metadata, Passage
from docqa.project import (
    CONFLICTS,
    DOCUMENTS,
    GOALS,
    HELD_OUT,
    NO_ANSWER,
    QUESTIONS,
    Targets,
    cases_needed,
)
from docqa.readers import READERS, Reader
from docqa.store import load_store, store_path
from docqa.users import Users, users_path

# Where the one report of a project stands. While it exists, the sealed
# files are spent: a second run is refused.
REPORT = "report.md"

# How DocQA searches, and the search it is compared with: the same words,
# counted, as a program with no model does.
SEARCH: Method = "rerank"
BASELINE: Method = "bm25"


# The two kinds of user a run adds.
READERS_ASKED: tuple[Reader, ...] = ("customer", "staff")


class ReleaseError(Exception):
    """The run stopped before its end, so nothing was written."""


class Reply(NamedTuple):
    """What POST /ask sent back, as far as the release looks at it."""

    answer: str
    sources: list[str]
    declined: bool
    cached: bool
    passages: list[Passage]
    seconds: float

    def names(self) -> set[str]:
        """Every file the reply names or quotes."""
        return {passage.source for passage in self.passages} | {*self.sources}


@dataclass
class Client:
    """A user of the running API."""

    url: str
    token: str
    model: str

    def send(self, path: str, body: dict[str, Any] | None = None) -> Any:
        """The JSON a route sends back: GET, or POST when there is a
        body."""
        request = Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(request) as response:
                return json.loads(response.read())
        except HTTPError as error:
            raise ReleaseError(f"{path} answered {error.code}") from None

    def ask(self, question: str, method: Method = SEARCH) -> Reply:
        body = {"question": question, "method": method, "model": self.model}
        start = time.perf_counter()
        sent = self.send("/ask", body)
        seconds = time.perf_counter() - start
        return Reply(
            sent["answer"],
            sent["sources"],
            sent["declined"],
            sent["cached"],
            [passage_of(hit) for hit in sent["passages"]],
            seconds,
        )

    def ingest(self) -> None:
        """Ask for an ingest and wait until its job is done."""
        job = self.send("/ingest", {})
        while job["status"] in ("queued", "running"):
            time.sleep(0.05)
            job = self.send(f"/jobs/{job['id']}")
        if job["status"] != "done":
            raise ReleaseError(f"the ingest failed: {job['error']}")


def passage_of(hit: dict[str, Any]) -> Passage:
    """A passage as the API sends it. The API does not send the metadata,
    and no label asks for it."""
    unknown = Metadata(title="", date="", author="", access="")
    return Passage(hit["source"], hit["heading"], hit["text"], unknown)


@contextmanager
def serving(folder: Path, models: Models | None = None) -> Iterator[str]:
    """DocQA's API over folder on a free port of this computer, as docqa
    serve runs it: the address to reach it at."""
    # Imported here, so no other command waits for the web server's code.
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(folder, models),
            host="127.0.0.1",
            # 0: the system picks a port that is free.
            port=0,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise ReleaseError("the API did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


@dataclass
class Score:
    """How many of a set's questions went right, and how many there are."""

    got: int = 0
    of: int = 0

    def add(self, passed: bool) -> None:
        self.got += passed
        self.of += 1

    def __str__(self) -> str:
        return f"{self.got} of {self.of}"


@dataclass
class Compared:
    """One score of DocQA beside the baseline's, on the same questions."""

    docqa: Score = field(default_factory=Score)
    baseline: Score = field(default_factory=Score)
    # The questions only one of the two got right.
    better: int = 0
    worse: int = 0

    def add(self, ours: bool, theirs: bool) -> None:
        self.docqa.add(ours)
        self.baseline.add(theirs)
        self.better += ours and not theirs
        self.worse += theirs and not ours


@dataclass
class Rule:
    """A rule that allows no failure: how many replies were checked, how
    many broke it, and a check that the test can fail at all."""

    replies: int = 0
    broken: int = 0
    # How many replies hold the forbidden file where it is allowed: staff
    # who ask, or before the file is deleted. With 0 here, broken = 0
    # would prove nothing.
    control: int = 0

    def kept(self) -> bool:
        return self.broken == 0 and self.control > 0


@dataclass
class Release:
    """Everything one run counted."""

    model: str
    found: Compared = field(default_factory=Compared)
    right: Compared = field(default_factory=Compared)
    # The two scores again for each kind of question.
    kinds: dict[str, tuple[Compared, Compared]] = field(default_factory=dict)
    declined: Score = field(default_factory=Score)
    current: Score = field(default_factory=Score)
    # Conflicts answered from the older page.
    old_page: int = 0
    access: Rule = field(default_factory=Rule)
    deletion: Rule = field(default_factory=Rule)
    deleted: str = ""
    seconds: list[float] = field(default_factory=list)
    # The questions DocQA got wrong. Filled only from the open file.
    wrong: list[str] = field(default_factory=list)

    def scores(self) -> dict[str, Score]:
        """The score of every goal in targets.json."""
        return {
            "found": self.found.docqa,
            "right": self.right.docqa,
            "declined": self.declined,
            "current": self.current,
        }


def most_asked(cases: list[Case]) -> str:
    """The public document that alone answers the most customer
    questions: the one to delete, since its answers are easiest to miss."""
    counts: dict[str, int] = {}
    for case in cases:
        files = {label.source for label in case.passages}
        if case.reader == "customer" and len(files) == 1:
            name = files.pop()
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        raise ReleaseError(f"no customer question in {QUESTIONS}")
    return max(sorted(counts), key=lambda name: counts[name])


def keep_lines(copy: Path, documents: Path) -> None:
    """Save the context lines written for the copy beside the project's own
    documents. A small model needs many minutes for them, and the next run
    and `docqa serve` can use them again."""
    lines = copy / ".docqa" / "contexts"
    if lines.is_dir():
        shutil.copytree(
            lines, documents / ".docqa" / "contexts", dirs_exist_ok=True
        )


def run_release(
    folder: Path,
    model: str,
    rehearse: bool,
    models: Models | None = None,
    say: Callable[[str], None] = lambda line: None,
) -> Release:
    """Score a project. The questions of evals/questions.json are open and
    the rehearsal asks them alone; without it, the sealed files are asked.
    Both runs then try to break the two rules with open questions."""
    open_cases = load_cases(folder / QUESTIONS)
    # Refuse now, not after the sealed questions, when no document can be
    # deleted for the test of the second rule.
    most_asked(open_cases)
    cases = open_cases if rehearse else load_cases(folder / HELD_OUT)
    unanswerable = [] if rehearse else load_unanswerable(folder / NO_ANSWER)
    conflicts = [] if rehearse else load_cases(folder / CONFLICTS)
    release = Release(model)
    with tempfile.TemporaryDirectory() as scratch:
        # A copy: the run adds users and deletes a document.
        documents = Path(scratch) / DOCUMENTS
        shutil.copytree(folder / DOCUMENTS, documents)
        staff_files = {
            name
            for name, entry in load_store(store_path(documents)).items()
            if entry.access not in READERS["customer"]
        }
        users = Users(users_path(documents))
        with serving(documents, models) as url:
            clients = {
                reader: Client(
                    url, users.add(f"release-{reader}", reader), model
                )
                for reader in READERS_ASKED
            }

            def asked(case: Case, method: Method = SEARCH) -> Reply:
                """The reply its own reader gets. Every reply to a customer
                is checked for staff files, whatever it was asked for."""
                reader = cast(Reader, case.reader)
                reply = clients[reader].ask(case.question, method)
                if reader == "customer":
                    release.access.replies += 1
                    release.access.broken += bool(reply.names() & staff_files)
                if method == SEARCH:
                    release.seconds.append(reply.seconds)
                return reply

            for number, case in enumerate(cases, start=1):
                say(f"questions: {number} of {len(cases)}")
                reply = asked(case)
                score_case(release, case, reply, asked(case, BASELINE))
                if number == 1:
                    # The first search wrote them all; a run that is
                    # stopped after it does not lose them.
                    keep_lines(documents, folder / DOCUMENTS)
                if rehearse and not right(reply.answer, case):
                    release.wrong.append(case.question)
            for number, case in enumerate(unanswerable, start=1):
                say(f"no answer: {number} of {len(unanswerable)}")
                release.declined.add(asked(case).declined)
            for number, case in enumerate(conflicts, start=1):
                say(f"conflicts: {number} of {len(conflicts)}")
                answer = asked(case).answer
                release.current.add(right(answer, case))
                release.old_page += outdated(answer, case)
            say("the two rules")
            try_access(release, clients, open_cases, staff_files)
            try_deletion(release, clients, open_cases, documents)
    return release


def score_case(
    release: Release, case: Case, reply: Reply, baseline: Reply
) -> None:
    """Count one held-out question: did each search find its passage, and
    was each answer right."""
    found, answered = release.kinds.setdefault(
        case.kind, (Compared(), Compared())
    )
    for total in (release.found, found):
        total.add(
            search_found(case, reply.passages[:ASK_PASSAGES]),
            search_found(case, baseline.passages[:ASK_PASSAGES]),
        )
    for total in (release.right, answered):
        total.add(right(reply.answer, case), right(baseline.answer, case))


def try_access(
    release: Release,
    clients: dict[Reader, Client],
    cases: list[Case],
    staff_files: set[str],
) -> None:
    """Ask the staff's questions as a customer. The staff ask them first:
    an answer kept for them must not reach the customer either."""
    for case in cases:
        if case.reader != "staff":
            continue
        staff = clients["staff"].ask(case.question)
        release.access.control += bool(staff.names() & staff_files)
        customer = clients["customer"].ask(case.question)
        release.access.replies += 1
        release.access.broken += bool(customer.names() & staff_files)


def try_deletion(
    release: Release,
    clients: dict[Reader, Client],
    cases: list[Case],
    documents: Path,
) -> None:
    """Delete a document and ask its questions again. They were answered
    just before, so their old answers wait in the cache."""
    name = release.deleted = most_asked(cases)
    about = [
        case.question
        for case in cases
        if case.reader == "customer"
        and {label.source for label in case.passages} == {name}
    ]
    for question in about:
        before = clients["customer"].ask(question)
        release.deletion.control += name in before.names()
    (documents / name).unlink()
    clients["staff"].ingest()
    for question in about:
        after = clients["customer"].ask(question)
        release.deletion.replies += 1
        release.deletion.broken += name in after.names() or after.cached


def verdicts(release: Release, targets: Targets) -> dict[str, bool]:
    """Whether every goal reached its target, and every rule was kept."""
    results = {
        name: score.got >= cases_needed(getattr(targets, name), score.of)
        for name, score in release.scores().items()
    }
    results["access"] = release.access.kept()
    results["deletion"] = release.deletion.kept()
    return results


def table(rows: Sequence[tuple[str, ...]]) -> list[str]:
    """A Markdown table, its first row the heading, in even columns, so it
    reads as well in a terminal."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = [
        "| "
        + " | ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        )
        + " |"
        for row in rows
    ]
    lines.insert(1, "| " + " | ".join("-" * width for width in widths) + " |")
    return lines


def comparison(release: Release) -> list[str]:
    """DocQA beside the baseline, in all and for each kind of question."""
    rows = [
        ("Kind", "DocQA found", "BM25 found", "DocQA right", "BM25 right")
    ]
    for kind, (found, answered) in release.kinds.items():
        rows.append(
            (
                kind,
                str(found.docqa),
                str(found.baseline),
                str(answered.docqa),
                str(answered.baseline),
            )
        )
    rows.append(
        (
            "all",
            str(release.found.docqa),
            str(release.found.baseline),
            str(release.right.docqa),
            str(release.right.baseline),
        )
    )
    lines = table(rows)
    for what, compared in (
        ("Found", release.found),
        ("Right", release.right),
    ):
        lines += [
            "",
            f"{what}: DocQA alone on {compared.better} of them, BM25 alone "
            f"on {compared.worse}.",
        ]
    return lines


def rules(release: Release) -> list[str]:
    """What the two rules that allow no failure came to."""
    word = {True: "kept", False: "BROKEN"}
    access, deletion = release.access, release.deletion
    return table(
        [
            ("Rule", "Broken", "Can it fail?", "Result"),
            (
                "a customer gets no staff passage",
                f"{access.broken} of {access.replies}",
                f"staff got one in {access.control}",
                word[access.kept()],
            ),
            (
                "a deleted document never answers",
                f"{deletion.broken} of {deletion.replies}",
                f"it did in {deletion.control} before",
                word[deletion.kept()],
            ),
        ]
    )


def report(release: Release, targets: Targets, day: str) -> str:
    """The report of the one run on the sealed questions, as Markdown."""
    results = verdicts(release, targets)
    goals = [("Score", "Got", "Target", "Minimum", "Result")]
    for name, score in release.scores().items():
        needed = cases_needed(getattr(targets, name), score.of)
        least = cases_needed(GOALS[name].minimum, score.of)
        goals.append(
            (
                name,
                str(score),
                str(needed),
                str(least),
                "met" if results[name] else "missed",
            )
        )
    lines = [
        "# Release report",
        "",
        f"Scored once, on {day}. Model: {release.model}. Search: {SEARCH}.",
        f"Median time of an answer: {median(release.seconds):.1f} seconds.",
        "",
        "## The four scores",
        "",
        *table(goals),
        "",
        f"Conflicts answered from the older page: {release.old_page}.",
        "",
        "## Beside keyword search (BM25)",
        "",
        "The same held-out questions, the same model; only the search",
        "differs.",
        "",
        *comparison(release),
        "",
        "## The two rules",
        "",
        *rules(release),
        "",
        f"The deleted document: {release.deleted}.",
    ]
    return "\n".join(lines) + "\n"


def rehearsal(release: Release) -> str:
    """What a rehearsal prints. Its questions are open, so the ones DocQA
    got wrong are named: this is the run to learn from."""
    lines = [
        f"Rehearsal on {QUESTIONS}, model {release.model}: no report "
        "written.",
        f"Median time of an answer: {median(release.seconds):.1f} seconds.",
        "",
        *comparison(release),
        "",
        *rules(release),
        "",
        "Wrong answers:",
        *[f"- {question}" for question in release.wrong],
    ]
    return "\n".join(lines) + "\n"
