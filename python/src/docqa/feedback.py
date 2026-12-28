"""What readers say about DocQA's answers. The server remembers each
answer it gave under an id, so a rating names one real answer, not text
a browser sends. Ratings are kept in a file, and the answers marked wrong
become draft eval cases that a person finishes."""

import json
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from docqa.cache import same_question
from docqa.jobs import now

# How many answers the server remembers for feedback. Past it, the oldest
# is forgotten, and a rating for it gets 404, as after a restart.
LIMIT = 500

Rating = Literal["up", "down"]

# The kind of a draft case. It is none of the kinds in evaluate.py, so
# docqa eval and docqa cases refuse a draft until a person has read it
# and given it its real kind and its label.
DRAFT_KIND = "feedback"


@dataclass(frozen=True)
class Given:
    """One answer the server gave: who asked, what they asked, the
    passages the model read and what it wrote. The id is what a client
    sends back with its rating."""

    id: str
    user: str
    reader: str
    question: str
    model: str
    method: str
    answer: str
    sources: list[str]
    # Each passage the model read, best first: its source, heading and
    # text, as the reader saw it then.
    passages: list[dict[str, str]]
    # The version of what the reader could read (cache.version_of):
    # after an ingest, it shows that the documents have changed since.
    version: str
    given: str


class Answers:
    """The last LIMIT answers the server gave, by id, in its memory. Its
    lock lets one thread at a time change it."""

    def __init__(self, limit: int = LIMIT) -> None:
        self.limit = limit
        self.lock = threading.Lock()
        self.given: OrderedDict[str, Given] = OrderedDict()

    def give(
        self,
        user: str,
        reader: str,
        question: str,
        model: str,
        method: str,
        answer: str,
        sources: list[str],
        passages: list[dict[str, str]],
        version: str,
    ) -> Given:
        """Remember an answer under a new id, and return it."""
        given = Given(
            id=uuid.uuid4().hex,
            user=user,
            reader=reader,
            question=question,
            model=model,
            method=method,
            answer=answer,
            sources=sources,
            passages=passages,
            version=version,
            given=now(),
        )
        with self.lock:
            self.given[given.id] = given
            while len(self.given) > self.limit:
                self.given.popitem(last=False)
        return given

    def find(self, answer_id: str, user: str) -> Given | None:
        """The answer with this id, if this user was given it. Another
        user's answer is None, the same as a missing one."""
        with self.lock:
            given = self.given.get(answer_id)
        if given is None or given.user != user:
            return None
        return given


def feedback_path(folder: Path) -> Path:
    """Where the server keeps the ratings, beside its users and jobs. Git
    ignores the folder: a question can hold a reader's own details."""
    return folder / ".docqa" / "feedback.json"


class Ratings:
    """Every rating, saved in feedback.json: one per answer, the newest
    one a reader gave it. Its lock lets one request at a time write."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()

    def listed(self) -> list[dict[str, Any]]:
        """Every rating, oldest first; none when there is no file yet."""
        if not self.path.exists():
            return []
        rated: list[dict[str, Any]] = json.loads(
            self.path.read_text(encoding="utf-8")
        )
        return rated

    def rate(self, given: Given, rating: Rating, note: str) -> dict[str, Any]:
        """Save a rating of one answer with the whole answer beside it. A
        second rating of the same answer takes the first one's place."""
        entry = {**asdict(given), "rating": rating, "note": note}
        entry["rated"] = now()
        with self.lock:
            rated = [old for old in self.listed() if old["id"] != given.id]
            rated.append(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Written whole, then put in place: a server stopped halfway
            # leaves the last file whole.
            partial = self.path.with_name(self.path.name + ".partial")
            partial.write_text(
                json.dumps(rated, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            partial.replace(self.path)
        return entry


def known_questions(folder: Path) -> dict[str, str]:
    """Every question the JSON files in folder ask, as same_question
    makes it, with the file it is in: the eval set, its held-out part,
    the drafts. A file that is not a list of questions is skipped."""
    known: dict[str, str] = {}
    for path in sorted(folder.glob("*.json")):
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        items = (
            stored.get("cases", []) if isinstance(stored, dict) else stored
        )
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and isinstance(
                item.get("question"), str
            ):
                key = same_question(item["question"])
                known.setdefault(key, path.name)
    return known


def drafts_from(
    rated: list[dict[str, Any]], known: dict[str, str]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """A draft case for each question an answer was marked wrong for,
    and the questions left out, with the file that already asks them.
    Two answers marked wrong for one question give one draft that holds
    both. A draft has the question and its reader, and what was wrong;
    its kind, passages, patterns and points are a person's to write."""
    drafts: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for entry in rated:
        if entry["rating"] != "down":
            continue
        key = same_question(entry["question"])
        if key in known:
            skipped[entry["question"]] = known[key]
            continue
        if key not in drafts:
            draft: dict[str, Any] = {"question": entry["question"]}
            # A customer is the default reader of a case.
            if entry["reader"] != "customer":
                draft["reader"] = entry["reader"]
            draft |= {
                "kind": DRAFT_KIND,
                "passages": [],
                "must": [],
                "points": [],
                "feedback": [],
            }
            drafts[key] = draft
        # Never the user's name: a case is committed with the code.
        drafts[key]["feedback"].append(
            {
                "model": entry["model"],
                "answer": entry["answer"],
                "note": entry["note"],
                "sent": [
                    {"source": hit["source"], "heading": hit["heading"]}
                    for hit in entry["passages"]
                ],
                "rated": entry["rated"][:10],
            }
        )
    return list(drafts.values()), skipped
