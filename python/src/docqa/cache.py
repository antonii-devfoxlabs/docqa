"""Answers the server keeps, so the same question from a reader who may
read the same documents is answered at once, without the model."""

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import NamedTuple

from docqa.ingest import Passage
from docqa.readers import READERS
from docqa.store import Entry

# How many answers the server keeps. Past it, the answer used longest ago
# makes room: the cache lives in the server's memory, which has an end.
LIMIT = 500


def version_of(entries: dict[str, Entry], reader: str) -> str:
    """The version of what this reader may read: one SHA-256 over the name,
    the fingerprint and the access of every document they may see. A
    changed text, a removed file or a changed access gives a new version;
    a change to a document this reader may not see does not."""
    digest = hashlib.sha256()
    for name in sorted(entries):
        entry = entries[name]
        if entry.access in READERS[reader]:
            line = f"{name}\t{entry.fingerprint}\t{entry.access}\n"
            digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def same_question(question: str) -> str:
    """The question as the key holds it: case and extra spaces do not
    make a new question."""
    return " ".join(question.casefold().split())


class Key(NamedTuple):
    """What an answer depends on. Two requests with one key get one
    answer; any field that differs makes another answer."""

    reader: str
    version: str
    model: str
    method: str
    question: str


@dataclass(frozen=True)
class Kept:
    """A whole answer as the server keeps it: the text, the files it
    cites, and the passages the model read, each with its score. The
    passages are kept themselves, not their numbers in the library: a
    later ingest may number them differently."""

    answer: str
    sources: list[str]
    found: list[tuple[Passage, float]]


class Cache:
    """Answers by key, in the server's memory. Its lock lets one thread
    at a time change it: FastAPI answers on many threads at once."""

    def __init__(self, limit: int = LIMIT) -> None:
        self.limit = limit
        self.lock = threading.Lock()
        self.kept: OrderedDict[Key, Kept] = OrderedDict()

    def get(self, key: Key) -> Kept | None:
        """The answer kept for key, or None."""
        with self.lock:
            kept = self.kept.get(key)
            if kept is not None:
                # Used now: it moves to the end, the last to be dropped.
                self.kept.move_to_end(key)
            return kept

    def put(self, key: Key, kept: Kept) -> None:
        """Keep an answer; drop the one used longest ago if there are
        more than limit."""
        with self.lock:
            self.kept[key] = kept
            self.kept.move_to_end(key)
            while len(self.kept) > self.limit:
                self.kept.popitem(last=False)

    def forget_older(self, versions: dict[str, str]) -> dict[str, int]:
        """Drop every answer whose version is not its reader's version
        now: no request can ask for one again. Returns how many answers
        each reader lost."""
        with self.lock:
            stale = [
                key
                for key in self.kept
                if key.version != versions[key.reader]
            ]
            for key in stale:
                del self.kept[key]
        lost = dict.fromkeys(versions, 0)
        for key in stale:
            lost[key.reader] += 1
        return lost

    def __len__(self) -> int:
        return len(self.kept)
