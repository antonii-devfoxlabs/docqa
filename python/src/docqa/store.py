import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from docqa.ingest import (
    Metadata,
    Passage,
    access_of,
    read_access,
    read_file,
    readable_files,
)

# Raise it when a change to the code changes the passages ingest makes
# of a file: the next run then reads every file again.
VERSION = 5


@dataclass
class Entry:
    fingerprint: str  # the SHA-256 of the file's bytes
    access: str  # who may read it, from access.toml
    passages: list[Passage]


def fingerprint(path: Path) -> str:
    """The SHA-256 of the file's bytes, as 64 hexadecimal digits."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store_path(folder: Path) -> Path:
    """Where ingest keeps the folder's passages between runs."""
    return folder / ".docqa" / "store.json"


def passage_from(saved: dict[str, Any]) -> Passage:
    """A passage as save_store wrote it, back as a Passage."""
    meta = Metadata(**saved["meta"])
    return Passage(saved["source"], saved["heading"], saved["text"], meta)


def load_store(store: Path) -> dict[str, Entry]:
    """Each file's entry from the last run; none if the store is missing
    or an older version of DocQA wrote it."""
    if not store.is_file():
        return {}
    saved = json.loads(store.read_text(encoding="utf-8"))
    if saved["version"] != VERSION:
        return {}
    entries = {}
    for name, entry in saved["files"].items():
        passages = [passage_from(passage) for passage in entry["passages"]]
        entries[name] = Entry(entry["fingerprint"], entry["access"], passages)
    return entries


def save_store(store: Path, entries: dict[str, Entry]) -> None:
    """Write every entry; a run stopped halfway leaves the old store."""
    store.parent.mkdir(parents=True, exist_ok=True)
    files = {name: asdict(entry) for name, entry in entries.items()}
    text = json.dumps({"version": VERSION, "files": files}, indent=1)
    partial = store.with_name(store.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(store)


# How far an ingest has come: for each access group, how many of its files
# are done and how many there are. One number for all of them would tell a
# customer how many staff files there are.
FilesRead = dict[str, tuple[int, int]]


def refresh(
    folder: Path,
    store: Path,
    progress: Callable[[FilesRead], None] | None = None,
) -> tuple[dict[str, Entry], dict[str, str], dict[str, Entry]]:
    """Bring the store up to date: read only the files that are new or
    changed, and drop the files that are gone. progress, when given, is
    called after each file with how many are done and how many there are,
    for each access group.

    Returns the new entries, each file's status ("new", "changed" or
    "unchanged"), and the old entries of the files that are gone.
    """
    old = load_store(store)
    public = read_access(folder)
    entries = {}
    status = {}
    paths = readable_files(folder)
    groups = [access_of(path.name, public) for path in paths]
    for done, path in enumerate(paths, start=1):
        digest = fingerprint(path)
        access = access_of(path.name, public)
        before = old.get(path.name)
        if before and (before.fingerprint, before.access) == (digest, access):
            entries[path.name] = before
            status[path.name] = "unchanged"
        else:
            entries[path.name] = Entry(
                digest, access, read_file(path, public)
            )
            status[path.name] = "changed" if before else "new"
        if progress:
            progress(
                {
                    group: (groups[:done].count(group), groups.count(group))
                    for group in sorted(set(groups))
                }
            )
    removed = {name: old[name] for name in old if name not in entries}
    save_store(store, entries)
    return entries, status, removed


def stored_passages(entries: dict[str, Entry]) -> list[Passage]:
    """Every passage of every entry, file after file."""
    return [
        passage for entry in entries.values() for passage in entry.passages
    ]
