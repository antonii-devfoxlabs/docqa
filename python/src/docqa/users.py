"""Who may call the API: each user's name, what kind of reader they are,
and a fingerprint of their token. The server never keeps a token itself,
only its SHA-256, so a copy of users.json lets nobody in."""

import hashlib
import json
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from docqa.readers import READERS, Reader

# Every DocQA token starts with this, so a token pasted into a chat or a
# commit is easy to recognise and to search for.
PREFIX = "dq_"

# 32 random bytes: as hard to guess as a 256-bit key.
TOKEN_BYTES = 32


@dataclass(frozen=True)
class User:
    """A person or a program the server knows, and what they may read."""

    name: str
    reader: Reader


def user_of(name: str, entry: dict[str, str]) -> User:
    """One entry of users.json as a User; a reader DocQA does not know
    stops the server rather than guess what it may read."""
    if entry["reader"] not in READERS:
        raise ValueError(f"user {name}: no reader called {entry['reader']}")
    return User(name=name, reader=cast(Reader, entry["reader"]))


def users_path(folder: Path) -> Path:
    """Where the server keeps the folder's users, beside its jobs."""
    return folder / ".docqa" / "users.json"


def new_token() -> str:
    """A token nobody can guess: random bytes from the operating system,
    as URL-safe text."""
    return PREFIX + secrets.token_urlsafe(TOKEN_BYTES)


def fingerprint(token: str) -> str:
    """The SHA-256 of a token, as hex: what users.json keeps. A token is
    long and random, so a fast hash is enough; a password, which people
    choose, would need a slow one."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Users:
    """The users in users.json. The server reads the file again whenever
    it changes, so a user added or removed counts from the next request,
    with no restart."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.by_fingerprint: dict[str, User] = {}
        # Which version of the file by_fingerprint was read from: every
        # save replaces the file, so its inode changes even when two saves
        # fall in the same tick of the clock.
        self.read_at: tuple[int, int] | None = None

    def load(self) -> dict[str, dict[str, str]]:
        """The file's entries, by user name; none when it does not exist
        yet."""
        if not self.path.exists():
            return {}
        entries: dict[str, dict[str, str]] = json.loads(
            self.path.read_text(encoding="utf-8")
        )
        return entries

    def save(self, entries: dict[str, dict[str, str]]) -> None:
        """Write the whole file at once; a run stopped halfway leaves the
        old one."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".partial")
        partial.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        partial.replace(self.path)

    def add(self, name: str, reader: Reader) -> str:
        """A new user, or a new token for one who exists, which ends the
        old token. Returns the token: shown once, never kept."""
        token = new_token()
        entries = self.load()
        entries[name] = {"reader": reader, "token": fingerprint(token)}
        self.save(entries)
        return token

    def remove(self, name: str) -> bool:
        """Ends the user's token; False when there is no such user."""
        entries = self.load()
        if name not in entries:
            return False
        del entries[name]
        self.save(entries)
        return True

    def listed(self) -> list[User]:
        """Every user, by name."""
        return [
            user_of(name, entry)
            for name, entry in sorted(self.load().items())
        ]

    def find(self, token: str) -> User | None:
        """The user this token belongs to; None for a token the server
        does not know, or one that was ended."""
        with self.lock:
            version = None
            if self.path.exists():
                status = self.path.stat()
                version = (status.st_ino, status.st_mtime_ns)
            if version != self.read_at:
                self.by_fingerprint = {
                    entry["token"]: user_of(name, entry)
                    for name, entry in self.load().items()
                }
                self.read_at = version
            # Looked up by fingerprint: the token itself is never compared
            # with anything the server keeps.
            return self.by_fingerprint.get(fingerprint(token))
