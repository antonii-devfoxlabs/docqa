"""Every part a score depends on, each with a fingerprint: the questions
and labels it was measured on, the documents, the prompts, the models,
the settings and DocQA's own code. One fingerprint over all of them is
the run's version: two runs with the same version measured the same
thing, and two versions say which parts differ."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# A fingerprint is 64 hexadecimal digits. The first 12 are enough to
# tell versions apart by eye; files keep all 64.
SHOWN = 12


@dataclass(frozen=True)
class Part:
    """One thing a score depends on: its name, its kind, the fingerprint
    of what was used, and where that came from, for a person to read."""

    name: str
    kind: str
    fingerprint: str
    what: str


def text_fingerprint(text: str) -> str:
    """The SHA-256 of the text: one changed character changes it."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_fingerprint(path: Path) -> str:
    """The SHA-256 of the file's bytes, with Windows line endings read as
    Unix ones: Git on Windows may write a file with them, and the same
    file must give the same fingerprint on every system."""
    return hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()


def files_fingerprint(paths: list[Path], folder: Path) -> str:
    """One fingerprint for many files: each file's name, relative to
    folder, and its fingerprint, one line each, in name order. A file
    added, removed, renamed or changed changes it."""
    lines = sorted(
        f"{path.relative_to(folder).as_posix()} {file_fingerprint(path)}"
        for path in paths
    )
    return text_fingerprint("\n".join(lines))


def settings_fingerprint(settings: dict[str, Any]) -> str:
    """The fingerprint of the settings as JSON with the keys sorted: the
    same values in another order are the same settings."""
    return text_fingerprint(json.dumps(settings, sort_keys=True))


def code_part(package: Path) -> Part:
    """DocQA's own code: every Python file of the package."""
    paths = sorted(package.glob("*.py"))
    return Part(
        "code",
        "code",
        files_fingerprint(paths, package),
        f"src/docqa: {len(paths)} files",
    )


def model_revision(name: str) -> str | None:
    """The revision of a Hugging Face model on this computer: the commit
    of its repository that was downloaded. None when it is not there."""
    # Imported here, so the tests, which load no model, never need it.
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(name, "config.json")
    if not isinstance(found, str):
        return None
    # The file sits in .../snapshots/<revision>/config.json.
    return Path(found).parent.name


def model_part(role: str, name: str, revision: str | None) -> Part:
    """A model, by its name and the revision used. A hosted model has no
    revision: its name is all the provider shows."""
    if revision is None:
        return Part(role, "model", text_fingerprint(name), name)
    return Part(
        role,
        "model",
        text_fingerprint(f"{name}@{revision}"),
        f"{name} at {revision[:SHOWN]}",
    )


def combined(parts: list[Part]) -> str:
    """One fingerprint over every part's name and fingerprint: the run's
    version."""
    lines = sorted(f"{part.name} {part.fingerprint}" for part in parts)
    return text_fingerprint("\n".join(lines))


def save_versions(
    path: Path, parts: list[Part], settings: dict[str, Any]
) -> None:
    """Write the version, every part and the settings' values to a file."""
    saved = {
        "version": combined(parts),
        "parts": [asdict(part) for part in parts],
        "settings": settings,
    }
    path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")


def load_versions(path: Path) -> tuple[list[Part], dict[str, Any]]:
    """The parts and the settings' values saved in a file."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    parts = [Part(**part) for part in saved["parts"]]
    settings: dict[str, Any] = saved["settings"]
    return parts, settings


def changed_parts(first: list[Part], second: list[Part]) -> list[str]:
    """The names of the parts whose fingerprints differ, or that only one
    of the two has, in the first list's order."""
    before = {part.name: part.fingerprint for part in first}
    after = {part.name: part.fingerprint for part in second}
    names = list(before) + [name for name in after if name not in before]
    return [name for name in names if before.get(name) != after.get(name)]


def changed_settings(
    first: dict[str, Any], second: dict[str, Any]
) -> list[tuple[str, Any, Any]]:
    """Each setting whose value differs: its name, the first value and
    the second (None for a setting only one side has)."""
    names = list(first) + [name for name in second if name not in first]
    return [
        (name, first.get(name), second.get(name))
        for name in names
        if first.get(name) != second.get(name)
    ]
