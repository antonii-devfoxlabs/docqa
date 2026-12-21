"""Keep the passages' vectors between searches, with what made them."""

import hashlib
import json
from pathlib import Path


def vectors_path(folder: Path, model_name: str, kind: str = "") -> Path:
    """One file of vectors per model, beside the store. A slash cannot
    be in a file name, so ibm-granite/granite-… becomes ibm-granite--….
    Another kind of text, such as "children", gets a file of its own, so
    each kind keeps its vectors when the other is embedded."""
    name = model_name.replace("/", "--")
    file_name = f"{name}.{kind}.json" if kind else f"{name}.json"
    return folder / ".docqa" / "vectors" / file_name


def text_key(text: str) -> str:
    """The SHA-256 of the text: the same text always gets the same key,
    whatever its passage number."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_vectors(
    path: Path, made_by: dict[str, str | int]
) -> dict[str, list[float]]:
    """The saved vectors by text key; none if the file is missing or was
    made by another version of DocQA, another model or another document
    prompt."""
    if not path.is_file():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["made_by"] != made_by:
        return {}
    vectors: dict[str, list[float]] = saved["vectors"]
    return vectors


def save_vectors(
    path: Path, made_by: dict[str, str | int], vectors: dict[str, list[float]]
) -> None:
    """Write the vectors and what made them; a run stopped halfway leaves
    the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"made_by": made_by, "vectors": vectors})
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)
