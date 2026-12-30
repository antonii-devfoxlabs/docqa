"""Every decision record has the parts that make it useful later."""

import re
from pathlib import Path

import pytest

DECISIONS = Path(__file__).parents[2] / "decisions"
PARTS = [
    "The question",
    "The rule",
    "What we measured",
    "Why",
    "Look again when",
]


def missing(record: str) -> list[str]:
    """What a record leaves out."""
    gaps = []
    if not re.search(r"^\d{1,2} \w+ \d{4}\. Decided: ", record, re.MULTILINE):
        gaps.append("the date and the decision")
    for part in PARTS:
        # A heading may say more: "Why we keep ours". It needs text below.
        if not re.search(rf"^## {part}\b.*\n\n[^#\s]", record, re.MULTILINE):
            gaps.append(part)
    return gaps


@pytest.mark.parametrize(
    "path",
    [path for path in DECISIONS.glob("*.md") if path.name != "README.md"],
    ids=lambda path: path.name,
)
def test_record_is_complete(path: Path) -> None:
    assert missing(path.read_text(encoding="utf-8")) == []


def test_record_is_listed() -> None:
    index = (DECISIONS / "README.md").read_text(encoding="utf-8")
    for path in DECISIONS.glob("*.md"):
        assert path.name == "README.md" or f"({path.name})" in index


def test_gaps_are_found() -> None:
    record = """# Search

30 December 2026. Decided: our own.

## The question

Which one?

## The rule

## Why we keep ours

It finds the same.
"""
    assert missing(record) == [
        "The rule",
        "What we measured",
        "Look again when",
    ]
    assert "the date and the decision" in missing("# Search\n\nOur own.\n")
