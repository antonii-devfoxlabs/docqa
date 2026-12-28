"""Who may read which passages: each kind of reader, and the access groups
it may read."""

from typing import Literal

from docqa.ingest import Passage

# The kinds of reader: each user of the API is one of them.
Reader = Literal["customer", "staff"]

# A passage belongs to one access group, its document's access. A reader
# sees a passage when that group is in the reader's list. A customer is
# the default everywhere, so a search that forgets to say who is asking
# shows only what everyone may read.
READERS = {
    "customer": ["public"],
    "staff": ["public", "staff"],
}


def allowed_numbers(
    passages: list[Passage],
    groups: list[str],
    sources: list[str] | None = None,
) -> set[int]:
    """The numbers of the passages a reader with these groups may read,
    counted from 1; with sources, only those from these files."""
    allowed = set()
    for number, passage in enumerate(passages, start=1):
        if passage.meta.access not in groups:
            continue
        if sources and passage.source not in sources:
            continue
        allowed.add(number)
    return allowed
