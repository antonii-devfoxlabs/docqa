from pathlib import Path
from tempfile import TemporaryDirectory

from docqa.ingest import Passage
from docqa.store import refresh, stored_passages


def read_all(folder: Path) -> list[Passage]:
    """Every passage ingest makes of folder, with a store of its own."""
    with TemporaryDirectory() as scratch:
        entries, _, _ = refresh(folder, Path(scratch) / "store.json")
    return stored_passages(entries)
