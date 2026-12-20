import shutil
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).parents[2]
# A store left by your own docqa ingest would make every file unchanged.
NO_STORE = shutil.ignore_patterns(".docqa")


@pytest.fixture
def documents(tmp_path: Path) -> Path:
    """A copy of documents/ without its store, so each test starts clean."""
    return shutil.copytree(
        REPOSITORY / "documents", tmp_path / "documents", ignore=NO_STORE
    )


@pytest.fixture
def samples(tmp_path: Path) -> Path:
    """A copy of samples/ without its store, so each test starts clean."""
    return shutil.copytree(
        REPOSITORY / "samples", tmp_path / "samples", ignore=NO_STORE
    )
