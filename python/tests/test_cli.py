import sys
from pathlib import Path

import pytest

from docqa.cli import main

DOCUMENTS = Path(__file__).parents[2] / "documents"


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["docqa", *arguments])
    main()


def test_ingest_counts_passages_per_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nOne.\n\n## Two\n\nTwo.\n")
    (tmp_path / "b.md").write_text("# B\n\nOne.\n")
    run(monkeypatch, "ingest", str(tmp_path))
    assert capsys.readouterr().out == (
        "a.md                        2 passages\n"
        "b.md                        1 passage\n"
        "2 files, 3 passages\n"
    )


def test_ingest_reads_the_ten_shop_documents(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "ingest", str(DOCUMENTS))
    assert capsys.readouterr().out.splitlines()[-1].startswith("10 files, ")


def test_ingest_refuses_a_missing_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "ingest", str(missing))
    assert stopped.value.code == f"docqa: {missing} is not a folder"
