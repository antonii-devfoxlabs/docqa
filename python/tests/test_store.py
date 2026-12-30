from pathlib import Path

import pytest

import docqa.store
from docqa.ingest import Passage, read_file
from docqa.store import (
    FilesRead,
    fingerprint,
    load_store,
    refresh,
    save_store,
    store_path,
    stored_passages,
)

POLICY = "# Returns policy\n\n## Unused items\n\nYou have 60 days.\n"


def test_the_fingerprint_is_the_sha256_of_the_bytes(tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_bytes(b"")
    assert fingerprint(path) == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_one_changed_byte_changes_the_fingerprint(tmp_path: Path) -> None:
    first = tmp_path / "a.md"
    second = tmp_path / "b.md"
    first.write_text("You have 60 days.")
    second.write_text("You have 60 days!")
    assert fingerprint(first) != fingerprint(second)


def test_the_store_sits_in_the_folder() -> None:
    assert store_path(Path("documents")) == Path(
        "documents/.docqa/store.json"
    )


def test_the_first_run_reads_every_file(documents: Path) -> None:
    entries, status, removed = refresh(documents, store_path(documents))
    assert set(status.values()) == {"new"}
    assert len(status) == 13
    assert removed == {}
    assert len(stored_passages(entries)) == 134


def test_refresh_reports_each_file_done(documents: Path) -> None:
    calls: list[FilesRead] = []
    refresh(documents, store_path(documents), calls.append)
    assert len(calls) == 13
    assert [sum(done for done, _ in call.values()) for call in calls] == list(
        range(1, 14)
    )
    # The totals are there from the first file on, one for each group.
    assert calls[0] == {"public": (1, 11), "staff": (0, 2)}
    assert calls[-1] == {"public": (11, 11), "staff": (2, 2)}
    calls.clear()
    # Unchanged files count too: the job's progress reaches the end.
    refresh(documents, store_path(documents), calls.append)
    assert calls[-1] == {"public": (11, 11), "staff": (2, 2)}


def test_a_second_run_reads_nothing(
    documents: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = store_path(documents)
    refresh(documents, store)
    read: list[str] = []

    def counting_read_file(path: Path, public: set[str]) -> list[Passage]:
        read.append(path.name)
        return read_file(path, public)

    monkeypatch.setattr(docqa.store, "read_file", counting_read_file)
    _, status, _ = refresh(documents, store)
    assert read == []
    assert set(status.values()) == {"unchanged"}


def test_an_edited_file_is_read_again(tmp_path: Path) -> None:
    store = tmp_path / "store.json"
    folder = tmp_path / "documents"
    folder.mkdir()
    policy = folder / "returns-policy.md"
    policy.write_text(POLICY.replace("60", "30"))
    (folder / "gift-cards.md").write_text("# Gift cards\n\nThree years.\n")
    refresh(folder, store)
    policy.write_text(POLICY)
    entries, status, _ = refresh(folder, store)
    assert status == {
        "gift-cards.md": "unchanged",
        "returns-policy.md": "changed",
    }
    assert (
        entries["returns-policy.md"].passages[0].text == "You have 60 days."
    )


def test_a_new_file_is_read(tmp_path: Path) -> None:
    store = tmp_path / "store.json"
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "returns-policy.md").write_text(POLICY)
    refresh(folder, store)
    (folder / "holiday-hours.md").write_text("# Holiday hours\n\nShut.\n")
    _, status, _ = refresh(folder, store)
    assert status == {
        "holiday-hours.md": "new",
        "returns-policy.md": "unchanged",
    }


def test_a_deleted_file_leaves_the_store(tmp_path: Path) -> None:
    store = tmp_path / "store.json"
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "returns-policy.md").write_text(POLICY)
    (folder / "lamp-shades.md").write_text("# Lamp shades\n\nLinen.\n")
    refresh(folder, store)
    (folder / "lamp-shades.md").unlink()
    entries, _, removed = refresh(folder, store)
    assert list(removed) == ["lamp-shades.md"]
    assert list(entries) == ["returns-policy.md"]
    # The next run, in a new process, finds no trace of it either.
    assert list(load_store(store)) == ["returns-policy.md"]


def test_a_change_to_access_toml_reads_the_file_again(tmp_path: Path) -> None:
    store = tmp_path / "store.json"
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "holiday-hours.md").write_text("# Holiday hours\n\nShut.\n")
    entries, _, _ = refresh(folder, store)
    assert entries["holiday-hours.md"].passages[0].meta.access == "staff"
    (folder / "access.toml").write_text('public = ["holiday-hours.md"]\n')
    entries, status, _ = refresh(folder, store)
    assert status == {"holiday-hours.md": "changed"}
    assert entries["holiday-hours.md"].passages[0].meta.access == "public"


def test_a_new_version_of_the_code_reads_every_file_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store.json"
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "returns-policy.md").write_text(POLICY)
    refresh(folder, store)
    monkeypatch.setattr(docqa.store, "VERSION", docqa.store.VERSION + 1)
    _, status, _ = refresh(folder, store)
    assert status == {"returns-policy.md": "new"}


def test_the_store_comes_back_as_it_was_saved(documents: Path) -> None:
    store = store_path(documents)
    entries, _, _ = refresh(documents, store)
    assert load_store(store) == entries


def test_a_run_stopped_while_saving_keeps_the_old_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store.json"
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "returns-policy.md").write_text(POLICY)
    entries, _, _ = refresh(folder, store)
    (folder / "gift-cards.md").write_text("# Gift cards\n\nThree years.\n")

    def stopped(self: Path, target: Path) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", stopped)
    with pytest.raises(KeyboardInterrupt):
        refresh(folder, store)
    monkeypatch.undo()
    assert load_store(store) == entries


def test_saving_an_empty_store_gives_back_nothing(tmp_path: Path) -> None:
    store = tmp_path / "store.json"
    save_store(store, {})
    assert load_store(store) == {}


def test_a_missing_store_has_no_entries(tmp_path: Path) -> None:
    assert load_store(tmp_path / "nowhere" / "store.json") == {}
