import json
from pathlib import Path

from docqa.versions import (
    Part,
    changed_parts,
    changed_settings,
    code_part,
    combined,
    file_fingerprint,
    files_fingerprint,
    load_versions,
    model_part,
    model_revision,
    save_versions,
    settings_fingerprint,
    text_fingerprint,
)


def test_one_character_changes_a_text_fingerprint() -> None:
    first = text_fingerprint("Answer from the passages below.")
    assert first == text_fingerprint("Answer from the passages below.")
    assert first != text_fingerprint("Answer from the passages below!")
    assert len(first) == 64


def test_windows_line_endings_give_the_same_file_fingerprint(
    tmp_path: Path,
) -> None:
    unix = tmp_path / "unix.json"
    windows = tmp_path / "windows.json"
    unix.write_bytes(b'[\n {"question": "Do you ship to Spain?"}\n]\n')
    windows.write_bytes(
        b'[\r\n {"question": "Do you ship to Spain?"}\r\n]\r\n'
    )
    assert file_fingerprint(unix) == file_fingerprint(windows)
    windows.write_bytes(b'[\r\n {"question": "Do you ship to Brazil?"}\r\n]')
    assert file_fingerprint(unix) != file_fingerprint(windows)


def test_files_fingerprint_sees_a_change_an_addition_and_a_rename(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.md").write_text(
        "Returns within 30 days.", encoding="utf-8"
    )
    (tmp_path / "b.md").write_text("We ship to Spain.", encoding="utf-8")

    def files() -> str:
        paths = sorted(tmp_path.iterdir())
        return files_fingerprint(paths, tmp_path)

    first = files()
    # The order the files are given in does not count.
    reversed_order = sorted(tmp_path.iterdir(), reverse=True)
    assert files_fingerprint(reversed_order, tmp_path) == first
    (tmp_path / "b.md").write_text("We ship to Brazil.", encoding="utf-8")
    changed = files()
    assert changed != first
    (tmp_path / "b.md").rename(tmp_path / "c.md")
    renamed = files()
    assert renamed not in (first, changed)
    (tmp_path / "d.md").write_text("", encoding="utf-8")
    assert files() not in (first, changed, renamed)


def test_settings_in_another_order_are_the_same_settings() -> None:
    first = settings_fingerprint({"part": "all", "seed": 1})
    assert first == settings_fingerprint({"seed": 1, "part": "all"})
    assert first != settings_fingerprint({"part": "all", "seed": 2})


def test_a_model_is_named_with_its_revision_when_it_has_one() -> None:
    local = model_part("judge model", "Qwen/Qwen3-4B", "cdbee75f17c0" * 3)
    assert local.what == "Qwen/Qwen3-4B at cdbee75f17c0"
    assert local.fingerprint == text_fingerprint(
        "Qwen/Qwen3-4B@" + "cdbee75f17c0" * 3
    )
    other = model_part("judge model", "Qwen/Qwen3-4B", "70d244cc86cc" * 3)
    assert other.fingerprint != local.fingerprint
    hosted = model_part("judge model", "claude-haiku-5-5", None)
    assert hosted.what == "claude-haiku-5-5"


def test_a_model_never_downloaded_has_no_revision() -> None:
    assert model_revision("docqa-tests/no-such-model") is None


def test_the_version_changes_with_any_part_and_not_with_their_order() -> None:
    parts = [
        Part("questions", "data", "1" * 64, "questions.json"),
        Part("labels", "data", "2" * 64, "grades.json"),
    ]
    version = combined(parts)
    assert combined(list(reversed(parts))) == version
    regraded = [parts[0], Part("labels", "data", "3" * 64, "grades.json")]
    assert combined(regraded) != version
    # Where a file came from is for people to read: it is no part of
    # the version.
    moved = [Part("questions", "data", "1" * 64, "elsewhere.json"), parts[1]]
    assert combined(moved) == version


def test_versions_are_saved_and_compared(tmp_path: Path) -> None:
    first = [
        Part("labels", "data", "2" * 64, "grades.json"),
        Part("judge prompt", "prompt", "4" * 64, "examples"),
    ]
    second = [
        Part("labels", "data", "2" * 64, "grades.json"),
        Part("judge prompt", "prompt", "5" * 64, "calibrated"),
        Part("code", "code", "6" * 64, "src/docqa: 1 files"),
    ]
    path = tmp_path / "versions.json"
    save_versions(path, first, {"part": "all", "seed": 1})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == combined(first)
    assert load_versions(path) == (first, {"part": "all", "seed": 1})
    assert changed_parts(first, second) == ["judge prompt", "code"]
    assert changed_parts(first, first) == []
    assert changed_settings(
        {"part": "all", "seed": 1}, {"part": "tune", "top": 3}
    ) == [("part", "all", "tune"), ("seed", 1, None), ("top", None, 3)]


def test_the_code_part_reads_every_python_file(tmp_path: Path) -> None:
    (tmp_path / "cli.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not code", encoding="utf-8")
    first = code_part(tmp_path)
    assert first.what == "src/docqa: 1 files"
    (tmp_path / "notes.txt").write_text("still not code", encoding="utf-8")
    assert code_part(tmp_path) == first
    (tmp_path / "cli.py").write_text("print('hello')\n", encoding="utf-8")
    assert code_part(tmp_path).fingerprint != first.fingerprint
