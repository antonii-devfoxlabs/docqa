"""docqa ready: a model counts only when all its weights are here."""

import json
import sys
from pathlib import Path

import pytest

from docqa import cli, ready
from docqa.context import GENERATOR
from docqa.embed import GRANITE, MODEL
from docqa.generate import LOCAL_MODEL
from docqa.models import MODELS
from docqa.ready import NEEDED, bytes_here
from docqa.rerank import RERANKER


def keep(cache: Path, name: str, *files: tuple[str, bytes]) -> Path:
    """A model's folder in the cache, as Hugging Face's library lays it
    out."""
    folder = cache / f"models--{name.replace('/', '--')}" / "snapshots" / "a1"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    for file, content in files:
        (folder / file).write_bytes(content)
    return folder


def index(*parts: str) -> tuple[str, bytes]:
    weights = {f"layer.{number}": part for number, part in enumerate(parts)}
    return (
        "model.safetensors.index.json",
        json.dumps({"weight_map": weights}).encode(),
    )


def test_a_model_in_one_file_is_here(tmp_path: Path) -> None:
    keep(tmp_path, "maker/one", ("model.safetensors", b"12345"))
    assert bytes_here("maker/one", tmp_path) == 5


def test_a_model_cut_into_parts_needs_every_part(tmp_path: Path) -> None:
    first, second = "model-1.safetensors", "model-2.safetensors"
    folder = keep(tmp_path, "maker/two", index(first, second), (first, b"12"))
    assert bytes_here("maker/two", tmp_path) == 0
    (folder / second).write_bytes(b"345")
    assert bytes_here("maker/two", tmp_path) == 5


def test_a_download_that_broke_off_is_not_here(tmp_path: Path) -> None:
    keep(tmp_path, "maker/broken")
    assert bytes_here("maker/broken", tmp_path) == 0
    assert bytes_here("maker/never", tmp_path) == 0


def test_the_needed_models_are_those_the_modules_load() -> None:
    assert [one.name for one in NEEDED] == [
        GRANITE,
        GENERATOR,
        MODEL,
        RERANKER,
        LOCAL_MODEL,
    ]


def test_every_needed_model_is_in_docqa_s_list() -> None:
    assert {one.name for one in NEEDED} <= {model.name for model in MODELS}


def test_ready_stops_until_every_model_is_here(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(ready, "cache_folder", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["docqa", "ready"])
    for one in NEEDED:
        if one.name != LOCAL_MODEL:
            keep(tmp_path, one.name, ("model.safetensors", b"1"))
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert "1 of 5 models are not on this" in str(stopped.value.code)
    assert "missing  answers: --local" in capsys.readouterr().out
    keep(tmp_path, LOCAL_MODEL, ("model.safetensors", b"1"))
    cli.main()
    assert "ready to work offline" in capsys.readouterr().out
