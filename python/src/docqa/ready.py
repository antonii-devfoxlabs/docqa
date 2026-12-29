"""Check that the models a local answer needs are on this computer, before
the network is gone."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Needed:
    """A model a part of DocQA loads by itself, and what for."""

    name: str
    use: str


# What DocQA needs on this computer to read documents and answer about them
# with --rerank, in the order it uses them. The names are written out here,
# because the module of the embedding models loads PyTorch;
# tests/test_ready.py holds them to the names the other modules use.
NEEDED = (
    Needed(
        "ibm-granite/granite-embedding-107m-multilingual",
        "ingest: cuts long texts",
    ),
    Needed("Qwen/Qwen3-0.6B", "search: a line for each passage"),
    Needed("intfloat/multilingual-e5-small", "search: vectors"),
    Needed("BAAI/bge-reranker-v2-m3", "search: --rerank"),
    Needed("Qwen/Qwen3-1.7B", "answers: --local"),
)


def cache_folder() -> Path:
    """Where Hugging Face's libraries keep what they download."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE)


def bytes_here(name: str, cache: Path) -> int:
    """How many bytes of the model's weights are on this computer, or 0
    when a file is missing. A download that broke off leaves the small
    files, so config.json alone proves nothing."""
    snapshots = cache / f"models--{name.replace('/', '--')}" / "snapshots"
    for snapshot in sorted(snapshots.glob("*")):
        files = weight_files(snapshot)
        if files and all(file.exists() for file in files):
            return sum(file.stat().st_size for file in files)
    return 0


def weight_files(snapshot: Path) -> list[Path]:
    """The files that hold a model's weights: those its index names when
    they are cut into parts, or else every one there."""
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        parts = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return [snapshot / name for name in sorted(set(parts.values()))]
    return sorted(snapshot.glob("*.safetensors"))
