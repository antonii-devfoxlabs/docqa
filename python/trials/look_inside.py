"""What LlamaIndex does between a folder and an answer, step by step.

It takes the steps of quick_rag.py with a model that only keeps its
prompts. Every number it prints comes from a choice of the framework, or,
with --chosen, from one made here."""

import argparse
import tomllib
from functools import cache
from pathlib import Path
from typing import Any

from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.llms import CompletionResponse, MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pydantic import PrivateAttr
from transformers import AutoTokenizer

from docqa.embed import MODEL, PROMPTS

DOCUMENTS = Path("../documents")
# The most tokens E5 reads of one text; it drops the rest.
LIMIT = 512


class Recorder(MockLLM):
    """Stands where the model stands. It keeps every prompt it is sent,
    and it always answers ok."""

    _prompts: list[str] = PrivateAttr(default_factory=list)

    @property
    def prompts(self) -> list[str]:
        return self._prompts

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        self._prompts.append(prompt)
        return CompletionResponse(text="ok")


@cache
def tokenizer() -> Any:
    """E5's own tokenizer, loaded once."""
    return AutoTokenizer.from_pretrained(MODEL)


def tokens(text: str) -> list[int]:
    """The text as the tokens E5 reads."""
    return list(tokenizer()(text, verbose=False)["input_ids"])


def default_index() -> VectorStoreIndex:
    """The index of quick_rag.py: the framework makes every choice but
    the embedding model."""
    Settings.embed_model = HuggingFaceEmbedding(
        MODEL, cache_folder=HF_HUB_CACHE
    )
    documents = SimpleDirectoryReader(str(DOCUMENTS)).load_data()
    return VectorStoreIndex.from_documents(documents)


def public_files(folder: Path) -> list[str]:
    """The files everyone may read, from the folder's access.toml."""
    with (folder / "access.toml").open("rb") as file:
        return [str(folder / name) for name in tomllib.load(file)["public"]]


def only_name(path: str) -> dict[str, str]:
    """What the model is told about a file: its name, not its folders."""
    return {"file": Path(path).name}


def chosen_index() -> VectorStoreIndex:
    """The same steps, with four of the choices made by hand."""
    Settings.embed_model = HuggingFaceEmbedding(
        MODEL,
        cache_folder=HF_HUB_CACHE,
        query_instruction=PROMPTS[MODEL]["query"],
        text_instruction=PROMPTS[MODEL]["document"],
    )
    documents = SimpleDirectoryReader(
        input_files=public_files(DOCUMENTS), file_metadata=only_name
    ).load_data()
    splitter = SentenceSplitter(
        chunk_size=300, chunk_overlap=30, tokenizer=tokens
    )
    return VectorStoreIndex.from_documents(
        documents, transformations=[splitter]
    )


def report(index: VectorStoreIndex, question: str, top: int | None) -> str:
    """One line for each step, then every prompt the model was sent."""
    pieces = list(index.docstore.docs.values())
    files = {piece.ref_doc_id for piece in pieces}
    counts = [
        len(tokens(piece.get_content(MetadataMode.EMBED))) for piece in pieces
    ]
    long = [count for count in counts if count > LIMIT]
    unread = sum(count - LIMIT for count in long)
    model = Recorder(max_tokens=None)
    choice = {} if top is None else {"similarity_top_k": top}
    engine = index.as_query_engine(llm=model, **choice)
    found = engine.query(question).source_nodes
    lines = [
        f"read    {len(files)} files",
        f"cut     {len(pieces)} pieces, {len(long)} of them too long",
        f"embed   {sum(counts):,} tokens, {unread:,} of them never read",
        f"find    {len(found)} pieces",
    ]
    for piece in found:
        facts = piece.node.metadata
        name = facts.get("file") or facts["file_name"]
        lines.append(f"        {piece.score or 0:.3f} {name}")
    lines.append(f"ask     the model, {len(model.prompts)} time(s)")
    return "\n".join([*lines, *(f"\n{text}" for text in model.prompts)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--chosen", action="store_true")
    parser.add_argument("--top", type=int)
    options = parser.parse_args()
    index = chosen_index() if options.chosen else default_index()
    print(report(index, options.question, options.top))


if __name__ == "__main__":
    main()
