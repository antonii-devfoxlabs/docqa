"""DocQA as a web API: each route, what it reads and what it sends back."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from docqa.ingest import without_duplicates
from docqa.readers import READERS, allowed_numbers
from docqa.search import bm25_search, build_bm25
from docqa.store import load_store, store_path, stored_passages

# Who is asking. For now the client says it, so anyone who can reach the
# server can say "staff". That is why docqa serve listens on this
# computer only, until the server checks who is asking itself.
Reader = Literal["customer", "staff"]


class SearchRequest(BaseModel):
    """What a client sends to POST /search, as JSON."""

    # A misspelt field, such as "readr", is refused, not dropped: dropped,
    # it would turn a staff search into a customer's without a word.
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    reader: Reader = "customer"
    top: int = Field(default=3, ge=1, le=10)


class Hit(BaseModel):
    """One passage a search found, with its BM25 score."""

    source: str
    heading: str
    text: str
    score: float


class SearchResponse(BaseModel):
    """What POST /search sends back: the question and the passages."""

    question: str
    hits: list[Hit]


class Document(BaseModel):
    """One document a reader may see."""

    name: str
    title: str
    passages: int


def create_app(folder: Path) -> FastAPI:
    """The API over the passages ingest saved for folder. They are read
    once, here: after docqa ingest, start the server again."""
    entries = load_store(store_path(folder))
    if not entries:
        raise ValueError(f"nothing ingested yet; run: docqa ingest {folder}")
    passages, _ = without_duplicates(stored_passages(entries))
    index = build_bm25(passages)
    app = FastAPI(
        title="DocQA",
        summary="Answers questions from a set of documents, with sources.",
    )

    def visible(reader: Reader) -> dict[str, Document]:
        """Every document this reader may see, by file name."""
        documents = {}
        for name, entry in entries.items():
            if entry.access not in READERS[reader]:
                continue
            title = entry.passages[0].meta.title if entry.passages else name
            documents[name] = Document(
                name=name, title=title, passages=len(entry.passages)
            )
        return documents

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/documents")
    def list_documents(reader: Reader = "customer") -> list[Document]:
        return list(visible(reader).values())

    @app.get("/documents/{name}")
    def get_document(name: str, reader: Reader = "customer") -> Document:
        documents = visible(reader)
        if name not in documents:
            # The same answer for a staff document as for a missing one,
            # so a customer cannot find out which staff documents exist.
            raise HTTPException(status_code=404, detail="No such document")
        return documents[name]

    @app.post("/search")
    def search(request: SearchRequest) -> SearchResponse:
        allowed = allowed_numbers(passages, READERS[request.reader])
        found = bm25_search(
            index, request.question, k=request.top, allowed=allowed
        )
        hits = []
        for number, score in found:
            passage = passages[number - 1]
            hits.append(
                Hit(
                    source=passage.source,
                    heading=passage.heading,
                    text=passage.text,
                    score=round(score, 2),
                )
            )
        return SearchResponse(question=request.question, hits=hits)

    return app
