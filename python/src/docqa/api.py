"""DocQA as a web API: each route, what it reads and what it sends back."""

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from docqa.answers import DECLINE
from docqa.generate import build_prompt as build_answer_text
from docqa.generate import cited_sources, generate_local
from docqa.ingest import Passage, skipped_files, without_duplicates
from docqa.providers import HOSTED, KEYS, has_key, hosted
from docqa.readers import READERS, allowed_numbers
from docqa.rerank import RERANK_DEPTH
from docqa.search import FUSE_DEPTH, Bm25Index, bm25_search, build_bm25, fuse
from docqa.store import (
    Entry,
    load_store,
    refresh,
    store_path,
    stored_passages,
)

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

    from docqa.compare import MeaningIndex
    from docqa.context import Generator

# Who is asking. For now the client says it, so anyone who can reach the
# server can say "staff". That is why docqa serve listens on this
# computer only, until the server checks who is asking itself.
Reader = Literal["customer", "staff"]

# How a search ranks the passages: the ways of docqa search. rerank, E5
# then the reranker, scores best on DocQA's evals, so it is the default.
Method = Literal["bm25", "meaning", "hybrid", "rerank"]

# The models POST /ask may answer with: four open-weight models on this
# computer, by their Hugging Face names, then one hosted model of each
# provider, by the name providers.py gives it.
AnswerModel = Literal[
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B-Instruct-2507",
    "microsoft/Phi-4-mini-instruct",
    "ibm-granite/granite-4.2-3b",
    "claude-haiku-5-5",
    "gemini-3.5-flash-lite",
    "gpt-6-luna",
]
PROVIDER_OF = {model: provider for provider, model in HOSTED.items()}

# How many passages POST /ask gives the model: as many as docqa ask.
ASK_PASSAGES = 3


class SearchRequest(BaseModel):
    """What a client sends to POST /search, as JSON."""

    # A misspelt field, such as "readr", is refused, not dropped: dropped,
    # it would turn a staff search into a customer's without a word.
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    reader: Reader = "customer"
    method: Method = "rerank"
    top: int = Field(default=3, ge=1, le=10)


class Hit(BaseModel):
    """One passage a search found, with the score its method gave it."""

    source: str
    heading: str
    text: str
    score: float


class SearchResponse(BaseModel):
    """What POST /search sends back: the question, how it was searched,
    and the passages."""

    question: str
    method: Method
    hits: list[Hit]


class AskRequest(BaseModel):
    """What a client sends to POST /ask, as JSON."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    reader: Reader = "customer"
    method: Method = "rerank"
    # The model of docqa ask --local: small enough for a laptop.
    model: AnswerModel = "Qwen/Qwen3-1.7B"


class AskResponse(BaseModel):
    """What POST /ask sends back: the answer, the files it cites, and the
    passages the model read, so a page can show each source."""

    question: str
    model: AnswerModel
    answer: str
    sources: list[str]
    passages: list[Hit]


class IngestResponse(BaseModel):
    """What POST /ingest sends back: the counts docqa ingest prints."""

    files: int
    passages: int
    read: list[str]
    unchanged: int
    removed: list[str]
    skipped: dict[str, str]


class Document(BaseModel):
    """One document a reader may see."""

    name: str
    title: str
    passages: int


@dataclass
class Library:
    """What every route reads: the store's entries, their passages and the
    BM25 index, all made from one ingest. An ingest makes a new Library
    and puts it in place of the old one; nothing changes one in place,
    so a request that started on the old one finishes on it."""

    entries: dict[str, Entry]
    passages: list[Passage]
    bm25: Bm25Index
    # The vectors a search by meaning compares with: made the first time
    # one is asked for, then kept with this Library.
    meaning: MeaningIndex | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def library_of(entries: dict[str, Entry]) -> Library:
    """A new Library made from the store's entries."""
    passages, _ = without_duplicates(stored_passages(entries))
    return Library(entries, passages, build_bm25(passages))


def read_library(folder: Path) -> Library:
    """A Library from the passages ingest saved for folder."""
    entries = load_store(store_path(folder))
    if not entries:
        raise ValueError(f"nothing ingested yet; run: docqa ingest {folder}")
    return library_of(entries)


def meaning_of(library: Library, folder: Path) -> MeaningIndex:
    """The Library's vectors for a search by meaning, made once. The
    lock keeps two requests from making them at the same time."""
    # Imported here, so the server starts without waiting for PyTorch.
    from docqa.compare import SETTINGS, meaning_index

    with library.lock:
        if library.meaning is None:
            library.meaning = meaning_index(
                SETTINGS["rerank"], library.passages, folder
            )
        return library.meaning


def declined(answer: str) -> bool:
    """Whether the answer gives up: its first or its last sentence says
    "I don't know". A model may put numbers on that sentence, or cite
    passages before it gives up; such numbers cite nothing."""
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    return sentences[0].startswith(DECLINE) or DECLINE in sentences[-1]


class Models:
    """The models the routes load the first time they need one. One local
    model is kept at a time: two of 4 billion parameters do not fit in
    16 GB beside each other. Its lock lets one request at a time load
    or run it; the next one waits."""

    def __init__(self) -> None:
        self.reranker_lock = threading.Lock()
        self.local_lock = threading.Lock()
        self.reranker_model: CrossEncoder | None = None
        self.local_name = ""
        self.local: Generator | None = None

    def reranker(self) -> CrossEncoder:
        from docqa.rerank import load_reranker

        with self.reranker_lock:
            if self.reranker_model is None:
                self.reranker_model = load_reranker()
            return self.reranker_model

    def answer(
        self, model: str, question: str, context: list[Passage]
    ) -> str:
        if model in PROVIDER_OF:
            provider = PROVIDER_OF[model]
            if not has_key(provider):
                # 503: the server cannot do this now. The client did
                # nothing wrong, so it is not a 4xx.
                raise HTTPException(
                    status_code=503,
                    detail=f"{KEYS[provider]} is not set on the server",
                )
            prompt = build_answer_text(question, context)
            return hosted(provider)("", prompt, 1000)
        with self.local_lock:
            if self.local_name != model:
                self.local = None
                # Imported here, so the server starts without PyTorch.
                from docqa.answers import free_memory
                from docqa.decompose import load_splitter

                free_memory()
                self.local = load_splitter(model)
                self.local_name = model
            assert self.local is not None
            return generate_local(self.local, question, context)


def create_app(folder: Path, models: Models | None = None) -> FastAPI:
    """The API over the passages ingest saved for folder. models loads
    the search and answer models; the tests hand in small fakes."""
    models = models or Models()
    # A one-item list, so the routes can put a new Library in its place.
    current = [read_library(folder)]
    ingesting = threading.Lock()
    app = FastAPI(
        title="DocQA",
        summary="Answers questions from a set of documents, with sources.",
    )

    def visible(library: Library, reader: Reader) -> dict[str, Document]:
        """Every document this reader may see, by file name."""
        documents = {}
        for name, entry in library.entries.items():
            if entry.access not in READERS[reader]:
                continue
            title = entry.passages[0].meta.title if entry.passages else name
            documents[name] = Document(
                name=name, title=title, passages=len(entry.passages)
            )
        return documents

    def ranked(
        library: Library,
        question: str,
        reader: Reader,
        method: Method,
        top: int,
    ) -> list[tuple[int, float]]:
        """The numbers and scores of the top passages this reader may
        read, best first, as the method ranks them."""
        passages = library.passages
        # Only the passages this reader may read go into the ranking, so
        # a staff passage cannot come back to a customer.
        allowed = allowed_numbers(passages, READERS[reader])
        found: list[tuple[int, float]]
        if method == "bm25":
            found = bm25_search(
                library.bm25, question, k=top, allowed=allowed
            )
        else:
            from docqa.embed import embed_question
            from docqa.parents import nearest_parents

            meaning = meaning_of(library, folder)
            vector = embed_question(meaning.model, question)
            kept = [
                (child, parent)
                for child, parent in zip(
                    meaning.vectors, meaning.parents, strict=True
                )
                if parent in allowed
            ]
            depth = {"meaning": top, "hybrid": FUSE_DEPTH}.get(
                method, RERANK_DEPTH
            )
            by_meaning = nearest_parents(
                vector,
                [child for child, _ in kept],
                [parent for _, parent in kept],
                k=depth,
            )
            if method == "meaning":
                found = by_meaning
            elif method == "hybrid":
                by_words = bm25_search(
                    library.bm25, question, k=FUSE_DEPTH, allowed=allowed
                )
                found = fuse(
                    [
                        [number for number, _ in by_meaning],
                        [number for number, _ in by_words],
                    ]
                )[:top]
            else:
                from docqa.rerank import rerank

                found = rerank(
                    models.reranker(),
                    question,
                    [
                        (number, passages[number - 1])
                        for number, _ in by_meaning
                    ],
                )[:top]
        return found

    def hits_of(
        library: Library, found: list[tuple[int, float]]
    ) -> list[Hit]:
        """Each found passage, with its score, as the client gets it."""
        hits = []
        for number, score in found:
            passage = library.passages[number - 1]
            hits.append(
                Hit(
                    source=passage.source,
                    heading=passage.heading,
                    text=passage.text,
                    score=round(score, 4),
                )
            )
        return hits

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/documents")
    def list_documents(reader: Reader = "customer") -> list[Document]:
        return list(visible(current[0], reader).values())

    @app.get("/documents/{name}")
    def get_document(name: str, reader: Reader = "customer") -> Document:
        documents = visible(current[0], reader)
        if name not in documents:
            # The same answer for a staff document as for a missing one,
            # so a customer cannot find out which staff documents exist.
            raise HTTPException(status_code=404, detail="No such document")
        return documents[name]

    @app.post("/ingest")
    def ingest() -> IngestResponse:
        # Two ingests at once would both write the store. The second is
        # refused at once rather than left waiting.
        if not ingesting.acquire(blocking=False):
            raise HTTPException(
                status_code=409, detail="An ingest is already running"
            )
        try:
            entries, status, removed = refresh(folder, store_path(folder))
            library = library_of(entries)
            current[0] = library
        finally:
            ingesting.release()
        read = [name for name, said in status.items() if said != "unchanged"]
        return IngestResponse(
            files=len(entries),
            passages=len(library.passages),
            read=read,
            unchanged=len(status) - len(read),
            removed=list(removed),
            skipped=skipped_files(folder),
        )

    @app.post("/search")
    def search(request: SearchRequest) -> SearchResponse:
        library = current[0]
        found = ranked(
            library,
            request.question,
            request.reader,
            request.method,
            request.top,
        )
        return SearchResponse(
            question=request.question,
            method=request.method,
            hits=hits_of(library, found),
        )

    # A plain def, not async def: a local model blocks while it writes.
    # FastAPI runs a def route on a worker thread, so every other request
    # is still answered meanwhile.
    @app.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        library = current[0]
        found = ranked(
            library,
            request.question,
            request.reader,
            request.method,
            ASK_PASSAGES,
        )
        # Best first, so [1] in the answer is the first passage.
        context = [library.passages[number - 1] for number, _ in found]
        answer = models.answer(request.model, request.question, context)
        sources = [] if declined(answer) else cited_sources(answer, context)
        return AskResponse(
            question=request.question,
            model=request.model,
            answer=answer,
            sources=sources,
            passages=hits_of(library, found),
        )

    return app
