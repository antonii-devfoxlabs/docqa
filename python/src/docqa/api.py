"""DocQA as a web API: each route, what it reads and what it sends back."""

import queue
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NamedTuple,
    get_args,
)

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Response
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import models_json_schema

from docqa.answers import DECLINE
from docqa.cache import Cache, Kept, Key, same_question, version_of
from docqa.feedback import Answers, Rating, Ratings, feedback_path
from docqa.generate import (
    LOCAL_TOKENS,
    cited_sources,
    generate_local,
    stream_local,
)
from docqa.generate import build_prompt as build_answer_text
from docqa.ingest import Passage, skipped_files, without_duplicates
from docqa.jobs import Job, Jobs, Status, jobs_path
from docqa.models import original
from docqa.offline import OfflineError, refuse_hosted
from docqa.providers import HOSTED, KEYS, has_key, hosted, streamed
from docqa.readers import READERS, Reader, allowed_numbers
from docqa.rerank import RERANK_DEPTH
from docqa.search import FUSE_DEPTH, Bm25Index, bm25_search, build_bm25, fuse
from docqa.server import ServedModel, ServerError, ask_server, stream_server
from docqa.store import (
    Entry,
    FilesRead,
    load_store,
    refresh,
    store_path,
    stored_passages,
)
from docqa.users import User, Users, users_path

if TYPE_CHECKING:
    from openai import OpenAI
    from sentence_transformers import CrossEncoder

    from docqa.compare import MeaningIndex
    from docqa.context import Generator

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

# The version of the contract, openapi.json. Its first number goes up
# when a change can break a client that worked before: a field gone from
# a reply, a new required field in a request, a route gone.
CONTRACT_VERSION = "1.2.2"


class SearchRequest(BaseModel):
    """What a client sends to POST /search, as JSON."""

    # A field the model does not have is refused, not dropped: a misspelt
    # "methd" would otherwise run another search without a word, and a
    # "reader" gets 422, since who reads comes from the token alone.
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=500)
    method: Method = Field(
        default="rerank", description="How the passages are ranked."
    )
    top: int = Field(
        default=3, ge=1, le=10, description="How many passages come back."
    )


class Hit(BaseModel):
    """One passage a search found, with the score its method gave it."""

    source: str = Field(description="The file the passage comes from.")
    heading: str
    text: str
    score: float = Field(
        description="How well it matches, by the method's own scale: "
        "compare scores of one reply only."
    )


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
    method: Method = Field(
        default="rerank", description="How the passages are ranked."
    )
    # The model of docqa ask --local: small enough for a laptop.
    model: AnswerModel = Field(
        default="Qwen/Qwen3-1.7B",
        description="The model that writes the answer. A hosted one needs "
        "its provider's key on the server, or the reply is 503.",
    )


class AskResponse(BaseModel):
    """What POST /ask sends back: the answer, the files it cites, the
    passages the model read, so a page can show each source, and whether
    the answer came from the cache."""

    question: str
    model: AnswerModel
    answer: str
    sources: list[str] = Field(
        description="The files the answer cites; empty when it declines or "
        "cites none."
    )
    declined: bool = Field(
        description="True when the answer says it does not know: the "
        "passages it read do not answer the question."
    )
    passages: list[Hit] = Field(
        description="What the model read, best first."
    )
    cached: bool = Field(
        description="True when the answer came from the cache, not the model."
    )
    id: str = Field(
        description="This answer's id: send it to POST /feedback to rate "
        "the answer."
    )


class Piece(BaseModel):
    """The data of one token event of POST /ask/stream: the next piece of
    the answer, as the model wrote it."""

    text: str


class Finished(BaseModel):
    """The data of the done event that ends POST /ask/stream: the whole
    answer, checked, and the files it cites."""

    question: str
    model: AnswerModel
    answer: str
    sources: list[str]
    declined: bool = Field(
        description="True when the answer says it does not know: the "
        "passages it read do not answer the question."
    )
    cached: bool
    id: str = Field(
        description="This answer's id: send it to POST /feedback to rate "
        "the answer."
    )


class Failed(BaseModel):
    """The data of an error event: why the answer stopped before its end.
    No done event follows, so what came before is not a whole answer."""

    detail: str


class Asked(NamedTuple):
    """A streamed question's body, who asked it, and the event that tells
    its model to stop."""

    request: AskRequest
    user: User
    stop: threading.Event


class Me(BaseModel):
    """What GET /me sends back: who the server takes the caller to be."""

    name: str
    reader: Reader


class IngestResult(BaseModel):
    """What a finished ingest did, as one reader may see it: the counts
    docqa ingest prints, over the files this reader may read."""

    files: int
    passages: int
    read: list[str]
    unchanged: int
    removed: list[str]
    skipped: dict[str, str]
    forgotten: int = Field(
        description="How many of this reader's kept answers the ingest made "
        "stale."
    )


class JobView(BaseModel):
    """What POST /ingest and GET /jobs/{id} send back: where a job is,
    how far it has come and, once it is done, what it did."""

    id: str
    status: Status
    step: str
    files_done: int = Field(
        description="How many of the files you may read are done."
    )
    files_total: int = Field(
        description="How many files you may read there are."
    )
    created: str
    started: str | None
    finished: str | None
    result: IngestResult | None
    error: str | None = Field(
        description="Why the job failed: the whole text for staff only."
    )


class FeedbackRequest(BaseModel):
    """What a client sends to POST /feedback, as JSON: which answer, and
    whether it was right."""

    model_config = ConfigDict(extra="forbid")

    answer_id: str = Field(
        min_length=1,
        max_length=64,
        description="The id of the answer, from POST /ask or the done event.",
    )
    rating: Rating = Field(
        description="up: the answer was right; down: it was wrong."
    )
    note: str = Field(
        default="",
        max_length=500,
        description="What was wrong, in the reader's words.",
    )


class Rated(BaseModel):
    """What POST /feedback sends back: the rating as the server kept it.
    A second rating of the same answer takes the first one's place."""

    answer_id: str
    rating: Rating
    note: str


class Problem(BaseModel):
    """What a refused request sends back: one sentence for a person."""

    detail: str


class Health(BaseModel):
    """What GET /health sends back."""

    status: Literal["ok"]


# What a route's responses= takes: a status, and its part of the contract.
Responses = dict[int | str, dict[str, Any]]


def schema_of(model: str) -> dict[str, Any]:
    """A pointer to one of the contract's models."""
    return {"$ref": f"#/components/schemas/{model}"}


def refusal(why: str) -> dict[str, Any]:
    """One refused status in the contract: its body is a Problem, as JSON,
    also on a route whose success is a stream of events."""
    return {
        "description": why,
        "content": {"application/json": {"schema": schema_of("Problem")}},
    }


# The statuses the routes answer besides their own, as the contract lists
# them. Without these, the description says only what FastAPI can see:
# the success and the 422 of a bad body.
NOT_SIGNED_IN: Responses = {
    401: refusal("No token, another scheme, or an unknown or ended token.")
}
NOT_STAFF: Responses = {
    403: refusal("Signed in, but only staff may do this.")
}
NO_DOCUMENT: Responses = {
    404: refusal("No such document, or one you may not read.")
}
NO_JOB: Responses = {404: refusal("No such job.")}
NO_ANSWER: Responses = {
    404: refusal(
        "No such answer: an unknown id, another user's answer, or one "
        "given before the server last started."
    )
}
NO_KEY: Responses = {
    503: refusal(
        "A model this server cannot ask now: a hosted one whose key it does "
        "not have, or one its inference server does not run."
    )
}


def event(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """One kind of server-sent event: its name and the JSON in its data."""
    return {
        "title": name,
        "properties": {
            "event": {"const": name},
            "data": {
                "type": "string",
                "contentMediaType": "application/json",
                "contentSchema": data,
            },
        },
        "required": ["event", "data"],
    }


# The events of POST /ask/stream, in the order they come: passages once,
# token many times, then done, or error if the answer breaks off.
EVENTS = {
    "oneOf": [
        event("passages", {"type": "array", "items": schema_of("Hit")}),
        event("token", schema_of("Piece")),
        event("done", schema_of("Finished")),
        event("error", schema_of("Failed")),
    ]
}
STREAM: Responses = {
    200: {
        "description": "Server-sent events: passages, each token, then "
        "done, or error if the answer breaks off.",
        "content": {"text/event-stream": {"itemSchema": EVENTS}},
    }
}
LOCATION: Responses = {
    202: {
        "headers": {
            "Location": {
                "description": "Where to ask how far the job has come.",
                "schema": {"type": "string"},
            }
        }
    }
}


def operation_id(route: APIRoute) -> str:
    """A route's operationId is its function's name: ask, get_job. A
    client made from the contract calls its methods by these names."""
    return route.name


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
    # The version of what each reader may read in this Library: the
    # cache keys an answer with it.
    versions: dict[str, str]
    # The vectors a search by meaning compares with: made the first time
    # one is asked for, then kept with this Library.
    meaning: MeaningIndex | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def library_of(entries: dict[str, Entry]) -> Library:
    """A new Library made from the store's entries."""
    passages, _ = without_duplicates(stored_passages(entries))
    versions = {reader: version_of(entries, reader) for reader in READERS}
    return Library(entries, passages, build_bm25(passages), versions)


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

    def check(self, model: str) -> None:
        """Refuse a hosted model whose key this server does not have."""
        if model in PROVIDER_OF:
            provider = PROVIDER_OF[model]
            try:
                refuse_hosted(provider)
            except OfflineError as error:
                raise HTTPException(
                    status_code=503, detail=str(error)
                ) from error
            if not has_key(provider):
                # 503: the server cannot do this now. The client did
                # nothing wrong, so it is not a 4xx.
                raise HTTPException(
                    status_code=503,
                    detail=f"{KEYS[provider]} is not set on the server",
                )

    def local_model(self, model: str) -> Generator:
        """The local model, loaded the first time it is asked for. The
        caller holds local_lock."""
        if self.local_name != model:
            self.local = None
            # Imported here, so the server starts without PyTorch.
            from docqa.answers import free_memory
            from docqa.decompose import load_splitter

            free_memory()
            self.local = load_splitter(model)
            self.local_name = model
        assert self.local is not None
        return self.local

    def answer(
        self, model: str, question: str, context: list[Passage]
    ) -> str:
        self.check(model)
        if model in PROVIDER_OF:
            prompt = build_answer_text(question, context)
            return hosted(PROVIDER_OF[model])("", prompt, 1000)
        with self.local_lock:
            return generate_local(self.local_model(model), question, context)

    def write(
        self,
        model: str,
        question: str,
        context: list[Passage],
        put: Callable[[str], None],
        stop: threading.Event,
    ) -> None:
        """The answer, piece by piece: put gets each piece as the model
        writes it. Stops early once stop is set."""
        if model in PROVIDER_OF:
            prompt = build_answer_text(question, context)
            pieces = streamed(PROVIDER_OF[model])("", prompt, 1000)
            try:
                for piece in pieces:
                    if stop.is_set():
                        break
                    put(piece)
            finally:
                # Closes the connection to the provider now, not when
                # Python gets round to it.
                close = getattr(pieces, "close", None)
                if close is not None:
                    close()
            return
        with self.local_lock:
            stream_local(
                self.local_model(model), question, context, put, stop
            )


class ServerModels(Models):
    """The same models, except that an inference server writes the local
    answers. There is no lock around them: the server itself works on
    several answers at once, and keeps the rest in a queue."""

    def __init__(self, client: OpenAI, served: ServedModel) -> None:
        super().__init__()
        self.client = client
        self.served = served
        # The server may run a converted copy; the API calls a model by the
        # name its makers gave it.
        self.name = original(served.name)
        if self.name not in get_args(AnswerModel):
            raise ServerError(
                f"the server runs {served.label}, which is not one of the "
                "models POST /ask answers with"
            )

    def check(self, model: str) -> None:
        super().check(model)
        if model not in PROVIDER_OF and model != self.name:
            raise HTTPException(
                status_code=503,
                detail=f"The inference server runs {self.name}, not {model}",
            )

    def answer(
        self, model: str, question: str, context: list[Passage]
    ) -> str:
        if model in PROVIDER_OF:
            return super().answer(model, question, context)
        prompt = build_answer_text(question, context)
        try:
            return ask_server(self.client, self.served, prompt, LOCAL_TOKENS)
        except ServerError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    def write(
        self,
        model: str,
        question: str,
        context: list[Passage],
        put: Callable[[str], None],
        stop: threading.Event,
    ) -> None:
        if model in PROVIDER_OF:
            return super().write(model, question, context, put, stop)
        prompt = build_answer_text(question, context)
        stream_server(
            self.client, self.served, prompt, LOCAL_TOKENS, put, stop
        )


def create_app(folder: Path, models: Models | None = None) -> FastAPI:
    """The API over the passages ingest saved for folder. models loads
    the search and answer models; the tests hand in small fakes."""
    models = models or Models()
    # A one-item list, so the routes can put a new Library in its place.
    current = [read_library(folder)]
    jobs = Jobs(jobs_path(folder))
    users = Users(users_path(folder))
    cache = Cache()
    answers = Answers()
    ratings = Ratings(feedback_path(folder))
    # Reads "Authorization: Bearer <token>". With no such header it
    # answers 401 itself, before any route runs.
    bearer = HTTPBearer(description="A token from docqa user add.")

    def current_user(
        credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)],
    ) -> User:
        """Who is asking, from the token in the request's header: the one
        place every route learns it. Nothing the client writes in a body
        or a query string decides what they may read."""
        user = users.find(credentials.credentials)
        if user is None:
            raise HTTPException(
                status_code=401,
                detail="Unknown or ended token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return user

    def staff_only(user: Annotated[User, Depends(current_user)]) -> User:
        """For routes only staff may use: 403 for anyone else. They are
        signed in; they may just not do this."""
        if user.reader != "staff":
            raise HTTPException(
                status_code=403, detail="Only staff may do this"
            )
        return user

    def run_ingest(report: Callable[..., None]) -> dict[str, Any]:
        """One ingest job: read the new and changed files, make the new
        library's vectors, then put it in the old one's place."""

        def files_read(files: FilesRead) -> None:
            report(files=files)

        entries, status, removed = refresh(
            folder, store_path(folder), files_read
        )
        library = library_of(entries)
        # Made here, in the job, so the first search after the ingest
        # does not wait for them.
        report(step="making vectors")
        meaning_of(library, folder)
        current[0] = library
        # After the swap: an answer still being written on the old
        # library is kept under its old version, and no request asks for
        # that version any more.
        forgotten = cache.forget_older(library.versions)
        passages: dict[str, int] = {}
        for passage in library.passages:
            passages[passage.source] = passages.get(passage.source, 0) + 1
        files = {
            name: {
                "access": entry.access,
                "status": status[name],
                "passages": passages.get(name, 0),
            }
            for name, entry in entries.items()
        }
        for name, entry in removed.items():
            files[name] = {
                "access": entry.access,
                "status": "removed",
                "passages": 0,
            }
        return {
            "files": files,
            "skipped": skipped_files(folder),
            "forgotten": forgotten,
        }

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Before the yield: when the server starts. After: when it stops.
        jobs.start(run_ingest)
        yield
        jobs.stop()

    app = FastAPI(
        title="DocQA",
        summary="Answers questions from a set of documents, with sources.",
        version=CONTRACT_VERSION,
        lifespan=lifespan,
        generate_unique_id_function=operation_id,
    )
    plain_openapi = app.openapi

    def openapi() -> dict[str, Any]:
        """FastAPI's description, plus the models that the refusals and
        the stream's events point at. No route returns them as its own
        JSON, so FastAPI does not list them by itself."""
        first = app.openapi_schema is None
        description = plain_openapi()
        if first:
            _, events = models_json_schema(
                [
                    (model, "serialization")
                    for model in (Problem, Piece, Finished, Failed)
                ],
                ref_template="#/components/schemas/{model}",
            )
            description["components"]["schemas"].update(events["$defs"])
        return description

    app.openapi = openapi  # type: ignore[method-assign]
    # Where a test can look at what the server keeps.
    app.state.cache = cache
    app.state.answers = answers

    def view(job: Job, reader: Reader) -> JobView:
        """The job as this reader may see it: no file they may not read,
        not its name, and not one more in a count."""
        # Added up here, never sent whole: a customer who compared the
        # totals of two jobs could tell that a staff file was added.
        counts = [
            count
            for group, count in job.files.items()
            if group in READERS[reader]
        ]
        error = job.error
        if error is not None and reader != "staff":
            # The text may name the file that broke.
            error = "The ingest failed. Staff can see why."
        result = None
        if job.result is not None:
            files = {
                name: file
                for name, file in job.result["files"].items()
                if file["access"] in READERS[reader]
            }
            kept = [f for f in files.values() if f["status"] != "removed"]
            result = IngestResult(
                files=len(kept),
                passages=sum(file["passages"] for file in kept),
                read=[
                    name
                    for name, file in files.items()
                    if file["status"] in ("new", "changed")
                ],
                unchanged=sum(f["status"] == "unchanged" for f in kept),
                removed=[
                    name
                    for name, file in files.items()
                    if file["status"] == "removed"
                ],
                # A file DocQA could not read has no access yet: only
                # staff see it.
                skipped=job.result["skipped"] if reader == "staff" else {},
                forgotten=job.result.get("forgotten", {}).get(reader, 0),
            )
        return JobView(
            id=job.id,
            status=job.status,
            step=job.step,
            files_done=sum(done for done, _ in counts),
            files_total=sum(total for _, total in counts),
            created=job.created,
            started=job.started,
            finished=job.finished,
            result=result,
            error=error,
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

    def passages_of(
        library: Library, found: list[tuple[int, float]]
    ) -> list[tuple[Passage, float]]:
        """Each found passage itself, with its score."""
        return [
            (library.passages[number - 1], score) for number, score in found
        ]

    def hits_of(found: list[tuple[Passage, float]]) -> list[Hit]:
        """Each found passage, with its score, as the client gets it."""
        return [
            Hit(
                source=passage.source,
                heading=passage.heading,
                text=passage.text,
                score=round(score, 4),
            )
            for passage, score in found
        ]

    def key_of(library: Library, reader: Reader, request: AskRequest) -> Key:
        """Everything an answer depends on. The reader and the version
        come from the library the request reads and the user the token
        found, never from the request: a key without them would hand
        one reader's answer to another."""
        return Key(
            reader=reader,
            version=library.versions[reader],
            model=request.model,
            method=request.method,
            question=same_question(request.question),
        )

    def remembered(
        library: Library, user: User, request: AskRequest, kept: Kept
    ) -> str:
        """Remember a whole answer for feedback; its new id. A kept
        answer gets a new id each time it is given: a rating names the
        answer one reader saw, at one time."""
        given = answers.give(
            user=user.name,
            reader=user.reader,
            question=request.question,
            model=request.model,
            method=request.method,
            answer=kept.answer,
            sources=kept.sources,
            passages=[
                {
                    "source": passage.source,
                    "heading": passage.heading,
                    "text": passage.text,
                }
                for passage, _ in kept.found
            ],
            version=library.versions[user.reader],
        )
        return given.id

    # The one route anyone may call: it says the server runs, and nothing
    # about the documents.
    @app.get("/health")
    def health() -> Health:
        """Says the server runs. The one route that needs no token."""
        return Health(status="ok")

    # Every other route hangs on this router, and the router asks for the
    # user before any of them runs: a route added later cannot forget.
    # Its responses go into every route's part of the contract too.
    signed_in = APIRouter(
        dependencies=[Depends(current_user)], responses=NOT_SIGNED_IN
    )

    @signed_in.get("/me")
    def me(user: Annotated[User, Depends(current_user)]) -> Me:
        """Who the server takes you to be, from your token."""
        return Me(name=user.name, reader=user.reader)

    @signed_in.get("/documents")
    def list_documents(
        user: Annotated[User, Depends(current_user)],
    ) -> list[Document]:
        """Every document you may read."""
        return list(visible(current[0], user.reader).values())

    @signed_in.get("/documents/{name}", responses=NO_DOCUMENT)
    def get_document(
        name: str, user: Annotated[User, Depends(current_user)]
    ) -> Document:
        """One document you may read, by its file name."""
        documents = visible(current[0], user.reader)
        if name not in documents:
            # The same answer for a staff document as for a missing one,
            # so a customer cannot find out which staff documents exist.
            raise HTTPException(status_code=404, detail="No such document")
        return documents[name]

    # 202 Accepted: the work is taken on, not done. The worker reads the
    # files; the Location header says where to ask how far it has come.
    # Only staff start an ingest: it reads every file in the folder.
    @signed_in.post(
        "/ingest", status_code=202, responses=NOT_STAFF | LOCATION
    )
    def ingest(
        response: Response, user: Annotated[User, Depends(staff_only)]
    ) -> JobView:
        """Start reading new and changed files, in a background job."""
        job = jobs.submit()
        response.headers["Location"] = f"/jobs/{job.id}"
        return view(job, user.reader)

    @signed_in.get("/jobs/{job_id}", responses=NO_JOB)
    def get_job(
        job_id: str, user: Annotated[User, Depends(current_user)]
    ) -> JobView:
        """Where an ingest job is, and what it did, as you may see it."""
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="No such job")
        return view(job, user.reader)

    @signed_in.post("/search")
    def search(
        request: SearchRequest, user: Annotated[User, Depends(current_user)]
    ) -> SearchResponse:
        """The passages you may read that best match the question."""
        library = current[0]
        found = ranked(
            library,
            request.question,
            user.reader,
            request.method,
            request.top,
        )
        return SearchResponse(
            question=request.question,
            method=request.method,
            hits=hits_of(passages_of(library, found)),
        )

    # A plain def, not async def: a local model blocks while it writes.
    # FastAPI runs a def route on a worker thread, so every other request
    # is still answered meanwhile.
    @signed_in.post("/ask", responses=NO_KEY)
    def ask(
        request: AskRequest, user: Annotated[User, Depends(current_user)]
    ) -> AskResponse:
        """An answer from the passages you may read, with its sources."""
        models.check(request.model)
        # Read once: the key and the answer come from the same library,
        # even if an ingest swaps in a new one meanwhile.
        library = current[0]
        key = key_of(library, user.reader, request)
        kept = cache.get(key)
        cached = kept is not None
        if kept is None:
            found = ranked(
                library,
                request.question,
                user.reader,
                request.method,
                ASK_PASSAGES,
            )
            # Best first, so [1] in the answer is the first passage.
            context = [library.passages[number - 1] for number, _ in found]
            answer = models.answer(request.model, request.question, context)
            sources = (
                [] if declined(answer) else cited_sources(answer, context)
            )
            kept = Kept(answer, sources, passages_of(library, found))
            cache.put(key, kept)
        return AskResponse(
            question=request.question,
            model=request.model,
            answer=kept.answer,
            sources=kept.sources,
            declined=declined(kept.answer),
            passages=hits_of(kept.found),
            cached=cached,
            id=remembered(library, user, request, kept),
        )

    def guard(
        request: AskRequest, user: Annotated[User, Depends(current_user)]
    ) -> Iterator[Asked]:
        """Reads the body of POST /ask/stream, so it is checked once. It
        checks the request before the response starts, so a refused
        request still gets its own status. After the yield, when the
        response has ended, it tells the model to stop. This also
        happens when the client leaves early."""
        models.check(request.model)
        asked = Asked(request=request, user=user, stop=threading.Event())
        yield asked
        asked.stop.set()

    # The same answer as POST /ask, as server-sent events: the passages,
    # then each piece of the answer as the model writes it, then done.
    @signed_in.post(
        "/ask/stream",
        response_class=EventSourceResponse,
        responses=STREAM | NO_KEY,
    )
    def ask_stream(
        asked: Annotated[Asked, Depends(guard)],
    ) -> Iterator[ServerSentEvent]:
        """The answer of POST /ask, piece by piece, as the model writes it."""
        request, user, stop = asked
        library = current[0]
        key = key_of(library, user.reader, request)
        kept = cache.get(key)
        if kept is not None:
            # A kept answer streams too: its passages, the whole text as
            # one piece, then done, so a client reads it the same way.
            yield ServerSentEvent(event="passages", data=hits_of(kept.found))
            yield ServerSentEvent(event="token", data=Piece(text=kept.answer))
            yield ServerSentEvent(
                event="done",
                data=Finished(
                    question=request.question,
                    model=request.model,
                    answer=kept.answer,
                    sources=kept.sources,
                    declined=declined(kept.answer),
                    cached=True,
                    id=remembered(library, user, request, kept),
                ),
            )
            return
        found = ranked(
            library,
            request.question,
            user.reader,
            request.method,
            ASK_PASSAGES,
        )
        context = [library.passages[number - 1] for number, _ in found]
        yield ServerSentEvent(
            event="passages", data=hits_of(passages_of(library, found))
        )
        # The model writes on a thread of its own and puts each piece in
        # the queue; None says it has finished.
        pieces: queue.Queue[str | Exception | None] = queue.Queue()

        def write() -> None:
            try:
                models.write(
                    request.model, request.question, context, pieces.put, stop
                )
            except Exception as error:
                pieces.put(error)
            pieces.put(None)

        threading.Thread(
            target=write, name="docqa-answer", daemon=True
        ).start()
        answer = ""
        while (piece := pieces.get()) is not None:
            if isinstance(piece, Exception):
                # The status, 200, went out when the stream started, so
                # the stream itself must say that the answer broke off.
                failed = Failed(detail=f"{type(piece).__name__}: {piece}")
                yield ServerSentEvent(event="error", data=failed)
                return
            answer += piece
            yield ServerSentEvent(event="token", data=Piece(text=piece))
        answer = answer.strip()
        # Checked only now: a decline or a citation shows in the whole
        # answer, not in a piece of it.
        sources = [] if declined(answer) else cited_sources(answer, context)
        whole = Kept(answer, sources, passages_of(library, found))
        finished = Finished(
            question=request.question,
            model=request.model,
            answer=answer,
            sources=sources,
            declined=declined(answer),
            cached=False,
            id=remembered(library, user, request, whole),
        )
        # Only a whole answer is kept: one that broke off returned above,
        # and one whose client left was stopped part-way.
        if not stop.is_set():
            cache.put(key, whole)
        yield ServerSentEvent(event="done", data=finished)

    # A reader's verdict on one answer. The body names the answer by its
    # id alone: the question, the answer and the passages come from what
    # the server remembers, never from the client.
    @signed_in.post("/feedback", responses=NO_ANSWER)
    def feedback(
        request: FeedbackRequest,
        user: Annotated[User, Depends(current_user)],
    ) -> Rated:
        """Rate an answer you were given: up when it was right, down when
        it was wrong, with a note on what was wrong."""
        given = answers.find(request.answer_id, user.name)
        if given is None:
            raise HTTPException(status_code=404, detail="No such answer")
        entry = ratings.rate(given, request.rating, request.note)
        return Rated(
            answer_id=given.id, rating=entry["rating"], note=entry["note"]
        )

    app.include_router(signed_in)
    return app
