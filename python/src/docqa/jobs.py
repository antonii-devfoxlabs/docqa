"""Background jobs: POST /ingest hands its work to a job and answers at
once. A queue keeps the jobs in order, one worker thread runs them one at
a time, and GET /jobs/{id} tells a client how far a job has come."""

import json
import queue
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Status = Literal["queued", "running", "done", "failed"]

# How many jobs jobs.json keeps, the newest, so the file stays small.
KEEP = 50

# What a job runs: it reports its progress through the function it is
# given, and returns its result.
Work = Callable[[Callable[..., None]], dict[str, Any]]


@dataclass(frozen=True)
class Job:
    """One ingest, from the moment a client asked for it. Frozen: an
    update makes a new Job, so a route that took one never sees it half
    changed."""

    id: str
    status: Status
    created: str
    started: str | None = None
    finished: str | None = None
    step: str = "waiting"
    # For each access group, how many of its files are read and how many
    # there are. The API adds up the groups its reader may read.
    files: dict[str, tuple[int, int]] = field(default_factory=dict)
    # What the ingest did, file by file, once it is done.
    result: dict[str, Any] | None = None
    error: str | None = None


def now() -> str:
    """The time in UTC, as ISO 8601 text to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def jobs_path(folder: Path) -> Path:
    """Where the server keeps the folder's jobs between runs."""
    return folder / ".docqa" / "jobs.json"


class Jobs:
    """Every job, saved in jobs.json after each change, and the queue of
    the ids waiting for the worker."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        # The ids of the jobs waiting to run, oldest first. None tells the
        # worker to stop.
        self.waiting: queue.Queue[str | None] = queue.Queue()
        self.jobs: dict[str, Job] = {}
        self.worker: threading.Thread | None = None
        if path.is_file():
            # A field this version of Job does not have, from a server
            # that ran before an update, is left out.
            known = {part.name for part in fields(Job)}
            for saved in json.loads(path.read_text(encoding="utf-8")):
                job = Job(
                    **{
                        name: value
                        for name, value in saved.items()
                        if name in known
                    }
                )
                # A job that was queued or running when the server stopped
                # never finished. Reading the files twice is safe, so it
                # waits to run again.
                if job.status in ("queued", "running"):
                    job = replace(
                        job,
                        status="queued",
                        started=None,
                        step="waiting",
                        files={},
                    )
                    self.waiting.put(job.id)
                self.jobs[job.id] = job

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def submit(self) -> Job:
        """A job to ingest the folder. While one is queued, that is the
        job: it has not read the files yet, so it will see every change
        made until it starts."""
        with self.lock:
            for job in self.jobs.values():
                if job.status == "queued":
                    return job
            job = Job(id=str(uuid.uuid4()), status="queued", created=now())
            self.jobs[job.id] = job
            self.save()
        self.waiting.put(job.id)
        return job

    def update(self, job_id: str, **changes: Any) -> None:
        """Put a new Job, with these fields changed, in the old one's
        place, and save."""
        with self.lock:
            self.jobs[job_id] = replace(self.jobs[job_id], **changes)
            self.save()

    def save(self) -> None:
        """Write the newest KEEP jobs; a run stopped halfway leaves the
        old file. The caller holds the lock."""
        self.jobs = dict(list(self.jobs.items())[-KEEP:])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        jobs = [asdict(job) for job in self.jobs.values()]
        partial = self.path.with_name(self.path.name + ".partial")
        partial.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
        partial.replace(self.path)

    def work(self, run: Work) -> None:
        """Take the waiting jobs one at a time, until told to stop."""
        while True:
            job_id = self.waiting.get()
            if job_id is None:
                return
            self.run_one(job_id, run)

    def run_one(self, job_id: str, run: Work) -> None:
        """Run one job and save how it ended."""
        self.update(
            job_id, status="running", started=now(), step="reading files"
        )

        def report(**changes: Any) -> None:
            self.update(job_id, **changes)

        try:
            result = run(report)
        except Exception as error:
            # One broken job must not end the worker: the jobs behind it
            # still have to run.
            self.update(
                job_id,
                status="failed",
                finished=now(),
                error=f"{type(error).__name__}: {error}",
            )
        else:
            self.update(
                job_id,
                status="done",
                finished=now(),
                step="done",
                result=result,
            )

    def start(self, run: Work) -> None:
        """Start the worker. daemon=True: a job still running does not
        keep the server from stopping."""
        self.worker = threading.Thread(
            target=self.work, args=(run,), name="docqa-jobs", daemon=True
        )
        self.worker.start()

    def stop(self) -> None:
        """Tell the worker to stop once its job is done. A long job is not
        waited for: it stays "running" in jobs.json and runs again at the
        next start."""
        self.waiting.put(None)
        if self.worker:
            self.worker.join(timeout=1)
