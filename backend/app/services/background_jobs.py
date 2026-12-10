"""In-process background job processor.

Provides a simple thread-based job queue with a dedicated worker thread.
Each job is an async coroutine that gets its own event loop on the worker
thread. This avoids introducing Redis, message brokers, or task queues
while still keeping long-running analysis off the FastAPI event loop.

Appropriate for the project's initial scale (single server, low concurrency).
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Coroutine, Optional

logger = logging.getLogger(__name__)


@dataclass
class JobRecord:
    """Status of a background job."""

    job_id: str
    status: str = "pending"  # pending | running | completed | failed
    error: Optional[str] = None
    result: Any = None
    created_at: float = field(default_factory=lambda: __import__("time").time())


class BackgroundJobProcessor:
    """Processes async jobs on a single background worker thread."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[Optional[tuple[str, Coroutine]]]" = queue.Queue()
        self._jobs: dict[str, JobRecord] = {}
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------

    def start(self) -> None:
        """Start the worker thread with its own event loop."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker to stop and wait for it to exit."""
        if not self._running:
            return
        self._running = False
        self._queue.put(None)  # sentinel
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    # -- job submission -------------------------------------------------

    def enqueue(self, coro: Coroutine) -> str:
        """Enqueue an async job and return its job id."""
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = JobRecord(job_id=job_id, status="pending")
        self._queue.put((job_id, coro))
        return job_id

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def _set_status(self, job_id: str, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = status
                if error is not None:
                    job.error = error

    # -- worker ---------------------------------------------------------

    def _worker_loop(self) -> None:
        """Worker loop: runs each coroutine on a dedicated event loop."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            while self._running:
                try:
                    item = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break  # sentinel

                job_id, coro = item
                self._set_status(job_id, "running")
                try:
                    loop.run_until_complete(coro)
                    self._set_status(job_id, "completed")
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Background job %s failed", job_id)
                    self._set_status(job_id, "failed", error=str(exc))
                finally:
                    self._queue.task_done()
        finally:
            loop.close()


# Singleton instance
job_processor = BackgroundJobProcessor()
