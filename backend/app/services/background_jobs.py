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
    """Processes async jobs on multiple background worker threads."""

    def __init__(self, num_workers: int = 3) -> None:
        self._queue: "queue.Queue[Optional[tuple[str, Coroutine]]]" = queue.Queue()
        self._jobs: dict[str, JobRecord] = {}
        self._threads: list[threading.Thread] = []
        self._num_workers = num_workers
        self._running = False
        self._lock = threading.Lock()

    # -- lifecycle -----------------------------------------------------

    def start(self) -> None:
        """Start worker threads each with their own event loop."""
        if self._running:
            return
        self._running = True
        for i in range(self._num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True, name=f"bg-worker-{i}")
            t.start()
            self._threads.append(t)
        logger.info("Started %d background worker threads", self._num_workers)

    def stop(self) -> None:
        """Signal all workers to stop and wait for them to exit."""
        if not self._running:
            return
        self._running = False
        # Send one sentinel per worker
        for _ in self._threads:
            self._queue.put(None)
        for t in self._threads:
            t.join(timeout=5)
        self._threads.clear()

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


# Singleton instance — 3 parallel workers so multiple analyses can run concurrently
job_processor = BackgroundJobProcessor(num_workers=3)
