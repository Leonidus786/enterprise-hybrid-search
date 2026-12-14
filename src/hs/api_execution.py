"""Bounded per-lifespan service execution. Deadlines do not kill threads."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from threading import Lock
from typing import Callable, TypeVar

T = TypeVar('T')


class ExecutionBusyError(RuntimeError):
    """The lane has a submitted job that has not completed."""


class ExecutionDeadlineError(RuntimeError):
    """The HTTP service wait expired; the worker may still be running."""


@dataclass(frozen=True)
class ExecutionLimits:
    retrieval_seconds: float = 15.0
    answer_seconds: float = 75.0

    def __post_init__(self):
        for seconds in (self.retrieval_seconds, self.answer_seconds):
            if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                    or not math.isfinite(seconds) or not 0 < seconds <= 600):
                raise ValueError('execution deadline must be finite and in (0, 600]')


class ExecutionLane:
    """One submitted job, no application-level backlog. Release on actual completion.

    Cancelling the HTTP waiter does not cancel or release a running worker.
    The existing shared retrieval lock still protects the model and pipeline.
    """
    def __init__(self, name: str, seconds: float):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._lock = Lock()
        self._busy = False
        self._closed = False
        self._seconds = seconds

    def _release(self, future):
        with self._lock:
            self._busy = False

    @staticmethod
    def _consume_result(future):
        # A timed-out or cancelled waiter must not leave an unobserved exception.
        if not future.cancelled():
            future.exception()

    async def run(self, fn: Callable[[], T]) -> T:
        with self._lock:
            if self._closed or self._busy:
                raise ExecutionBusyError('execution slot unavailable')
            self._busy = True
            try:
                future = self._pool.submit(fn)
            except BaseException:
                self._busy = False
                raise
        # Register outside the lock: add_done_callback may run immediately.
        future.add_done_callback(self._release)
        waiter = asyncio.wrap_future(future)
        waiter.add_done_callback(self._consume_result)
        # asyncio.wait does not cancel the worker or conflate a worker's own
        # TimeoutError with expiry of the HTTP service wait.
        done, _ = await asyncio.wait({waiter}, timeout=self._seconds)
        if not done:
            raise ExecutionDeadlineError('service deadline exceeded')
        return waiter.result()

    async def close(self):
        with self._lock:
            self._closed = True
        # Drain actual work before the lifespan releases backend references.
        # A stuck native call can delay shutdown; threads cannot be killed safely.
        await asyncio.to_thread(self._pool.shutdown, wait=True, cancel_futures=False)
