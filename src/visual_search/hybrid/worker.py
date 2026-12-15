# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent worker for durable adaptive jobs and customer-visible progress."""

import asyncio
import logging
import math
import os
import signal
import time
from threading import Event, Lock, Thread, Timer

import psycopg2
from starlette.concurrency import run_in_threadpool

from .request_store import JobStore, LeaseLost
from .service import (
    AdaptiveSearchRequest,
    InsufficientCandidates,
    default_protocol,
    execute_adaptive,
)

logger = logging.getLogger(__name__)


def transient_lock(error):
    """Retry only rolled-back lock/deadlock/serialization failures."""
    return isinstance(
        error,
        (
            psycopg2.errors.LockNotAvailable,
            psycopg2.errors.DeadlockDetected,
            psycopg2.errors.SerializationFailure,
        ),
    )


async def execute_job(job, report):
    """Resolve collection dependencies and run one claimed adaptive query."""
    from ..v1.apis.adaptive_search import (
        create_multi_retriever,
        get_collection,
        get_pipeline,
        retrieve_candidates,
    )

    collection = await asyncio.wait_for(
        get_collection(job["collection_id"]),
        max(0.001, report.deadline - time.monotonic()),
    )
    request = AdaptiveSearchRequest.model_validate(
        job["request"], context={"stored_job": True}
    )
    multi = (
        await asyncio.wait_for(
            create_multi_retriever(request.multi_embedding, collection),
            max(0.001, report.deadline - time.monotonic()),
        )
        if request.multi_embedding is not None
        else None
    )
    pipeline = get_pipeline(collection) if multi is None else None

    async def retrieve(query, depth):
        """Cancel at the deadline, retaining the slot while retrieval drains."""
        remaining = report.deadline - time.monotonic()
        if remaining <= 0:
            report.cancel.set()
            raise TimeoutError("Adaptive deadline exceeded")
        operation = (
            multi.retrieve(query, depth)
            if multi is not None
            else retrieve_candidates(collection, pipeline, query, depth)
        )
        task = asyncio.create_task(operation)
        try:
            return await asyncio.wait_for(asyncio.shield(task), remaining)
        except (asyncio.CancelledError, asyncio.TimeoutError, TimeoutError):
            report.cancel.set()
            # Collection pipelines perform blocking work. Retain the worker slot
            # until it drains, including after repeated cancellation requests.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not task.cancelled():
                task.exception()
            raise

    return await execute_adaptive(
        request,
        retrieve,
        report=report,
        cancel=report.cancel,
        attempt_observer=getattr(report, "attempt_observer", None),
    )


async def run_job(store, job, execute=execute_job, *, max_runtime_seconds=0):
    """Drain in-flight calls after cancellation; never release a slot prematurely."""
    if not math.isfinite(max_runtime_seconds) or max_runtime_seconds < 0:
        raise ValueError(
            "Job runtime must be nonnegative and finite (zero disables the overall deadline)"
        )
    stop, lost, cancel, expired, dirty = Event(), Event(), Event(), Event(), Event()
    lock = Lock()
    progress = {"stage": "validating", "counters": {}}
    # Claim timestamps are in PostgreSQL's clock domain. Advance that sample
    # with elapsed monotonic time instead of comparing it with the host clock.
    clock_anchor = [job["clock_sample"]]

    def database_clock():
        """Estimate database time locally for bounded retries, never ownership."""
        database_time, sampled_at = clock_anchor[0]
        return database_time + time.monotonic() - sampled_at

    deadline = (
        time.monotonic() + max_runtime_seconds if max_runtime_seconds else math.inf
    )
    deadline_wall = (
        database_clock() + max_runtime_seconds if max_runtime_seconds else None
    )
    lease_deadline = [job.get("lease_until", database_clock() + store.lease_seconds)]

    def report(stage, **counters):
        """Buffer progress without performing synchronous I/O on the event loop."""
        if lost.is_set() or cancel.is_set():
            raise LeaseLost("Adaptive worker stopped advancing this operation")
        with lock:
            progress["stage"] = stage
            progress["counters"].update(counters)
        dirty.set()

    report.cancel, report.deadline = cancel, deadline

    def record_attempt(stage, clip, record):
        if cancel.is_set() and record["state"] == "started":
            raise LeaseLost("Adaptive operation cancelled before model dispatch")
        store.record_attempt(job["job_id"], job["token"], stage, clip, record)

    report.attempt_observer = record_attempt

    def flush():
        """Persist a coherent progress snapshot from a background thread."""
        with lock:
            stage, counters = progress["stage"], dict(progress["counters"])
        lease_deadline[0] = store.advance(
            job["job_id"], job["token"], stage=stage, counters=counters
        )
        clock_anchor[0] = (lease_deadline[0] - store.lease_seconds, time.monotonic())
        return lease_deadline[0]

    def interrupt(code):
        """Retry transient cancellation writes while the current lease is valid."""
        while True:
            try:
                store.interrupt(job["job_id"], job["token"], code=code)
                return
            except Exception as error:
                remaining = lease_deadline[0] - database_clock()
                if transient_lock(error) and remaining > 0:
                    time.sleep(min(0.1, remaining))
                    if database_clock() < lease_deadline[0]:
                        continue
                logger.error(
                    "Adaptive interruption storage failed (%s)", type(error).__name__
                )
                return

    def expire():
        """Signal before storage I/O so a busy database cannot delay cancellation."""
        expired.set()
        cancel.set()
        interrupt("JOB_DEADLINE_EXCEEDED")

    def heartbeat():
        """Coalesce progress and retry transient contention only within the lease."""
        lease_until = job.get("lease_until", database_clock() + store.lease_seconds)
        interval = min(1.0, store.lease_seconds / 3)
        next_renew = time.monotonic()
        while not stop.wait(interval):
            if cancel.is_set():
                return
            if not dirty.is_set() and time.monotonic() < next_renew:
                continue
            # Clear before the snapshot; a new report during a write stays dirty.
            dirty.clear()
            try:
                lease_until = flush()
                next_renew = time.monotonic() + min(15, store.lease_seconds / 3)
            except Exception as error:
                if transient_lock(error) and database_clock() < max(
                    lease_until, lease_deadline[0]
                ):
                    dirty.set()
                    continue
                lost.set()
                cancel.set()
                interrupt("WORKER_LEASE_LOST")
                return

    async def persist(operation, *args, **kwargs):
        """Retry terminal writes only while this execution still owns its lease."""
        while True:
            try:
                return await run_in_threadpool(operation, *args, **kwargs)
            except Exception as error:
                if (
                    not transient_lock(error)
                    or database_clock() >= lease_deadline[0]
                    or time.monotonic() >= deadline
                ):
                    raise
                await asyncio.sleep(0.1)

    timer = Timer(max_runtime_seconds, expire) if max_runtime_seconds else None
    if timer:
        timer.daemon = True
    thread = Thread(target=heartbeat, daemon=True)
    if timer:
        timer.start()
    thread.start()
    try:
        # Do not abandon scoring/generation threads: keep their slot until they
        # stop or hit their request timeout, even after the deadline is exposed.
        remaining = max(0, deadline - time.monotonic())
        if remaining == 0:
            expire()
            raise TimeoutError("Adaptive deadline exceeded")
        result = await execute(job, report)
        if expired.is_set() or time.monotonic() >= deadline:
            cancel.set()
            await run_in_threadpool(interrupt, "JOB_DEADLINE_EXCEEDED")
            return
        if lost.is_set() or cancel.is_set():
            raise LeaseLost("Adaptive worker lost its heartbeat or execution")
        await persist(flush)
        await persist(
            store.finish,
            job["job_id"],
            job["token"],
            result=result,
            deadline=deadline_wall,
        )
    except Exception as error:
        logger.error("Adaptive job %s failed (%s)", job["job_id"], type(error).__name__)
        if expired.is_set() or time.monotonic() >= deadline:
            cancel.set()
            await run_in_threadpool(interrupt, "JOB_DEADLINE_EXCEEDED")
        elif lost.is_set():
            await run_in_threadpool(interrupt, "WORKER_LEASE_LOST")
        else:
            try:
                # Final progress is best effort; a failed query is never retried.
                await persist(
                    store.finish,
                    job["job_id"],
                    job["token"],
                    error=(
                        str(error)
                        if isinstance(error, InsufficientCandidates)
                        else "Adaptive search failed. No partial ranking was substituted; reconcile before starting another operation."
                    ),
                    deadline=deadline_wall,
                    error_details=(
                        error.details
                        if isinstance(error, InsufficientCandidates)
                        else {"code": "ADAPTIVE_SEARCH_FAILED"}
                    ),
                )
            except Exception as storage_error:
                if expired.is_set() or time.monotonic() >= deadline:
                    cancel.set()
                    await run_in_threadpool(interrupt, "JOB_DEADLINE_EXCEEDED")
                else:
                    logger.error(
                        "Adaptive failure storage unavailable (%s)",
                        type(storage_error).__name__,
                    )
    finally:
        cancel.set()
        stop.set()
        if timer:
            timer.cancel()
        await run_in_threadpool(thread.join, timeout=6)
        if timer:
            await run_in_threadpool(timer.join, timeout=6)


async def serve(
    store,
    *,
    concurrency=5,
    stop=None,
    execute=execute_job,
    max_runtime_seconds=0,
    retention_seconds=30 * 86400,
):
    """Keep admitting after transient store errors and drain active work on stop."""
    if not 1 <= concurrency <= 32:
        raise ValueError("ADAPTIVE_JOB_WORKERS must be between 1 and 32")
    if (
        not math.isfinite(max_runtime_seconds)
        or max_runtime_seconds < 0
        or not math.isfinite(retention_seconds)
        or retention_seconds <= 0
    ):
        raise ValueError(
            "Job runtime must be nonnegative and retention positive; both must be finite"
        )
    stop = stop or asyncio.Event()
    active, next_purge = set(), 0.0
    try:
        while not stop.is_set():
            if time.monotonic() >= next_purge:
                try:
                    await run_in_threadpool(store.purge, retention_seconds)
                except Exception as error:
                    logger.error(
                        "Adaptive retention storage unavailable (%s)",
                        type(error).__name__,
                    )
                    next_purge = time.monotonic() + 60
                else:
                    next_purge = time.monotonic() + 3600
            try:
                while len(active) < concurrency and not stop.is_set():
                    job = await run_in_threadpool(store.claim)
                    if job is None:
                        break
                    task = asyncio.create_task(
                        run_job(
                            store, job, execute, max_runtime_seconds=max_runtime_seconds
                        )
                    )
                    active.add(task)
                    task.add_done_callback(active.discard)
            except Exception as error:
                logger.error(
                    "Adaptive admission storage unavailable (%s)", type(error).__name__
                )
            try:
                await asyncio.wait_for(stop.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass
    finally:
        if active:
            await asyncio.gather(*active, return_exceptions=True)


async def main():
    """Load pipelines and run the independent worker until a termination signal."""
    from src.visual_search.hybrid.reasoning import validate_reasoning_startup

    from .multi_embedding import validate_multi_embedding_runtime

    validate_reasoning_startup()
    validate_multi_embedding_runtime()
    default_protocol()  # Reject invalid operator defaults before accepting jobs.
    from ..common.pipelines import load_pipelines

    await load_pipelines()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    await serve(
        JobStore.from_env(),
        concurrency=int(os.getenv("ADAPTIVE_JOB_WORKERS", "5")),
        stop=stop,
        max_runtime_seconds=float(os.getenv("ADAPTIVE_JOB_MAX_RUNTIME_SECONDS", "0")),
        retention_seconds=float(os.getenv("ADAPTIVE_JOB_RETENTION_DAYS", "30")) * 86400,
    )


if __name__ == "__main__":
    asyncio.run(main())
