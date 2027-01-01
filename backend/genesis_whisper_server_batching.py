from __future__ import annotations

import asyncio
import datetime
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import numpy as np

from . import g3_debug
from .genesis_whisper_server_debug import describe_error
from .genesis_whisper_server_globals import (
    batch_history,
    batch_runtime_state,
    batch_state_lock,
    current_settings,
    job_history,
    settings_lock,
)
from . import genesis_whisper_server_progress as progress
from .genesis_whisper_server_perf import asr_audio_rate
from .genesis_whisper_server_gpu import (
    GPU_CLASSES,
    INTERACTIVE,
    add_gpu_activity_listener,
    current_gpu_class,
    gpu_activity_count,
    gpu_class_scope,
    remove_gpu_activity_listener,
    run_blocking_gpu_phase,
    run_gpu_housekeeping,
)


SAMPLE_RATE = 16000
# How long every local GPU phase must stay quiet before the (optional) idle trim
# releases the reserved CUDA pool. Five seconds keeps the pool warm under steady
# live traffic (requests every few seconds never pay the re-reservation) while a
# genuinely idle server still drops to its model floor on a shared GPU. Not only
# ASR batches count: ReDimNet clouds, MMS_FA alignment, verification, embedding
# requests and the startup warmups do too (gpu_activity_count).
IDLE_TRIM_GRACE_SECONDS = 5.0

DEFAULT_LONG_JOB_MIN_CHUNKS = 5
DEFAULT_MAX_PARALLEL_LONG_JOBS = 2


# time.monotonic() at the end of a batch or job, only inside batch_history and job_history.
ENDED_AT = "_ended_at"


def _remember(history: Deque[Dict[str, Any]], entry: Dict[str, Any]) -> None:
    with batch_state_lock:
        history.appendleft({**entry, ENDED_AT: time.monotonic()})


def prune_recent(max_age_s: float) -> None:
    """Forget batches and jobs that ended more than max_age_s ago (g3_debug: only with debug off). Waiting and running
    jobs are not in these lists, the totals stay."""

    with batch_state_lock:
        for history in (batch_history, job_history):
            g3_debug.drop_ended(history, lambda entry: entry.get(ENDED_AT), max_age_s)
        if not batch_history:
            batch_runtime_state["last_batch_completed_at"] = None
            batch_runtime_state["last_batch_duration_ms"] = None


@dataclass
class BatchTranscriptionResult:
    text: str
    batch_id: str
    # Not always the model of the key a caller submitted, see fail_over_model.
    model_id: Optional[str] = None
    # Cohere 2.0's language logits for this item from the decoding pass itself (engine TranscribedText), else None.
    language_logits: Optional[Any] = None


class ModelFailoverError(RuntimeError):
    """A job cannot move to the model that replaced a failed selection. The caller may send the request again."""


def served_model_id(results: Sequence[Any], requested_model_id: str) -> str:
    """The model that really produced ``results``, for what a response or the history reports."""

    return (getattr(results[0], "model_id", None) if results else None) or requested_model_id


class TranscriptionJob:
    """One caller's chunk list plus the scheduler bookkeeping for it.

    A job owns its chunks for its whole lifetime (they are views into the
    decoded recording), so the scheduler can pick any pending chunk at any
    time without the caller feeding items through a sliding window.
    """

    def __init__(
        self,
        request_id: str,
        processing_key: Any,
        segments: Sequence[np.ndarray],
        is_long: bool,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.key = uuid.uuid4().hex
        self.request_id = request_id
        self.processing_key = processing_key
        self.segments: List[np.ndarray] = list(segments)
        self.is_long = is_long
        self.pending: Deque[int] = deque(range(len(self.segments)))
        self.inflight: set[int] = set()
        self.results: List[Optional[BatchTranscriptionResult]] = [None] * len(self.segments)
        self.batch_count = 0
        self.created_at = time.monotonic()
        self.started_at: Optional[float] = None
        # The tracked request that submitted this job (docs/254), told when the job first reaches the GPU.
        self.progress_entry = progress.current_entry()
        # GPU class of the submitting request (current_gpu_class): the jobs of an earlier class get the GPU first.
        self.gpu_class = current_gpu_class()
        self.cancel_requested = False
        self.finished = False
        self.done: asyncio.Future = loop.create_future()

    @property
    def rank(self) -> int:
        """Place of the job's class in GPU_CLASSES: 0 is served first."""

        return GPU_CLASSES.index(self.gpu_class)

    @property
    def total_segments(self) -> int:
        return len(self.segments)

    @property
    def completed_segments(self) -> int:
        return self.total_segments - len(self.pending) - len(self.inflight)

    @property
    def queue_wait_ms(self) -> Optional[int]:
        if self.started_at is None:
            return None
        return round((self.started_at - self.created_at) * 1000)

    def has_pending(self) -> bool:
        return bool(self.pending) and not self.cancel_requested

    def is_complete(self) -> bool:
        return not self.pending and not self.inflight

    def segment_duration(self, index: int) -> float:
        return len(self.segments[index]) / SAMPLE_RATE


@dataclass
class BatchItem:
    job: TranscriptionJob
    segment_index: int

    @property
    def audio_data(self) -> np.ndarray:
        return self.job.segments[self.segment_index]

    @property
    def duration_seconds(self) -> float:
        return self.job.segment_duration(self.segment_index)

    @property
    def request_id(self) -> str:
        return self.job.request_id


@dataclass
class BatchPlan:
    items: List[BatchItem]
    fast_path: bool

    @property
    def audio_seconds(self) -> float:
        return sum(item.duration_seconds for item in self.items)


class WhisperBatchManager:
    """Fair ASR scheduler: one worker, many jobs, round-robin batches.

    Modelled on the OmniVoice QueueService so short live requests never queue
    behind the chunk backlog of a long recording:

    * every submitted job is either ``active`` (eligible for batches) or, for
      long jobs beyond ``scheduler_max_parallel_long_jobs``, ``waiting``;
      short jobs are always active
    * a batch is planned round-robin over the active jobs that share the
      anchor's processing key: one chunk per job per round until the batch
      limits are reached, so a one-chunk request is in the very next batch
    * first-chunk fast path: when never-served jobs are present next to jobs
      that already received a batch, the next batch carries only the
      newcomers' first chunks; fast-path and regular batches alternate so
      the long job cannot starve under a steady stream of live requests
    * jobs served by a batch rotate to the end of the active list, so the
      next anchor is always the job that waited longest (also across keys)
    * the jobs go in the order of their GPU class (GPU_CLASSES: interactive,
      live, background): while one of an earlier class has pending chunks,
      batches are planned from that class only (all rules above apply among
      them); a batch takes the GPU lock in its class. No ageing for
      background jobs (owner decision)
    * a batch is planned only once the worker owns the GPU lock, so a job
      that arrives while the worker waits for the lock still rides in it; the
      wait moves to an earlier class when a job of that class arrives
    * a batch is never held back to collect more jobs: with a free GPU a job
      runs at once, and while the GPU is busy the jobs that arrive meanwhile
      share the next batch
    """

    def __init__(self, process_batch_fn: Callable[[List[np.ndarray], Any], List[str]], gpu_lock: asyncio.Lock):
        self._process_batch_fn = process_batch_fn
        self._gpu_lock = gpu_lock
        self._jobs: Dict[str, TranscriptionJob] = {}
        self._waiting: Deque[str] = deque()
        self._active: List[str] = []
        self._wake = asyncio.Event()
        # The place in GPU_CLASSES the worker waits for the GPU lock in (0 also when it does not wait). A job of an
        # earlier class sets the event, which ends that wait (_acquire_gpu).
        self._waiting_rank = 0
        self._more_urgent = asyncio.Event()
        self._worker_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._last_batch_was_fast_path = False
        # gpu_activity_count() as of the last trim decision; a different value
        # means GPU work ran since then and the pool may be grown again.
        # None = an ASR batch ran (also when a test replaces the GPU phase).
        self._settled_gpu_activity: Optional[int] = gpu_activity_count()
        self._idle_waiting = False
        # Model id of a failed selection -> retarget(key, segments) until that model works again, see fail_over_model.
        self._failovers: Dict[str, Callable[[Any, Sequence[np.ndarray]], Any]] = {}

    # ------------------------------------------------------------------ lifecycle

    def _on_gpu_activity(self) -> None:
        # Wake only the idle wait so it restarts its grace period; a worker
        # that is busy with a batch needs no wake-up.
        if self._idle_waiting:
            self._wake.set()

    async def start(self):
        if self._worker_task and not self._worker_task.done():
            return
        self._stop_event = asyncio.Event()
        add_gpu_activity_listener(self._on_gpu_activity)
        self._worker_task = asyncio.create_task(self._worker_loop(), name="whisper-batch-worker")
        with batch_state_lock:
            batch_runtime_state["worker_running"] = True
            batch_runtime_state["last_error"] = None

    async def stop(self):
        remove_gpu_activity_listener(self._on_gpu_activity)
        self._stop_event.set()
        self._wake.set()
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

        for job in list(self._jobs.values()):
            self._finish_job(job, error=RuntimeError("Batch-Worker wurde gestoppt."), status="stopped")

        with batch_state_lock:
            batch_runtime_state["worker_running"] = False
            batch_runtime_state["queue_size"] = 0
            batch_runtime_state["pending_buffer_size"] = 0
            batch_runtime_state["active_jobs"] = 0
            batch_runtime_state["waiting_jobs"] = 0
            batch_runtime_state["active_batch_id"] = None
            batch_runtime_state["active_batch_size"] = 0
            batch_runtime_state["active_batch_audio_seconds"] = 0.0

    # ------------------------------------------------------------------ submission

    async def submit_job(
        self,
        audio_segments: Sequence[np.ndarray],
        request_id: str,
        processing_key: Any,
    ) -> List[BatchTranscriptionResult]:
        """Transcribe one request's chunks; results keep the chunk order.

        Cancelling the awaiting task (client disconnect, timeout) withdraws
        every chunk that has not reached the GPU yet.
        """

        segments = list(audio_segments)
        if not segments:
            return []
        if self._worker_task is None or self._worker_task.done():
            # Callers map RuntimeError to a retryable 503 instead of hanging forever.
            raise RuntimeError("Batch-Worker laeuft nicht.")
        limits = self._get_limits()
        job = TranscriptionJob(
            request_id=request_id,
            processing_key=self._failed_over_key(processing_key, segments),
            segments=segments,
            is_long=len(segments) >= limits["long_job_min_chunks"],
            loop=asyncio.get_running_loop(),
        )
        self._jobs[job.key] = job
        if job.is_long and not self._long_slot_available(limits, job.rank):
            self._waiting.append(job.key)
        else:
            self._active.append(job.key)
        self._update_queue_state()
        self._wake.set()
        if job.rank < self._waiting_rank:
            self._more_urgent.set()
        try:
            return await job.done
        finally:
            if not job.finished:
                self._cancel_job(job)

    async def enqueue(
        self,
        audio_data: np.ndarray,
        request_id: str,
        segment_index: int = 0,
        total_segments: int = 1,
        processing_key: Any = None,
    ) -> BatchTranscriptionResult:
        """Single-chunk convenience wrapper around ``submit_job``."""

        _ = (segment_index, total_segments)
        results = await self.submit_job([audio_data], request_id, processing_key)
        return results[0]

    # ------------------------------------------------------------------ state

    def snapshot(self) -> Dict[str, Any]:
        with batch_state_lock:
            state = dict(batch_runtime_state)
            for name, history in (("recent_batches", batch_history), ("recent_jobs", job_history)):
                state[name] = [{key: value for key, value in entry.items() if key != ENDED_AT} for entry in history]
        state["jobs"] = [self._describe_job(key, "active") for key in self._active] + [
            self._describe_job(key, "waiting") for key in self._waiting
        ]
        return state

    def job_progress(self, request_id: str) -> tuple[int, int, bool]:
        """(outstanding chunks, live jobs, any of them started) of the jobs named ``request_id`` or
        ``request_id#<n>`` (per-language jobs of one request, see submit_by_language). A finished job is gone."""

        outstanding = 0
        jobs = 0
        started = False
        for job in self._jobs.values():
            if job.request_id == request_id or job.request_id.startswith(f"{request_id}#"):
                jobs += 1
                outstanding += len(job.pending) + len(job.inflight)
                started = started or job.started_at is not None
        return outstanding, jobs, started

    def _describe_job(self, key: str, state: str) -> Dict[str, Any]:
        job = self._jobs[key]
        waited_ms = job.queue_wait_ms
        if waited_ms is None:
            waited_ms = round((time.monotonic() - job.created_at) * 1000)
        return {
            "request_id": job.request_id,
            "state": state,
            "is_long": job.is_long,
            "total_chunks": job.total_segments,
            "completed_chunks": job.completed_segments,
            "pending_chunks": len(job.pending),
            "inflight_chunks": len(job.inflight),
            "batch_count": job.batch_count,
            "queue_wait_ms": waited_ms,
        }

    def _update_queue_state(self):
        active_pending = sum(len(self._jobs[key].pending) for key in self._active)
        waiting_pending = sum(len(self._jobs[key].pending) for key in self._waiting)
        with batch_state_lock:
            batch_runtime_state["queue_size"] = active_pending
            batch_runtime_state["pending_buffer_size"] = waiting_pending
            batch_runtime_state["active_jobs"] = len(self._active)
            batch_runtime_state["waiting_jobs"] = len(self._waiting)

    def _get_limits(self) -> Dict[str, Any]:
        with settings_lock:
            return {
                "max_segments": int(current_settings.get("batch_max_segments", 16)),
                "max_audio_seconds": float(current_settings.get("batch_max_audio_seconds", 120.0)),
                "long_job_min_chunks": max(
                    1, int(current_settings.get("scheduler_long_job_min_chunks", DEFAULT_LONG_JOB_MIN_CHUNKS))
                ),
                "max_parallel_long_jobs": max(
                    0, int(current_settings.get("scheduler_max_parallel_long_jobs", DEFAULT_MAX_PARALLEL_LONG_JOBS))
                ),
                "first_chunk_fast_path": current_settings.get("scheduler_first_chunk_fast_path", True) is not False,
            }

    # ------------------------------------------------------------------ failover

    def _failed_over_key(self, processing_key: Any, segments: Sequence[np.ndarray]) -> Any:
        retarget = self._failovers.get(processing_key[0]) if processing_key else None
        return retarget(processing_key, segments) if retarget else processing_key

    def fail_over_model(self, model_id: str, retarget: Callable[[Any, Sequence[np.ndarray]], Any]) -> None:
        """Keep work of a model that failed to load away from that model.

        A job still carrying its key would repeat the failing load, answer with
        an error and evict the restored model on the way. ``retarget(key,
        segments)`` returns the key to use now, or raises ModelFailoverError for
        a job that cannot move, which then ends with that error.

        Call it on the event loop before the next await after the failed load:
        the worker may already wait for the GPU lock for a batch of these jobs,
        and it plans that batch and reads the key only once it owns the lock. The
        retarget stays registered because a request that read the key during the
        selection may still be preparing its chunks; submit_job applies it too.
        clear_failover ends that, jobs of any other model are never touched.
        """

        self._failovers[model_id] = retarget
        for job in list(self._jobs.values()):
            if not job.processing_key or job.processing_key[0] != model_id:
                continue
            try:
                job.processing_key = retarget(job.processing_key, job.segments)
            except ModelFailoverError as exc:
                # Set first: a reserved batch re-checks this before it reaches the model.
                job.cancel_requested = True
                self._finish_job(job, error=exc, status="error")
        self._wake.set()

    def clear_failover(self, model_id: str) -> None:
        """The model works again: jobs of its key are good, also after the next switch away from it."""

        self._failovers.pop(model_id, None)

    # ------------------------------------------------------------------ job bookkeeping

    def _remove_job(self, job: TranscriptionJob) -> None:
        self._jobs.pop(job.key, None)
        if job.key in self._active:
            self._active.remove(job.key)
        if job.key in self._waiting:
            self._waiting.remove(job.key)

    def _record_job(self, job: TranscriptionJob, status: str, error: Optional[str] = None) -> None:
        entry: Dict[str, Any] = {
            "request_id": job.request_id,
            "status": status,
            "is_long": job.is_long,
            "total_chunks": job.total_segments,
            "completed_chunks": job.completed_segments,
            "batch_count": job.batch_count,
            "queue_wait_ms": job.queue_wait_ms,
            "duration_ms": round((time.monotonic() - job.created_at) * 1000),
            "finished_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if error:
            entry["error"] = error
        _remember(job_history, entry)

    def _finish_job(
        self,
        job: TranscriptionJob,
        *,
        results: Optional[List[BatchTranscriptionResult]] = None,
        error: Optional[BaseException] = None,
        status: str = "ok",
        reason: Optional[str] = None,
    ) -> None:
        """``reason``: what the job list shows instead of the text of ``error``, which may quote the request."""

        if job.finished:
            return
        job.finished = True
        self._remove_job(job)
        if not job.done.done():
            if error is not None:
                job.done.set_exception(error)
            else:
                job.done.set_result(results or [])
        self._record_job(job, status, reason or (str(error) if error is not None else None))
        self._update_queue_state()
        self._wake.set()

    def _cancel_job(self, job: TranscriptionJob) -> None:
        job.cancel_requested = True
        job.finished = True
        job.pending.clear()
        self._remove_job(job)
        self._record_job(job, "cancelled")
        self._update_queue_state()
        self._wake.set()

    # ------------------------------------------------------------------ scheduling rules

    def _active_jobs(self) -> List[TranscriptionJob]:
        return [self._jobs[key] for key in self._active]

    def _eligible_jobs(self) -> List[TranscriptionJob]:
        return [job for job in self._active_jobs() if job.has_pending()]

    def _long_slot_available(self, limits: Dict[str, Any], rank: int = len(GPU_CLASSES) - 1) -> bool:
        """A free slot for one more active long job of the class at ``rank``. It counts only the long jobs of its
        own and earlier classes: those of later classes cannot run while it waits, so it never waits for them."""

        max_parallel = int(limits["max_parallel_long_jobs"])
        if max_parallel <= 0:
            return True
        active_long = sum(
            1 for job in self._active_jobs() if job.is_long and job.rank <= rank
        )
        return active_long < max_parallel

    def _has_schedulable_work(self) -> bool:
        if any(job.has_pending() for job in self._active_jobs()):
            return True
        limits = self._get_limits()
        return any(
            key in self._jobs and self._long_slot_available(limits, self._jobs[key].rank)
            for key in self._waiting
        )

    def _promote_waiting(self, limits: Dict[str, Any]) -> None:
        promoted = False
        # In the order of the classes, FIFO inside each.
        for key in sorted(self._waiting, key=lambda key: self._jobs[key].rank if key in self._jobs else 0):
            job = self._jobs.get(key)
            if job is None:
                self._waiting.remove(key)
            elif self._long_slot_available(limits, job.rank):
                self._waiting.remove(key)
                self._active.append(key)
                promoted = True
        if promoted:
            self._update_queue_state()

    def _plan_is_full(self, plan: BatchPlan, limits: Dict[str, Any]) -> bool:
        if len(plan.items) >= max(1, int(limits["max_segments"])):
            return True
        return plan.audio_seconds >= max(1.0, float(limits["max_audio_seconds"]))

    def _build_batch_plan(self, limits: Dict[str, Any]) -> BatchPlan:
        eligible = self._eligible_jobs()
        if not eligible:
            return BatchPlan(items=[], fast_path=False)
        # One class per batch, the earliest first. While it has chunks, those of a later class do not even fill up
        # the batch: a 4 s live chunk next to fifteen 25 s background chunks takes ~2 s on the GPU, alone ~0.06 s.
        first = min(job.rank for job in eligible)
        eligible = [job for job in eligible if job.rank == first]
        max_segments = max(1, int(limits["max_segments"]))
        max_audio_seconds = max(1.0, float(limits["max_audio_seconds"]))

        fresh = [job for job in eligible if job.batch_count == 0]
        seasoned = [job for job in eligible if job.batch_count > 0]
        use_fast_path = (
            bool(limits["first_chunk_fast_path"])
            and bool(fresh)
            and bool(seasoned)
            and not self._last_batch_was_fast_path
        )
        if use_fast_path:
            anchor = fresh[0]
            items: List[BatchItem] = []
            audio_seconds = 0.0
            for job in fresh:
                if job.processing_key != anchor.processing_key:
                    continue
                segment_index = job.pending[0]
                duration = job.segment_duration(segment_index)
                if items and (len(items) >= max_segments or audio_seconds + duration > max_audio_seconds):
                    break
                items.append(BatchItem(job=job, segment_index=segment_index))
                audio_seconds += duration
            return BatchPlan(items=items, fast_path=True)

        anchor = eligible[0]
        candidates = [job for job in eligible if job.processing_key == anchor.processing_key]
        offsets = {job.key: 0 for job in candidates}
        items = []
        audio_seconds = 0.0
        made_progress = True
        while made_progress and len(items) < max_segments:
            made_progress = False
            for job in candidates:
                offset = offsets[job.key]
                if offset >= len(job.pending):
                    continue
                segment_index = job.pending[offset]
                duration = job.segment_duration(segment_index)
                if items and audio_seconds + duration > max_audio_seconds:
                    return BatchPlan(items=items, fast_path=False)
                items.append(BatchItem(job=job, segment_index=segment_index))
                audio_seconds += duration
                offsets[job.key] = offset + 1
                made_progress = True
                if len(items) >= max_segments:
                    break
        return BatchPlan(items=items, fast_path=False)

    def _reserve_batch(self, plan: BatchPlan) -> List[BatchItem]:
        involved: List[TranscriptionJob] = []
        for item in plan.items:
            job = item.job
            actual = job.pending.popleft()
            if actual != item.segment_index:
                raise RuntimeError(
                    f"Chunk-Reihenfolge fuer Request {job.request_id} ist verrutscht: "
                    f"erwartet {item.segment_index}, erhalten {actual}."
                )
            job.inflight.add(actual)
            if job not in involved:
                involved.append(job)

        now = time.monotonic()
        for job in involved:
            job.batch_count += 1
            if job.started_at is None:
                job.started_at = now
                progress.queue_started(job.progress_entry)
            # Served jobs rotate to the back so the next anchor is the job that
            # waited longest, including jobs with a different processing key.
            self._active.remove(job.key)
            self._active.append(job.key)
        self._last_batch_was_fast_path = plan.fast_path
        self._update_queue_state()
        return list(plan.items)

    # ------------------------------------------------------------------ worker

    @staticmethod
    def _trim_cuda_cache() -> None:
        """Release the reserved CUDA cache pool back to the driver so idle VRAM drops to
        the model floor (leaves room for the other GPU tenants). Best-effort."""
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    async def _trim_cuda_cache_if_enabled(self, activity: Optional[int] = None) -> bool:
        """Trim unless the operator disabled it (``cuda_memory_trim_after_batch``, default on).

        ``torch.cuda.empty_cache()`` is process-wide rather than model-scoped:
        it releases the idle pools of Cohere ASR, ReDimNet and MMS_FA alike.
        Serialize the trim with every other local CUDA phase so it cannot race
        an embedding inference. ``activity`` is ``gpu_activity_count()`` at the
        moment the idle grace ran out; a GPU phase that ran while this worker
        waited for the lock (a long alignment slice) skips the trim, so the
        pool is never released in the middle of a diarization.
        """

        with settings_lock:
            enabled = current_settings.get("cuda_memory_trim_after_batch", True) is not False
        if not enabled:
            return False

        async with self._gpu_lock:
            # A request may have arrived while this worker waited for the GPU.
            # Serving it has priority over an optional housekeeping operation.
            if self._has_schedulable_work():
                return False
            if activity is not None and gpu_activity_count() != activity:
                return False
            await run_gpu_housekeeping(self._trim_cuda_cache)
        return True

    async def _wait_for_wake(self, timeout: Optional[float]) -> bool:
        """Sleep until new work or a state change arrives; False on timeout."""

        if timeout is None:
            await self._wake.wait()
            return True
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        return True

    async def _wait_idle(self, timeout: Optional[float]) -> bool:
        """``_wait_for_wake`` that GPU phases outside this queue can also end."""

        self._idle_waiting = True
        try:
            return await self._wait_for_wake(timeout)
        finally:
            self._idle_waiting = False

    @staticmethod
    async def _withdraw_acquire(acquire: asyncio.Future) -> bool:
        """Withdraw a pending lock acquisition; True when it had already got the lock (the caller owns it)."""

        if not acquire.done():
            acquire.cancel()
            await asyncio.wait((acquire,))
        return not acquire.cancelled() and acquire.exception() is None

    async def _acquire_gpu(self, rank: int) -> None:
        """Take the GPU lock for the next batch, in the class of its jobs (``rank`` in GPU_CLASSES).

        The wait is withdrawn and repeated in the class of a more urgent job as soon as one is submitted, so a
        live request never queues behind the background slices that were ahead of the worker. With a
        plain ``asyncio.Lock`` (tests) the class makes no difference.
        """

        while True:
            rank = min([rank, *(job.rank for job in self._eligible_jobs())])
            if rank == 0:
                with gpu_class_scope(INTERACTIVE):
                    await self._gpu_lock.acquire()
                return
            self._more_urgent.clear()
            self._waiting_rank = rank
            with gpu_class_scope(GPU_CLASSES[rank]):
                # The task copies the context, so the lock sees the class.
                acquire = asyncio.ensure_future(self._gpu_lock.acquire())
            arrived = asyncio.ensure_future(self._more_urgent.wait())
            try:
                await asyncio.wait((acquire, arrived), return_when=asyncio.FIRST_COMPLETED)
            except BaseException:
                self._waiting_rank = 0
                arrived.cancel()
                if await self._withdraw_acquire(acquire):
                    self._gpu_lock.release()
                raise
            arrived.cancel()
            self._waiting_rank = 0
            if await self._withdraw_acquire(acquire):
                return

    async def _worker_loop(self):
        try:
            while not self._stop_event.is_set():
                if not self._has_schedulable_work():
                    # Clearing before waiting cannot lose a wake-up: every state
                    # change sets the event synchronously on this loop.
                    self._wake.clear()
                    activity = gpu_activity_count()
                    if activity == self._settled_gpu_activity:
                        await self._wait_idle(None)
                    elif not await self._wait_idle(IDLE_TRIM_GRACE_SECONDS):
                        # Every GPU phase has been quiet for the grace period
                        # (ASR batches, diarization phases, embeddings, startup
                        # warmups): trim once so the reserved-pool spike is
                        # returned to the driver instead of staying pinned while
                        # idle. A phase that ran meanwhile leaves the counter
                        # changed, so the next pass waits another grace period.
                        await self._trim_cuda_cache_if_enabled(activity)
                        self._settled_gpu_activity = activity
                    continue

                limits = self._get_limits()
                self._promote_waiting(limits)
                plan = self._build_batch_plan(limits)
                if not plan.items:
                    await asyncio.sleep(0)
                    continue

                await self._acquire_gpu(min(item.job.rank for item in plan.items))
                try:
                    # Planned (again) only now that the GPU is ours: a job that arrived while the worker waited
                    # for the lock rides in this batch instead of waiting for the next round.
                    limits = self._get_limits()
                    self._promote_waiting(limits)
                    plan = self._build_batch_plan(limits)
                    if plan.items:
                        batch_items = self._reserve_batch(plan)
                        await self._process_batch(batch_items, fast_path=plan.fast_path)
                finally:
                    self._gpu_lock.release()
                    # The wait for the next job may take all night: do not hold the last recording and its text.
                    plan = batch_items = None
                self._settled_gpu_activity = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = describe_error(exc)
            print(f"[BATCH-FEHLER] Whisper-Batch-Worker abgestürzt: {reason}", file=sys.stderr)
            with batch_state_lock:
                batch_runtime_state["last_error"] = reason
                batch_runtime_state["worker_running"] = False
            raise

    def _apply_batch_results(self, batch_items: List[BatchItem], results: List[str], batch_id: str) -> None:
        touched: List[TranscriptionJob] = []
        for item, text in zip(batch_items, results):
            job = item.job
            if job.cancel_requested:
                continue
            processing_key = job.processing_key
            job.results[item.segment_index] = BatchTranscriptionResult(
                text=text,
                batch_id=batch_id,
                model_id=processing_key[0] if processing_key else None,
                language_logits=getattr(text, "language_logits", None),
            )
            job.inflight.discard(item.segment_index)
            if job not in touched:
                touched.append(job)
        for job in touched:
            if job.is_complete():
                self._finish_job(job, results=[result for result in job.results if result is not None])
        self._update_queue_state()

    def _fail_batch_jobs(self, batch_items: List[BatchItem], exc: BaseException, reason: str) -> None:
        for job in {item.job.key: item.job for item in batch_items}.values():
            if job.cancel_requested:
                continue
            self._finish_job(job, error=RuntimeError(str(exc)), status="error", reason=reason)

    async def _process_batch(self, batch_items: List[BatchItem], *, fast_path: bool = False):
        """Run one reserved batch; the caller holds the GPU lock."""

        batch_items = [item for item in batch_items if not item.job.cancel_requested]
        if not batch_items:
            self._update_queue_state()
            return

        batch_id = f"batch-{uuid.uuid4().hex[:10]}"
        batch_started_at = time.monotonic()
        batch_started_at_wall = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_audio_seconds = sum(item.duration_seconds for item in batch_items)

        with batch_state_lock:
            batch_runtime_state["active_batch_id"] = batch_id
            batch_runtime_state["active_batch_size"] = len(batch_items)
            batch_runtime_state["active_batch_audio_seconds"] = round(total_audio_seconds, 3)
            batch_runtime_state["active_batch_started_at"] = batch_started_at_wall
            batch_runtime_state["active_batch_fast_path"] = fast_path
            batch_runtime_state["last_error"] = None

        try:
            audio_batch = [item.audio_data for item in batch_items]
            results = await run_blocking_gpu_phase(
                self._process_batch_fn,
                audio_batch,
                batch_items[0].job.processing_key,
            )

            if len(results) != len(batch_items):
                raise RuntimeError(f"Batch-Transkription lieferte {len(results)} Ergebnisse für {len(batch_items)} Segmente.")

            # Not every load goes through the admin routes: a batch loads its model too when a PUT left it unloaded.
            processing_key = batch_items[0].job.processing_key
            if processing_key:
                self.clear_failover(processing_key[0])
            self._apply_batch_results(batch_items, results, batch_id)

            duration_ms = round((time.monotonic() - batch_started_at) * 1000)
            request_ids = sorted({item.request_id for item in batch_items})
            history_entry = {
                "batch_id": batch_id,
                "timestamp": batch_started_at_wall,
                "batch_size": len(batch_items),
                "audio_seconds": round(total_audio_seconds, 3),
                "duration_ms": duration_ms,
                "request_ids": request_ids,
                "unique_request_count": len(request_ids),
                "fast_path": fast_path,
                "status": "ok",
            }
            _remember(batch_history, history_entry)
            with batch_state_lock:
                batch_runtime_state["last_batch_completed_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                batch_runtime_state["last_batch_duration_ms"] = duration_ms
                batch_runtime_state["total_batches_processed"] += 1
                batch_runtime_state["total_segments_processed"] += len(batch_items)
            # Realtime factor of the performance graph: audio seconds finished, sliding 30 s window.
            asr_audio_rate.add(total_audio_seconds)
        except Exception as exc:
            reason = describe_error(exc)
            print(f"[BATCH-FEHLER] Batch {batch_id} fehlgeschlagen: {reason}", file=sys.stderr)
            self._fail_batch_jobs(batch_items, exc, reason)
            request_ids = sorted({item.request_id for item in batch_items})
            _remember(
                batch_history,
                {
                    "batch_id": batch_id,
                    "timestamp": batch_started_at_wall,
                    "batch_size": len(batch_items),
                    "audio_seconds": round(total_audio_seconds, 3),
                    "duration_ms": round((time.monotonic() - batch_started_at) * 1000),
                    "request_ids": request_ids,
                    "unique_request_count": len(request_ids),
                    "fast_path": fast_path,
                    "status": "error",
                    "error": reason,
                },
            )
            with batch_state_lock:
                batch_runtime_state["last_error"] = reason
                batch_runtime_state["total_batches_failed"] = int(batch_runtime_state.get("total_batches_failed", 0)) + 1
        finally:
            self._update_queue_state()
            with batch_state_lock:
                batch_runtime_state["active_batch_id"] = None
                batch_runtime_state["active_batch_size"] = 0
                batch_runtime_state["active_batch_audio_seconds"] = 0.0
                batch_runtime_state["active_batch_started_at"] = None
                batch_runtime_state["active_batch_fast_path"] = False
