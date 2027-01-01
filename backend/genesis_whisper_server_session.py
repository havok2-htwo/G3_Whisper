"""Growing recordings: the diarization of a meeting that is still running, without computing anything twice.

A client sends a recording piece by piece (``session`` in a ``diarization`` request). The session keeps the audio and
every model result the request needed, keyed by exactly what went into the model: the sample range of the recording
(audio is only ever appended, so a range never changes its content), plus the text or the language where one goes in.
Each request then runs the ordinary diarization over everything received so far and pays only for what is new, and the
last one (``final``) is the same computation as one request over the whole recording: same code, same inputs.

On the way there a request may be ``light``: between two full sorts only the last minutes are sorted again
(``SortState``), and the turns since then get their language with the next full sort, in one batch.

The pipeline asks for its memory through ``current()``; without a session it is None and every phase runs as before.
What is remembered:

  seg      seg-3.0 activations per full 10 s chunk (the zero-padded tail chunk depends on the end, so never)
  s3.0 ... diarization window vectors per scale and window start
  silero   speech probabilities per complete 32.8 s stream row
  voice    public voice vectors (speaker clouds, sentence verification) per window content
  lid      language detections per window content
  asr      decoded text per (audio range, language label, processing key)
  align    measured word times per (padded chunk, text)

Results that one request did not touch any more (a grown ASR chunk, a turn whose border moved) are dropped after
``STALE_STEPS`` requests. Nothing is written to disk. The audio of a recording nobody continues leaves the memory after
``SESSION_IDLE_SECONDS``, that of a finished one after ``FINAL_KEEP_SECONDS`` (time to ask again for a lost answer). A
session that is gone is answered with 409 and the client sends the recording from the start again.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from contextvars import ContextVar, Token
from typing import Any, Awaitable, Callable, Dict, Hashable, List, Optional, Sequence, TypeVar

import numpy as np

T = TypeVar("T")

SAMPLE_RATE = 16000
SESSION_IDLE_SECONDS = 1800.0
FINAL_KEEP_SECONDS = 300.0
EVICT_IDLE_SECONDS = 300.0  # a running recording silent for this long makes room for a new one, never earlier
EXPIRE_EVERY_SECONDS = 30.0
MAX_SESSIONS = 32
MAX_TOTAL_BYTES = 4 * 1024 ** 3  # all sessions together, about ten hours of recordings
MAX_SESSION_SECONDS = 8 * 3600
LIVE_ROOM_SECONDS = 90.0  # audio a recording may be ahead of the clock and still count as live
STALE_STEPS = 30
FULL_SORT_UNTIL_S = 120.0  # younger recordings are sorted in full every time
FULL_SORT_EVERY_S = 60.0  # afterwards at most this often ...
FULL_SORT_SHARE = 20.0  # ... and only after this many times the seconds the last one kept a core busy
GROW_SECONDS = 600  # the audio buffer grows by ten minutes at a time, never doubles
SLICE_DIVISOR = 4  # one GPU-lock hold of a running recording does a quarter of a file's, so others get in sooner
# What a client has to know to send Opus: pieces are cut from ONE encoder's packets, and this much of the stream before
# a piece goes along as pre-skip. Then they decode to the samples of the uncut stream (measured at 64 kbit/s).
OPUS_PRE_ROLL_MS = 400
_FLOAT = 4  # bytes per float32 sample


class SortState:
    """Sorting the voices of a whole recording takes longer the longer it is, so a running one is sorted in full now
    and then and in between only at its end (``diarize_tail``). The last answer (``final``) is always sorted in full."""

    def __init__(self) -> None:
        self.result: Any = None  # the DiarizationResult of the last answer
        self.full_at_s = 0.0
        self.full_cost_s = 0.0

    def tail_is_enough(self, duration_s: float, final: bool) -> bool:
        if final or duration_s <= FULL_SORT_UNTIL_S or self.result is None or not self.result.centroids.any():
            return False
        return duration_s - self.full_at_s < max(FULL_SORT_EVERY_S, FULL_SORT_SHARE * self.full_cost_s)


class GridTable:
    """Results of a fixed grid over the recording (chunk n, window start n): one growing array per output."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # the thread of a cancelled request may still be writing its rows
        self._have = np.zeros(0, bool)
        self._parts: List[np.ndarray] = []

    def missing(self, rows: Any) -> np.ndarray:
        """The ``rows`` that are not known yet, in their order."""

        rows = np.asarray(rows, np.int64)
        known = np.zeros(len(rows), bool)
        inside = rows < len(self._have)
        known[inside] = self._have[rows[inside]]
        return rows[~known]

    def put(self, rows: np.ndarray, *parts: np.ndarray) -> None:
        if any(len(part) != len(rows) for part in parts):
            raise RuntimeError(f"{[len(part) for part in parts]} Ergebnisse fuer {len(rows)} Zeilen.")
        with self._lock:
            if not self._parts:
                self._parts = [np.zeros((0, *part.shape[1:]), part.dtype) for part in parts]
            if len(rows) == 0:
                return
            needed = int(rows.max()) + 1
            if needed > len(self._have):
                size = max(needed, len(self._have) * 3 // 2)
                self._have, *self._parts = (_grown(array, size) for array in (self._have, *self._parts))
            for own, part in zip(self._parts, parts):
                own[rows] = part
            self._have[rows] = True

    def get(self, rows: Any) -> List[np.ndarray]:
        """The outputs at ``rows``, every one of them known (there is an array per output from the first ``put`` on)."""

        return [part[rows] for part in self._parts]

    @property
    def nbytes(self) -> int:
        return self._have.nbytes + sum(part.nbytes for part in self._parts)


def _grown(array: np.ndarray, rows: int) -> np.ndarray:
    out = np.zeros((rows, *array.shape[1:]), array.dtype)
    out[: len(array)] = array
    return out


def _size(value: Any) -> int:
    """Rough size of a remembered result: its arrays, and a flat amount per object, word or token."""

    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (list, tuple)):
        return 64 + sum(_size(item) for item in value)
    if hasattr(value, "__dict__"):
        return 200 + sum(_size(item) for item in vars(value).values())
    return 64


class SessionMemo:
    """The audio of one recording and the model results computed from it."""

    def __init__(self) -> None:
        self._buffer = np.zeros(SAMPLE_RATE * 60, np.float32)
        self.samples = 0
        self.step = 0
        self.final = False  # this request is the recording's last one
        self.light = False  # this request only adds what is new, the next full sort does the rest
        self.sort = SortState()
        self.fresh: Dict[str, int] = {}
        self.reused: Dict[str, int] = {}
        self.asr_busy = False  # the ASR helper calls itself for the chunks not known yet
        self._grids: Dict[str, GridTable] = {}
        self._tables: Dict[str, Dict[Hashable, list]] = {}
        self._table_bytes = 0

    # ---- audio -----------------------------------------------------------------------------------------------

    def append(self, piece: np.ndarray) -> None:
        needed = self.samples + len(piece)
        if needed > len(self._buffer):
            grown = np.zeros(needed + GROW_SECONDS * SAMPLE_RATE, np.float32)
            grown[: self.samples] = self._buffer[: self.samples]
            self._buffer = grown
        self._buffer[self.samples: needed] = piece
        self.samples = needed

    def audio(self) -> np.ndarray:
        """Everything received so far (a view; the pipeline never writes into its audio)."""

        return self._buffer[: self.samples]

    def key(self, clip: np.ndarray) -> Hashable:
        """What ``clip`` is: its sample range when it is a piece of the recording, else a hash of its samples."""

        array = np.asarray(clip)
        if array.dtype == np.float32 and array.ndim == 1 and array.flags.c_contiguous and array.size:
            offset = array.__array_interface__["data"][0] - self._buffer.__array_interface__["data"][0]
            if 0 <= offset and offset + array.nbytes <= self.samples * _FLOAT and offset % _FLOAT == 0:
                return offset // _FLOAT, array.size
        raw = np.ascontiguousarray(array)
        return raw.dtype.str, raw.shape, hashlib.blake2b(raw, digest_size=16).digest()

    # ---- results ---------------------------------------------------------------------------------------------

    def begin_step(self, final: bool = False) -> None:
        self.step += 1
        self.final = final
        self.light = self.sort.tail_is_enough(self.samples / SAMPLE_RATE, final)
        self.fresh, self.reused = {}, {}

    def end_step(self) -> None:
        """Drop what the last ``STALE_STEPS`` requests did not ask for."""

        for table in self._tables.values():
            for key in [key for key, entry in table.items() if self.step - entry[1] >= STALE_STEPS]:
                self._table_bytes -= table.pop(key)[2]

    def count(self, name: str, fresh: int, reused: int) -> None:
        self.fresh[name] = self.fresh.get(name, 0) + fresh
        self.reused[name] = self.reused.get(name, 0) + reused

    def grid(self, name: str, rows: Any) -> tuple[GridTable, np.ndarray]:
        """(the table ``name``, the ``rows`` of it that have to be computed)"""

        table = self._grids.setdefault(name, GridTable())
        new = table.missing(rows)
        self.count(name, len(new), len(rows) - len(new))
        return table, new

    def missing(self, name: str, keys: Sequence[Hashable]) -> List[int]:
        """Positions in ``keys`` to compute (each distinct key once)."""

        table, seen, out = self._tables.setdefault(name, {}), set(), []
        for index, key in enumerate(keys):
            if key in table or key in seen:
                continue
            seen.add(key)
            out.append(index)
        self.count(name, len(out), len(keys) - len(out))
        return out

    def store(self, name: str, keys: Sequence[Hashable], values: Sequence[Any]) -> None:
        if len(keys) != len(values):
            raise RuntimeError(f"{name}: {len(values)} Ergebnisse fuer {len(keys)} Anfragen.")
        self.forget(name, keys)
        table = self._tables.setdefault(name, {})
        for key, value in zip(keys, values):
            size = 100 + _size(value)
            table[key] = [value, self.step, size]
            self._table_bytes += size

    def read(self, name: str, keys: Sequence[Hashable]) -> List[Any]:
        table, out = self._tables[name] if keys else {}, []
        for key in keys:
            entry = table[key]
            entry[1] = self.step
            out.append(entry[0])
        return out

    def known(self, name: str, keys: Sequence[Hashable]) -> List[Any]:
        """The values of ``keys`` in order, None where nothing is known; computes nothing."""

        table = self._tables.get(name, {})
        return [self.read(name, [key])[0] if key in table else None for key in keys]

    async def resolve(self, name: str, keys: Sequence[Hashable],
                      compute: Callable[[List[int]], Awaitable[Sequence[Any]]]) -> List[Any]:
        """The values of ``keys`` in order; ``compute(positions)`` is asked once for the ones not known yet."""

        todo = self.missing(name, keys)
        if todo:
            self.store(name, [keys[index] for index in todo], await compute(todo))
        return self.read(name, keys)

    def forget(self, name: str, keys: Sequence[Hashable]) -> None:
        """Compute these again next time (an answer that is no result of the recording: a failure, another model)."""

        table = self._tables.get(name, {})
        for key in keys:
            entry = table.pop(key, None)
            if entry is not None:
                self._table_bytes -= entry[2]

    def size_bytes(self) -> int:
        return self.samples * _FLOAT + self._table_bytes + sum(grid.nbytes for grid in self._grids.values())


_current: ContextVar[Optional[SessionMemo]] = ContextVar("g3_session_memo", default=None)


def current() -> Optional[SessionMemo]:
    """The memory of the request this runs in, or None (every request without a session)."""

    return _current.get()


def bind(memo: Optional[SessionMemo]) -> Token:
    return _current.set(memo)


def unbind(token: Token) -> None:
    _current.reset(token)


def slice_size(items: int) -> int:
    """How many items one GPU-lock hold does: ``items`` for a file, a quarter for a running recording."""

    return items if current() is None else max(1, items // SLICE_DIVISOR)


class SessionGap(Exception):
    """The client's position and the session's do not meet: ``samples`` is where the client has to go on."""

    def __init__(self, samples: int) -> None:
        super().__init__(f"Sitzung steht bei {samples} Abtastwerten.")
        self.samples = samples


class SessionLimit(Exception):
    """No room for (more of) this recording next to the ones that are running."""


class _AnotherRecording(Exception):
    """The repeated part of a piece is not what the session has there."""


def _same_audio(a: np.ndarray, b: np.ndarray) -> bool:
    """The same stretch of one recording: equal up to what a lossy codec makes of two differently cut uploads."""

    difference = a - b
    return float(np.mean(difference * difference)) <= 1e-6 + 0.03 * float(np.mean(a * a))


class Session:
    def __init__(self, session_id: str, owner: Optional[str]) -> None:
        self.id, self.owner = session_id, owner
        self.memo = SessionMemo()
        self.lock = asyncio.Lock()
        self.used = time.monotonic()
        self.finished = False  # its last answer was the final one
        self.computed = 0  # samples the last complete answer covers
        self.logged = 0  # samples of the final answer that is in the history
        self.spent_ms = (0, 0, 0)  # of all its answers: total, transcription, voice vectors
        self._room, self._room_at = LIVE_ROOM_SECONDS, self.used

    def extend(self, audio: np.ndarray, offset: int) -> None:
        """Append a piece that starts at ``offset`` samples. What it repeats (a lost answer) must be what the session
        has."""

        have = self.memo.samples
        if offset > have:
            raise SessionGap(have)
        piece = np.asarray(audio, np.float32).reshape(-1)
        repeated = min(have - offset, len(piece))
        if repeated and not _same_audio(piece[:repeated], self.memo.audio()[offset: offset + repeated]):
            raise _AnotherRecording
        self.memo.append(piece[repeated:])

    @property
    def new_seconds(self) -> float:
        """Audio no answer has covered yet: what this request costs, also when the ones before it failed."""

        return max(0, self.memo.samples - self.computed) / SAMPLE_RATE

    def is_live(self) -> bool:
        """Whether this request's work keeps up with the clock. A recording that is running brings one second of
        audio per second; a backlog, or a file cut into pieces, is ahead of it and waits like any other file."""

        now, seconds = time.monotonic(), self.new_seconds
        self._room, self._room_at = min(LIVE_ROOM_SECONDS, self._room + now - self._room_at), now
        if seconds > self._room:
            return False
        self._room -= seconds
        return True


class SessionRegistry:
    """The sessions of this process."""

    def __init__(self) -> None:
        self._sessions: Dict[tuple, Session] = {}
        self._incoming = 0  # bytes of the pieces being appended right now
        self._timer: Optional[asyncio.TimerHandle] = None

    async def enter(self, session_id: str, owner: Optional[str], offset: int, audio: np.ndarray,
                    final: bool = False) -> Session:
        """The locked session with the piece appended; ``leave`` unlocks it.

        SessionGap: the client has to go on somewhere else (0: nothing is known here). SessionLimit: no room; the
        ``final`` piece of a known recording always gets in, since finished recordings are what makes room."""

        key, end = (owner, session_id), offset + len(audio)
        while True:
            session = self._sessions.get(key)
            if session is None:
                if offset > 0:
                    raise SessionGap(0)
                self._make_room(end * _FLOAT)
                session = self._sessions[key] = Session(session_id, owner)
                self._watch()
            await session.lock.acquire()
            try:
                if self._sessions.get(key) is session:
                    session.used = time.monotonic()  # also when it is refused now: its client is still there
                    incoming = max(0, end - session.memo.samples) * _FLOAT
                    if incoming and not final:
                        self._make_room(incoming, session)
                    self._incoming += incoming
                    try:
                        await _finished_in_thread(session.extend, audio, offset)
                    finally:
                        self._incoming -= incoming
                    session.finished = False
                    return session
                # It left while this request waited for the one before.
            except _AnotherRecording:
                if offset > 0:  # no beginning, so no other recording: the client goes on behind what is known
                    session.lock.release()
                    raise SessionGap(session.memo.samples) from None
                # The id was used before: that recording is over, this one starts from its beginning.
                self._sessions.pop(key, None)
            except BaseException:
                session.lock.release()
                raise
            session.lock.release()

    def leave(self, session: Session) -> None:
        session.used = time.monotonic()
        session.lock.release()

    def size_bytes(self) -> int:
        return self._incoming + sum(session.memo.size_bytes() for session in self._sessions.values())

    def _make_room(self, incoming: int, growing: Optional[Session] = None) -> None:
        """Finished and long silent recordings go until ``incoming`` bytes fit; SessionLimit when that is not enough."""

        while (growing is None and len(self._sessions) >= MAX_SESSIONS) or self.size_bytes() + incoming > MAX_TOTAL_BYTES:
            now = time.monotonic()
            idle = [session for session in self._sessions.values() if session is not growing and not session.lock.locked()
                    and (session.finished or now - session.used > EVICT_IDLE_SECONDS)]
            if not idle:
                raise SessionLimit
            self._drop(min(idle, key=lambda session: (not session.finished, session.used)))

    def _drop(self, session: Session) -> None:
        self._sessions.pop((session.owner, session.id), None)

    def expire(self) -> None:
        now = time.monotonic()
        for session in list(self._sessions.values()):
            keep = FINAL_KEEP_SECONDS if session.finished else SESSION_IDLE_SECONDS
            if now - session.used > keep and not session.lock.locked():
                self._drop(session)

    def _watch(self) -> None:
        """Recordings leave the memory on time also when no further request comes."""

        if self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(EXPIRE_EVERY_SECONDS, self._tick)

    def _tick(self) -> None:
        self._timer = None
        self.expire()
        if self._sessions:
            self._watch()

    def __len__(self) -> int:
        return len(self._sessions)


async def _finished_in_thread(function: Callable[..., T], *args: Any) -> T:
    """``asyncio.to_thread`` that a cancelled request waits for, so its session never opens while the audio grows."""

    task = asyncio.ensure_future(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait((task,))
        raise


registry = SessionRegistry()


def capability() -> Dict[str, Any]:
    """The ``session`` block of ``GET /v2/capabilities``."""

    return {"supported": True, "mode": "diarization", "sample_rate": SAMPLE_RATE, "formats": ["wav", "flac", "ogg/opus"],
            "opus_pre_roll_ms": OPUS_PRE_ROLL_MS, "max_seconds": MAX_SESSION_SECONDS,
            "idle_seconds": int(SESSION_IDLE_SECONDS)}


__all__ = [
    "GridTable",
    "MAX_SESSIONS",
    "MAX_SESSION_SECONDS",
    "OPUS_PRE_ROLL_MS",
    "SESSION_IDLE_SECONDS",
    "STALE_STEPS",
    "Session",
    "SessionGap",
    "SessionLimit",
    "SessionMemo",
    "SessionRegistry",
    "SortState",
    "bind",
    "capability",
    "current",
    "registry",
    "slice_size",
    "unbind",
]
