"""G3 shared debug switch: with debug off, a service keeps values of single requests in memory for 5 minutes at most.

Copy verbatim next to g3_load.py (backend/g3_debug.py, or the package of g3_load.py) and do not edit per repo.

Off by default. Off means: write() writes nothing, uvicorn has no access lines, the cleanup functions of the service
are called every 10 s with a limit of 285 s, and debug.log, debug.log.1 and the old log files named in legacy_files
are deleted, at the start too. Files are deleted one by one by name: never a folder, never the target of a link.

On means: write() and the access lines of both ports go to debug.log (JSON lines, mode 0600, 20 MB plus one older
file) and nowhere else. The cleanup functions are not called, so the service may keep more in memory.

The state is debug.json, {"on": true, "until": <Unix time, or null = until switched off>}. It survives a restart.
Missing, unreadable or expired = off.

Wiring (G3_EMBED shown):

    from . import g3_debug

    g3_debug.configure(
        LOGS_DIR,                              # debug.json and debug.log; must be ignored by git
        records="sender (IP address), time, path, duration",     # completes "Being recorded: ..."
        prune=[prune_history],                 # prune_history(max_age_s), only with debug off
        on_off=[drop_debug_details],           # drop_debug_details(), when debug ends and at a start with debug off
        always=[login_rate_limiter.prune],     # prune(), every 10 s, debug or not
        legacy_files=[LOGS_DIR / "embedding_log.jsonl"],
    )
    g3_debug.add_debug_routes(app, authorize=require_admin)      # GET/PUT /api/admin/debug; before a catch-all route

    g3_debug.start()                           # in the lifespan before `yield`; g3_debug.stop() after it
    run_server(app, ..., access_log=False)     # always; this module adds the lines while debug is on

    if g3_debug.is_on(): ...                   # asked at run time, costs nothing
    g3_debug.write("embedding", client=ip, duration_ms=12)       # does nothing while debug is off
    logger.error("embedding failed: %s", g3_debug.describe(exc)) # type and place: str(exc) may quote the input

The cleanup functions run in the thread "g3-debug" or in that of the PUT request, never in the event loop.
From start() to stop(), tracebacks in the normal log and errors that nobody catches (threads, main thread, __del__) show
type and place only; the full text goes to debug.log while debug is on.
A process that only reads the switch of another one uses configure(..., follow=True, log_name="debug-x.log").
Standard library only; add_debug_routes needs Starlette.
"""
from __future__ import annotations

import copy
import datetime as dt
import errno
import inspect
import json
import logging
import math
import os
import stat
import sys
import threading
import time
import traceback
import types
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

try:  # at module level: FastAPI has to resolve the annotation of the routes
    from starlette.requests import Request
except Exception:  # pragma: no cover
    Request = Any  # type: ignore[assignment,misc]

STATE_NAME = "debug.json"
DEBUG_ROUTE = "/api/admin/debug"
HOURS = (1, 8, 24)  # and None = until switched off
DEFAULT_HOURS = 1
MAX_AGE_S = 285.0  # with the interval below nothing gets older than 300 s
CLEANUP_EVERY_S = 10.0
CHECK_EVERY_S = 1.0  # expiry, the switch of another process, and the access lines that uvicorn may have removed
MAX_BYTES = 20 * 1024 * 1024  # of debug.log, and of the one older file
MAX_LINE = 1024 * 1024
MAX_FRAMES = 40
_NO_LINK = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
_BINARY = getattr(os, "O_BINARY", 0)
_STDLIB = os.path.dirname(os.__file__)

Hours = Optional[int]
PathLike = Union[str, "os.PathLike[str]"]


class DebugError(Exception):
    """The switch did not take effect completely. The text holds fixed file names only."""


# ---------------------------------------------------------------- errors without values


def _type_name(exc: BaseException) -> str:
    name = type(exc).__name__
    code = errno.errorcode.get(exc.errno or 0) if isinstance(exc, OSError) else None
    return f"{name}[{code}]" if code else name


def _frames(exc: BaseException) -> list[tuple[str, int, str]]:
    return [(frame.f_code.co_filename, line or 0, frame.f_code.co_name)
            for frame, line in traceback.walk_tb(exc.__traceback__)]


def _own_code(filename: str) -> bool:
    return not (filename.startswith(("<", _STDLIB)) or "site-packages" in filename or "dist-packages" in filename)


def describe(exc: BaseException) -> str:
    """Type and place of an error, without its text: "RuntimeError at functional.py:12 (embed), called from api.py:7
    (encode)"."""
    frames = _frames(exc)
    if not frames:
        return _type_name(exc)

    def place(frame: tuple[str, int, str]) -> str:
        return f"{os.path.basename(frame[0])}:{frame[1]} ({frame[2]})"

    text = f"{_type_name(exc)} at {place(frames[-1])}"
    own = next((frame for frame in reversed(frames) if _own_code(frame[0])), None)
    return text if own is None or own is frames[-1] else f"{text}, called from {place(own)}"


def trace(exc: BaseException) -> str:
    """A traceback without values: files, lines and functions, no error texts; causes and groups included."""
    out: list[str] = []
    seen: set[int] = set()
    todo: list[tuple[str, BaseException]] = [("", exc)]
    while todo and len(seen) < 20:
        prefix, current = todo.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        out.append(f"{prefix}{_type_name(current)}")
        frames = _frames(current)
        if len(frames) > MAX_FRAMES:  # endless recursion
            half = MAX_FRAMES // 2
            frames = [*frames[:half], ("...", 0, f"{len(frames) - MAX_FRAMES} more"), *frames[-half:]]
        out.extend(f'  File "{name}", line {line}, in {function}' for name, line, function in frames)
        earlier = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
        if earlier is not None:
            todo.append(("after ", earlier))
        parts = getattr(current, "exceptions", None)  # ExceptionGroup
        if isinstance(parts, tuple):
            todo.extend(("part ", part) for part in reversed(parts) if isinstance(part, BaseException))
    return "\n".join(out)


def _warn(message: str) -> None:
    try:  # a closed stderr or a full disk must not stop the cleanup
        print(f"[G3_DEBUG] {message}", file=sys.stderr, flush=True)
    except (OSError, ValueError, RuntimeError):  # RuntimeError: called while this thread is writing to stderr
        pass


# ---------------------------------------------------------------- cleanup helper


def drop_ended(items: Any, ended_at: Callable[[Any], Optional[float]], max_age_s: float) -> int:
    """Remove from a list, deque or dict (its values) in place what ended more than max_age_s ago; returns the number.
    ended_at(item) is the time.monotonic() at the end, or None while the item waits or runs: that is never removed.
    The caller holds the lock that protects `items`."""
    limit = time.monotonic() - max_age_s

    def old(item: Any) -> bool:
        ended = ended_at(item)
        return ended is not None and ended <= limit

    if isinstance(items, dict):
        gone = [key for key, item in items.items() if old(item)]
        for key in gone:
            del items[key]
        return len(gone)
    kept = [item for item in items if not old(item)]
    count = len(items) - len(kept)
    if count:
        items.clear()
        items.extend(kept)
    return count


# ---------------------------------------------------------------- logging


class _AccessHandler(logging.Handler):
    """The access lines of uvicorn, HTTP and HTTPS, as JSON lines in debug.log."""

    def __init__(self, mode: "DebugMode") -> None:
        super().__init__(logging.INFO)
        self.mode = mode

    def emit(self, record: logging.LogRecord) -> None:
        try:
            client, method, path, _, status = record.args  # type: ignore[misc]
            # Without the query string: it may hold a key.
            self.mode.write("access", client=client, method=method, path=str(path).split("?", 1)[0], status=status)
        except Exception:  # noqa: BLE001 - logging must not disturb a request
            pass


class _NoWebSocketLines(logging.Filter):
    """uvicorn logs WebSocket requests with their IP address as uvicorn.error, whatever access_log says."""

    def __init__(self, mode: "DebugMode") -> None:
        super().__init__()
        self.mode = mode

    def filter(self, record: logging.LogRecord) -> bool:
        if '"WebSocket %s"' not in str(record.msg) or not isinstance(record.args, tuple) or len(record.args) < 2:
            return True
        self.mode.write("access", client=record.args[0], method="WebSocket", path=str(record.args[1]).split("?", 1)[0])
        return False


class _CleanFormatter(logging.Formatter):
    """Around the formatter of a handler: tracebacks without values, whichever logger or library reports them."""

    def __init__(self, mode: "DebugMode", inner: Optional[logging.Formatter]) -> None:
        super().__init__()
        self.mode = mode
        self.inner = inner

    def format(self, record: logging.LogRecord) -> str:
        clean = copy.copy(record)  # other handlers get the record as it was
        error = record.exc_info[1] if isinstance(record.exc_info, tuple) else None
        task = record.name == "asyncio"  # its messages quote the task and the error from the second line on
        if (error is not None or task) and not getattr(record, "g3_debug_written", False):
            record.g3_debug_written = True  # several handlers may format it
            if self.mode.is_on():
                self.mode.write("error", logger=record.name, message=record.getMessage(),
                                text="".join(traceback.format_exception(None, error, error.__traceback__)) if error else "")
        clean.exc_info = None
        clean.exc_text = trace(error) if error is not None else None
        if task:
            clean.msg, clean.args = record.getMessage().split("\n", 1)[0], None
        return (self.inner or logging.Formatter()).format(clean)


def _without_text(kind: type[BaseException], place: Any) -> BaseException:
    """An error of the same type and place, but without its text, causes and notes."""
    try:
        bare = kind.__new__(kind)
    except Exception:  # noqa: BLE001 - ExceptionGroup and others need arguments
        bare = Exception(kind.__name__)
    return bare.with_traceback(place)


class _UncaughtHook:
    """In place of threading.excepthook, sys.excepthook or sys.unraisablehook, which print the text of the error and of
    the object. A hook that somebody else had set there is still called, with an error that has no text."""

    def __init__(self, mode: "DebugMode", module: Any, name: str) -> None:
        before = getattr(module, name)
        while isinstance(before, _UncaughtHook) and not before.active:
            before = before.before
        self.mode, self.module, self.name, self.before = mode, module, name, before
        self.active = True
        setattr(module, name, self)

    def remove(self) -> None:
        self.active = False  # a hook that was set after ours may still call it
        if getattr(self.module, self.name) is self:
            setattr(self.module, self.name, self.before)

    def __call__(self, *args: Any) -> None:
        if not self.active:
            top = getattr(self.module, self.name)
            if not (isinstance(top, _UncaughtHook) and top.active and self.before in _PYTHON_HOOKS):
                self.before(*args)  # otherwise the hook of a later start() has already reported it
            return
        try:
            if len(args) == 3:
                self._handle(*args)
            else:
                self._handle(args[0].exc_type, args[0].exc_value, args[0].exc_traceback, args[0])
        except Exception as exc:  # noqa: BLE001 - Python would print it with its text
            _warn(f"{self.name} failed: {_type_name(exc)}")

    def _handle(self, kind: type[BaseException], error: Optional[BaseException], place: Any,
                details: Any = None) -> None:
        bare = _without_text(kind, place)
        if error is None:  # allowed for threading.excepthook and sys.unraisablehook
            error = bare
        thread = getattr(details, "thread", None)
        if not (kind is SystemExit and self.module is threading):  # a thread may end that way, Python prints nothing
            _warn(f"uncaught error ({self.module.__name__}.{self.name}): {trace(error)}")
            if self.mode.is_on():
                source = thread if thread is not None else getattr(details, "object", None)
                name = getattr(source, "name" if thread is not None else "__qualname__", type(source).__name__)
                self.mode.write("error", logger=f"{self.module.__name__}.{self.name}",
                                message="" if source is None else name,  # no repr(): it may fail
                                text="".join(traceback.format_exception(None, error, error.__traceback__)))
        if self.before in _PYTHON_HOOKS or isinstance(self.before, _UncaughtHook):
            return
        try:
            if details is None:
                self.before(type(bare), bare, place)
            elif self.module is threading:
                self.before(threading.ExceptHookArgs((type(bare), bare, place, thread)))
            else:  # sys.UnraisableHookArgs cannot be created
                self.before(types.SimpleNamespace(exc_type=type(bare), exc_value=bare, exc_traceback=place,
                                                  err_msg=None, object=None))
        except Exception as exc:  # noqa: BLE001
            self.mode._once(f"the {self.name} set before this module failed: {describe(exc)}")


_PYTHON_HOOKS = (threading.__excepthook__, sys.__excepthook__, sys.__unraisablehook__)


def _stream_handlers() -> list[logging.Handler]:
    loggers = [logging.getLogger(), *list(logging.Logger.manager.loggerDict.values())]
    found = {id(h): h for item in loggers for h in list(getattr(item, "handlers", ()))
             if isinstance(h, logging.StreamHandler)}
    if logging.lastResort is not None:  # used where nobody set up logging
        found[id(logging.lastResort)] = logging.lastResort
    return list(found.values())


# ---------------------------------------------------------------- the switch


class DebugMode:
    """The debug switch of one service. Thread-safe; is_on() takes no lock."""

    def __init__(
        self,
        folder: PathLike,
        *,
        records: str,
        prune: Iterable[Callable[[float], Any]] = (),
        on_off: Iterable[Callable[[], Any]] = (),
        always: Iterable[Callable[[], Any]] = (),
        legacy_files: Iterable[PathLike] = (),
        log_folder: Optional[PathLike] = None,
        log_name: str = "debug.log",
        follow: bool = False,
    ) -> None:
        self.records = records
        self.follow = follow
        self.state_file = Path(folder) / STATE_NAME
        self.log_file = Path(log_folder if log_folder is not None else folder) / log_name
        self.old_log_file = self.log_file.with_name(self.log_file.name + ".1")
        self.legacy_files = tuple(Path(name) for name in legacy_files)
        self._prune = tuple(prune)
        self._on_off = tuple(on_off)
        self._always = tuple(always)
        self._switching = threading.RLock()  # changes of the state and the cleanup, one after the other
        # Writing and deleting debug.log: no request creates it again. Reentrant: a __del__ may fail during a write.
        self._writing = threading.RLock()
        self._was_on: Optional[bool] = None
        self._next_cleanup = 0.0
        self._warned: set[str] = set()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._access = _AccessHandler(self)
        self._access_level: Optional[int] = None
        self._websockets = _NoWebSocketLines(self)
        self._formatted: dict[int, tuple[logging.Handler, _CleanFormatter]] = {}
        self._hooks: list[_UncaughtHook] = []
        # (Unix time or None, time.monotonic() or None) = on, None = off. Replaced as a whole, never changed.
        self._state: Optional[tuple[Optional[float], Optional[float]]] = self._read_state()

    # -- state --

    def _once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            _warn(message)

    @staticmethod
    def _state_for(until: Optional[float]) -> Optional[tuple[Optional[float], Optional[float]]]:
        if until is None:
            return (None, None)
        left = until - time.time()
        if not 0 < left <= max(HOURS) * 3600 + 60:  # expired, or the clock is wrong
            return None
        return (until, time.monotonic() + left)  # a clock that is set back must not make it longer

    def _read_state(self) -> Optional[tuple[Optional[float], Optional[float]]]:
        try:
            if self.state_file.is_symlink():
                raise ValueError
            with os.fdopen(os.open(self.state_file, os.O_RDONLY | _NO_LINK | _BINARY), "rb") as handle:
                data = json.loads(handle.read(4096))
            if data["on"] is not True:
                return None
            until = data["until"]
            if until is not None:
                if isinstance(until, bool) or not isinstance(until, (int, float)) or not math.isfinite(until):
                    raise ValueError
                until = float(until)
        except FileNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with it: off
            self._once(f"{STATE_NAME} is not usable ({_type_name(exc)}): debug is off")
            return None
        return self._state_for(until)

    def _write_state(self, until: Optional[float]) -> None:
        folder = self.state_file.parent
        folder.mkdir(parents=True, exist_ok=True)
        staging = folder / (STATE_NAME + ".new")
        staging.unlink(missing_ok=True)  # left by a crash; a link is removed, not followed
        descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY, 0o644)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(json.dumps({"on": True, "until": until}).encode())
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(5):
            try:
                os.replace(staging, self.state_file)
                return
            except PermissionError:  # Windows: a reader has the file open
                if attempt == 4 or os.name != "nt":
                    raise
                time.sleep(0.1)

    def is_on(self) -> bool:
        state = self._state
        if state is None:
            return False
        until, deadline = state
        return until is None or (time.time() < until and time.monotonic() < deadline)  # type: ignore[operator]

    def payload(self) -> dict[str, Any]:
        """Body of GET /api/admin/debug. until: Unix time in seconds, null while off and for "until switched off"."""
        state = self._state
        on = self.is_on()
        return {"on": on, "until": int(state[0]) if on and state and state[0] is not None else None,
                "records": self.records}

    def switch(self, on: bool, hours: Hours = DEFAULT_HOURS) -> dict[str, Any]:
        """Switch debug on for 1, 8 or 24 hours or until switched off (hours=None), or off. In effect at once.
        Not from the event loop: the cleanup functions run in this call. Raises ValueError or DebugError."""
        if type(on) is not bool or (on and hours is not None and (type(hours) is not int or hours not in HOURS)):
            raise ValueError("on is true or false, hours is 1, 8, 24 or null (until switched off)")
        if self.follow:
            raise DebugError(f"{STATE_NAME} belongs to another process: switch debug there.")
        with self._switching:
            if on:
                until = None if hours is None else float(int(time.time()) + hours * 3600)
                try:
                    self._write_state(until)
                except OSError as exc:
                    raise DebugError(f"{STATE_NAME} could not be written ({_type_name(exc)}).") from exc
                self._state = self._state_for(until)
                self._check()
                return self.payload()
            self._state = None
            self._was_on = None  # everything that belongs to switching off, also when it was off already
            left = self._check()
        if left:
            raise DebugError("Debug is off, but these files could not be deleted: " + ", ".join(left)
                             + ". The service keeps trying.")
        return self.payload()

    # -- debug.log --

    def write(self, kind: str, **fields: Any) -> bool:
        """One JSON line in debug.log. Does nothing while debug is off. Never raises."""
        if not self.is_on() or sys.is_finalizing():  # astimezone() crashes Python 3.13 and 3.14 while they end
            return False
        try:
            entry = {"time": dt.datetime.now().astimezone().isoformat(timespec="milliseconds"), "kind": kind, **fields}
            line = json.dumps(entry, ensure_ascii=False, default=str).encode("utf-8", "replace")
            if len(line) > MAX_LINE:
                line = line[:MAX_LINE] + b" ...[cut]"
            with self._writing:
                return self.is_on() and self._append(line + b"\n")
        except Exception as exc:  # noqa: BLE001 - a full disk must not disturb a request
            self._once(f"{self.log_file.name} cannot be written ({_type_name(exc)})")
            return False

    def _open_log(self) -> int:
        if os.name == "nt" and self.log_file.is_symlink():
            raise OSError(errno.ELOOP, "link")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.log_file, os.O_WRONLY | os.O_APPEND | os.O_CREAT | _NO_LINK | _BINARY, 0o600)
        try:
            mode = os.fstat(descriptor).st_mode
            if not stat.S_ISREG(mode):
                raise OSError(errno.EINVAL, "not a file")
            if os.name != "nt" and mode & 0o077:
                os.fchmod(descriptor, 0o600)
        except BaseException:
            os.close(descriptor)
            raise
        return descriptor

    def _append(self, line: bytes) -> bool:
        descriptor = self._open_log()
        try:
            size = os.fstat(descriptor).st_size
            if size and size + len(line) > MAX_BYTES:
                os.close(descriptor)
                descriptor = -1
                os.replace(self.log_file, self.old_log_file)
                descriptor = self._open_log()
            while line:
                line = line[os.write(descriptor, line):]
        finally:
            if descriptor != -1:
                os.close(descriptor)
        return True

    # -- cleanup --

    def _remove(self, path: Path) -> bool:
        """Delete this one file. Links and folders are left alone. True = its content is gone."""
        try:
            mode = os.lstat(path).st_mode
        except (FileNotFoundError, NotADirectoryError):
            return True
        except OSError as exc:
            self._once(f"{path.name} could not be deleted ({_type_name(exc)})")
            return False
        if not stat.S_ISREG(mode):
            self._once(f"{path.name} is a link or not a file and is left alone")
            return False
        try:
            os.unlink(path)
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            error = exc
        try:  # the folder may be read-only, or (Windows) another process has the file open
            os.close(os.open(path, os.O_WRONLY | os.O_TRUNC | _NO_LINK | _BINARY))
            return True
        except OSError:
            self._once(f"{path.name} could not be deleted ({_type_name(error)})")
            return False

    def _run(self, functions: Iterable[Callable[..., Any]], *args: Any) -> None:
        for function in functions:
            try:
                function(*args)
            except Exception as exc:  # noqa: BLE001 - the other functions still have to run
                self._once(f"cleanup function failed: {describe(exc)}")

    def _delete_files(self) -> list[str]:
        with self._writing:
            left = [path.name for path in (self.log_file, self.old_log_file) if not self._remove(path)]
        if not self.follow and not self._remove(self.state_file):
            left.append(self.state_file.name)
        return left + [path.name for path in self.legacy_files if not self._remove(path)]

    def _check(self) -> list[str]:
        """Bring files, memory and logging in line with the switch. Returns the files that could not be deleted."""
        with self._switching:
            if self.follow:
                self._state = self._read_state()
            on = self.is_on()
            if not on:
                self._state = None
            ended = not on and self._was_on is not False
            self._was_on = on
            now = time.monotonic()
            due = now >= self._next_cleanup
            if due:
                self._next_cleanup = now + CLEANUP_EVERY_S
            left: list[str] = []
            self._set_access_lines(on)
            if ended or (due and not on):
                left = self._delete_files()
                if ended:
                    self._run(self._on_off)
                self._run(self._prune, MAX_AGE_S)
            if due:
                self._run(self._always)
            return left

    # -- logging --

    def _set_access_lines(self, on: bool) -> None:
        """uvicorn looks for a handler at every new connection. It removes ours when it sets up a port."""
        logger = logging.getLogger("uvicorn.access")
        if on:
            if self._access not in logger.handlers:
                logger.addHandler(self._access)
            if not logger.isEnabledFor(logging.INFO):
                self._access_level = logger.level
                logger.setLevel(logging.INFO)
        else:
            logger.removeHandler(self._access)
            if self._access_level is not None:
                logger.setLevel(self._access_level)
                self._access_level = None

    def _clean_handlers(self) -> None:
        for handler in _stream_handlers():
            if not isinstance(handler.formatter, _CleanFormatter):
                formatter = _CleanFormatter(self, handler.formatter)
                self._formatted[id(handler)] = (handler, formatter)
                handler.setFormatter(formatter)

    # -- thread --

    def _tick(self) -> None:
        try:
            self._clean_handlers()
            self._check()
        except Exception as exc:  # noqa: BLE001 - the next round tries again
            self._once(f"cleanup failed: {describe(exc)}")

    def _loop(self) -> None:
        while not self._stop.wait(CHECK_EVERY_S):
            self._tick()

    def start(self) -> None:
        """Clean up once in this call, then keep doing it in a daemon thread. Idempotent."""
        with self._switching:
            if self._thread is not None and self._thread.is_alive():
                return
            logging.getLogger("uvicorn.error").addFilter(self._websockets)
            if not self._hooks:
                self._hooks = [_UncaughtHook(self, module, name) for module, name in (
                    (threading, "excepthook"), (sys, "excepthook"), (sys, "unraisablehook"))]
            self._tick()
            if self.is_on():
                until = self.payload()["until"]
                end = "until it is switched off" if until is None else f"until {dt.datetime.fromtimestamp(until):%Y-%m-%d %H:%M}"
                _warn(f"debug is ON {end}: {self.log_file.name} records single requests")
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._loop, name="g3-debug", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """End the thread and give the loggers and the hooks for uncaught errors back. The switch stays as it is."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        with self._switching:
            self._set_access_lines(False)
            logging.getLogger("uvicorn.error").removeFilter(self._websockets)
            for handler, formatter in self._formatted.values():
                if handler.formatter is formatter:
                    handler.setFormatter(formatter.inner)
            self._formatted.clear()
            for hook in self._hooks:
                hook.remove()
            self._hooks = []


# ---------------------------------------------------------------- process-wide switch

_mode: Optional[DebugMode] = None


def configure(folder: PathLike, **kwargs: Any) -> DebugMode:
    """Set up the switch of this process (arguments: DebugMode). Reads debug.json, changes nothing until start()."""
    global _mode
    if _mode is not None:
        _mode.stop()
    _mode = DebugMode(folder, **kwargs)
    return _mode


def _configured() -> DebugMode:
    if _mode is None:
        raise RuntimeError("g3_debug: configure() was not called")
    return _mode


def is_on() -> bool:
    return _mode is not None and _mode.is_on()


def write(kind: str, **fields: Any) -> bool:
    return _mode is not None and _mode.write(kind, **fields)


def start() -> None:
    _configured().start()


def stop() -> None:
    if _mode is not None:
        _mode.stop()


# ---------------------------------------------------------------- routes


def add_debug_routes(router: Any, authorize: Callable[[Any], Any], path: str = DEBUG_ROUTE) -> None:
    """Register GET and PUT /api/admin/debug on a FastAPI app or APIRouter, before any catch-all route.
    `authorize(request)` is the admin gate of the service (sync or async; raises HTTPException to refuse) and has to
    refuse requests of other sites, as require_admin does in every G3 service."""
    from starlette.concurrency import run_in_threadpool  # noqa: PLC0415
    from starlette.exceptions import HTTPException  # noqa: PLC0415
    from starlette.responses import JSONResponse  # noqa: PLC0415

    async def gate(request: Any) -> None:
        result = authorize(request)
        if inspect.isawaitable(result):
            await result

    def answer(body: dict[str, Any]) -> Any:
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    async def g3_debug_state(request: Request):
        await gate(request)
        return answer(_configured().payload())

    async def g3_debug_switch(request: Request):
        await gate(request)
        try:
            body = await request.json()
            if not isinstance(body, dict) or "on" not in body or set(body) - {"on", "hours"}:
                raise ValueError
            return answer(await run_in_threadpool(_configured().switch, body["on"], body.get("hours", DEFAULT_HOURS)))
        except (ValueError, RecursionError):
            raise HTTPException(422, 'Send {"on": true, "hours": 1, 8, 24 or null} or {"on": false}.') from None
        except DebugError as exc:
            raise HTTPException(500, str(exc)) from None

    router.add_api_route(path, g3_debug_state, methods=["GET"], summary="Debug switch: state")
    router.add_api_route(path, g3_debug_switch, methods=["PUT"], summary="Debug switch: on or off")
