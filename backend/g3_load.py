"""G3 shared load meter: GET /v1/load (schema 1) for every G3 service.

Copy verbatim next to g3_gpu.py (backend/g3_load.py, or the package of g3_gpu.py) and do not edit per repo.

What it measures, per process:
- busy[w]: share of the last w seconds (w in 1, 5, 10, 30, 60) in which at least one work request was in progress
  (wall clock, not the sum of parallel requests), from a pure ASGI middleware on the work routes;
- requests_per_s[w]: work requests started per second;
- clients.self / clients.others: processing time per sender in the window / w (capped at 1.0). The sender is the
  X-G3-Client header, else a SHA-256 of the API key (the key itself is never kept), else the client IP; "self" is
  the sender of the /v1/load request. The tracker keeps a hash of it with a random value per process start only;
- gpus: NVML utilisation of the cards this service uses (card list from g3_gpu.gpu_snapshot), sampled at 1 Hz by
  one background thread. Without NVML the list is empty and everything else works;
- history (?history=1): 15 minutes in 90 buckets of 10 s, oldest first, missing buckets as zeros.

The windows cover completed seconds only (they lag at most one second), so the numbers do not jitter with the
fraction of the current second. /v1/load answers from memory: no NVML call in the request.
Measuring never breaks a request: every hook is fail-open.

Wiring (FastAPI; G3_EMBED shown, the other services pass their own paths, auth function and service name):

    from .g3_load import install_load_meter
    install_load_meter(
        app,
        service="embed",
        paths=("/embed", "/v1/embeddings"),
        authorize=authorize_api_request,      # the same gate as GET /v1/models (sync or async, raises 401)
        queue_probe=None,                     # optional: () -> int of accepted but waiting requests
    )

Call it before a catch-all route (/{full_path:path}) so /v1/load is matched first. For an APIRouter layout use the
parts: configure_load_meter(...), app.add_middleware(LoadMiddleware, tracker=..., paths=..., prefixes=...) and
add_load_route(router, authorize=...). Work outside HTTP (a background transcript) can be counted with
`with get_load_tracker().track("background"): ...`.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import re
import secrets
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Iterator, Optional

try:  # every G3 service runs on Starlette/FastAPI; the core tracker works without it
    from starlette.requests import Request
    from starlette.responses import JSONResponse
except Exception:  # pragma: no cover
    Request = Any  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment]

SCHEMA = 1
WINDOWS_S: tuple[int, ...] = (1, 5, 10, 30, 60)
RAW_SECONDS = 62  # per-second slots kept (60 s window + the current and one spare second)
BUCKET_S = 10
HISTORY_POINTS = 90  # 15 minutes
MAX_CLIENTS_PER_SLOT = 64  # bounded memory: further senders share one entry (they always count as "others")
OVERFLOW_CLIENT = "~more"
GPU_LIST_REFRESH_S = 60.0
LOAD_ROUTE = "/v1/load"
CLIENT_HEADER = "x-g3-client"
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


# ---------------------------------------------------------------- sender id


def _header(headers: Any, name: str) -> Optional[str]:
    """`name` (lower case) from Starlette Headers, a dict, or raw ASGI header pairs."""
    if headers is None:
        return None
    if isinstance(headers, (list, tuple)):
        raw = name.encode("latin-1")
        for key, value in headers:
            if key.lower() == raw:
                return value.decode("latin-1")
        return None
    try:
        value = headers.get(name)
        if value is None and isinstance(headers, dict):
            value = next((v for k, v in headers.items() if str(k).lower() == name), None)
        return value
    except Exception:
        return None


def client_id(headers: Any, client_host: Optional[str] = None) -> str:
    """Sender id: valid X-G3-Client header, else 'key:<sha256 prefix>' of the Bearer/X-API-Key key, else 'ip:<host>'."""
    explicit = (_header(headers, CLIENT_HEADER) or "").strip()
    if explicit and _CLIENT_ID_RE.match(explicit):
        return explicit
    key = None
    auth = (_header(headers, "authorization") or "").strip()
    if auth[:7].lower() == "bearer " and auth[7:].strip():
        key = auth[7:].strip()
    if key is None:
        api_key = (_header(headers, "x-api-key") or "").strip()
        key = api_key or None
    if key:
        return "key:" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return f"ip:{client_host or 'unknown'}"


def client_id_from_scope(scope: dict[str, Any]) -> str:
    client = scope.get("client")
    host = client[0] if client else None
    return client_id(scope.get("headers") or [], host)


def client_id_for_request(request: Any) -> str:
    try:
        return client_id_from_scope(request.scope)
    except Exception:
        return "ip:unknown"


# ---------------------------------------------------------------- GPU source


class NvmlGpuSource:
    """Reads utilisation, memory and power of the service's cards via NVML (blocking; sampler thread only).

    `cards`: "service" (the cards g3_gpu marks used_by_service) or "all" (every card, e.g. a gateway in front of all
    GPUs). `card_list` / `nvml_loader` are test seams. NVML missing or failing at init -> read() == [] for good.
    """

    def __init__(
        self,
        cards: str = "service",
        *,
        card_list: Optional[Callable[[], list[dict[str, Any]]]] = None,
        nvml_loader: Optional[Callable[[], Any]] = None,
        refresh_s: float = GPU_LIST_REFRESH_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cards = cards
        self._card_list = card_list or self._default_card_list
        self._nvml_loader = nvml_loader or self._default_nvml_loader
        self._refresh_s = refresh_s
        self._clock = clock
        self._nvml: Any = None
        self._failed = False
        self._listed_at: Optional[float] = None
        self._entries: list[tuple[dict[str, Any], Any]] = []  # (card info, NVML handle)

    @staticmethod
    def _default_nvml_loader() -> Any:
        import pynvml  # noqa: PLC0415  (package nvidia-ml-py)

        pynvml.nvmlInit()
        return pynvml

    def _default_card_list(self) -> list[dict[str, Any]]:
        try:
            from . import g3_gpu  # noqa: PLC0415
        except ImportError:  # loaded outside its package
            import g3_gpu  # type: ignore[no-redef]  # noqa: PLC0415
        cards = g3_gpu.gpu_snapshot()
        if self.cards == "all":
            return list(cards)
        return [card for card in cards if card.get("used_by_service")]

    def _handle(self, nv: Any, card: dict[str, Any]) -> Any:
        uuid = card.get("uuid")
        if uuid:
            for value in (str(uuid), str(uuid).encode()):
                try:
                    return nv.nvmlDeviceGetHandleByUUID(value)
                except Exception:
                    continue
        index = card.get("nvml_index")
        if index is not None:
            try:
                return nv.nvmlDeviceGetHandleByIndex(int(index))
            except Exception:
                return None
        return None

    def _refresh(self, nv: Any) -> None:
        entries = []
        for card in self._card_list() or []:
            handle = self._handle(nv, card)
            if handle is not None:
                entries.append((card, handle))
        self._entries = entries
        self._listed_at = self._clock()

    def read(self) -> list[dict[str, Any]]:
        if self._failed:
            return []
        if self._nvml is None:
            try:
                self._nvml = self._nvml_loader()
            except Exception:
                self._failed = True
                return []
        nv = self._nvml
        try:
            if self._listed_at is None or self._clock() - self._listed_at >= self._refresh_s:
                self._refresh(nv)
        except Exception:
            self._entries = []
            self._listed_at = self._clock()
        out = []
        for position, (card, handle) in enumerate(self._entries):
            util = mem = power = None
            try:
                util = float(nv.nvmlDeviceGetUtilizationRates(handle).gpu) / 100.0
            except Exception:
                pass
            try:
                mem = nv.nvmlDeviceGetMemoryInfo(handle)
            except Exception:
                pass
            try:
                power = float(nv.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:
                pass
            index = card.get("nvml_index")
            out.append({
                "index": int(index) if index is not None else position,
                "uuid": card.get("uuid"),
                "name": card.get("name") or "GPU",
                "util": None if util is None else max(0.0, min(1.0, util)),
                "mem_used_mb": round(mem.used / 1048576) if mem is not None else None,
                "mem_total_mb": round(mem.total / 1048576) if mem is not None else None,
                "power_w": power,
            })
        return out


# ---------------------------------------------------------------- tracker


_SALT = secrets.token_bytes(16)  # new at every start of the process, never written anywhere


class _Sender(str):
    """A sender as the tracker keeps it: no way back to the header, the key or the IP address."""

    __slots__ = ()


def _sender(client: Optional[str]) -> Optional[str]:
    if client is None or isinstance(client, _Sender):
        return client
    return _Sender(hashlib.blake2b(client.encode("utf-8", "replace"), key=_SALT, digest_size=12).hexdigest())


class _Second:
    __slots__ = ("busy", "requests", "compute", "starts", "gpu")

    def __init__(self) -> None:
        self.busy = 0.0  # wall-clock seconds with >= 1 request in progress
        self.requests = 0  # requests started in this second
        self.compute: dict[str, float] = {}  # processing seconds per sender
        self.starts: dict[str, int] = {}  # requests started per sender
        self.gpu: dict[int, float] = {}  # card index -> utilisation 0..1


class _Bucket:
    __slots__ = ("busy", "requests", "compute", "gpu_max")

    def __init__(self) -> None:
        self.busy = 0.0
        self.requests = 0
        self.compute: dict[str, float] = {}
        self.gpu_max = 0.0


def _add_capped(target: dict, key: str, amount: float) -> None:
    if key not in target and len(target) >= MAX_CLIENTS_PER_SLOT:
        key = OVERFLOW_CLIENT
    target[key] = target.get(key, 0) + amount


def _r(value: float) -> float:
    return round(float(value), 4)


class LoadTracker:
    """Per-process load meter. Thread-safe; begin/end are cheap enough for the event loop."""

    def __init__(
        self,
        service: str,
        *,
        clock: Callable[[], float] = time.time,
        gpu_source: Any = None,
        queue_probe: Optional[Callable[[], int]] = None,
        cards: str = "service",
        sample_interval_s: float = 1.0,
    ) -> None:
        self.service = service
        self._clock = clock
        self._gpu_source = gpu_source if gpu_source is not None else NvmlGpuSource(cards)
        self.queue_probe = queue_probe
        self.sample_interval_s = sample_interval_s
        self._lock = threading.Lock()
        self._seconds: dict[int, _Second] = {}
        self._buckets: dict[int, _Bucket] = {}
        self._folded_until: Optional[int] = None  # last second folded into a history bucket
        self._last_accrue: Optional[float] = None
        self._inflight = 0
        self._inflight_by_client: dict[str, int] = {}
        self._gpus: list[dict[str, Any]] = []  # latest card readings (no window data)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- bookkeeping (call with the lock held) --

    def _slot(self, second: int) -> _Second:
        slot = self._seconds.get(second)
        if slot is None:
            slot = self._seconds[second] = _Second()
        return slot

    def _accrue(self, now: float) -> None:
        last = self._last_accrue
        self._last_accrue = now if last is None else max(last, now)
        if last is None or now <= last or self._inflight <= 0:
            return
        t = max(last, now - (HISTORY_POINTS * BUCKET_S + RAW_SECONDS))
        clients = list(self._inflight_by_client.items())
        while t < now:
            second = math.floor(t)
            end = min(now, second + 1.0)
            span = end - t
            slot = self._slot(second)
            slot.busy += span
            for cid, count in clients:
                _add_capped(slot.compute, cid, span * count)
            t = end

    def _roll(self, now: float) -> None:
        """Fold completed seconds into their 10 s bucket and drop what no window or bucket needs any more."""
        current = math.floor(now)
        for second in sorted(s for s in self._seconds if s < current):
            if self._folded_until is not None and second <= self._folded_until:
                continue
            slot = self._seconds[second]
            bucket_t = second - second % BUCKET_S
            bucket = self._buckets.get(bucket_t)
            if bucket is None:
                bucket = self._buckets[bucket_t] = _Bucket()
            bucket.busy += slot.busy
            bucket.requests += slot.requests
            for cid, secs in slot.compute.items():
                _add_capped(bucket.compute, cid, secs)
            if slot.gpu:
                bucket.gpu_max = max(bucket.gpu_max, max(slot.gpu.values()))
            self._folded_until = second
        for second in [s for s in self._seconds if s < current - RAW_SECONDS]:
            del self._seconds[second]
        oldest_bucket = current - current % BUCKET_S - (HISTORY_POINTS - 1) * BUCKET_S
        for bucket_t in [b for b in self._buckets if b < oldest_bucket]:
            del self._buckets[bucket_t]

    def _advance(self, now: float) -> None:
        self._accrue(now)
        self._roll(now)

    # -- events --

    def begin(self, client: str) -> str:
        """A request starts. Returns the sender as the tracker keeps it; end() takes that or `client` again."""
        client = _sender(client)
        now = self._clock()
        with self._lock:
            self._advance(now)
            self._inflight += 1
            self._inflight_by_client[client] = self._inflight_by_client.get(client, 0) + 1
            slot = self._slot(math.floor(now))
            slot.requests += 1
            _add_capped(slot.starts, client, 1)
        return client

    def end(self, client: str) -> None:
        client = _sender(client)
        now = self._clock()
        with self._lock:
            self._advance(now)
            count = self._inflight_by_client.get(client, 0)
            if count <= 0:
                return
            if count == 1:
                del self._inflight_by_client[client]
            else:
                self._inflight_by_client[client] = count - 1
            self._inflight = max(0, self._inflight - 1)

    @contextmanager
    def track(self, client: str = "background") -> Iterator[None]:
        """Count work outside an HTTP request (for example a background transcript) as in progress."""
        started = False
        try:
            self.begin(client)
            started = True
        except Exception:
            pass
        try:
            yield
        finally:
            if started:
                try:
                    self.end(client)
                except Exception:
                    pass

    def sample(self) -> None:
        """One sampler tick: read the cards (blocking, outside the lock) and record them for the current second."""
        try:
            gpus = self._gpu_source.read() if self._gpu_source is not None else []
        except Exception:
            gpus = []
        now = self._clock()
        with self._lock:
            self._advance(now)
            slot = self._slot(math.floor(now))
            for gpu in gpus:
                if gpu.get("util") is not None:
                    slot.gpu[int(gpu["index"])] = float(gpu["util"])
            self._gpus = gpus

    # -- sampler thread --

    def start(self) -> None:
        """Start the 1 Hz sampler thread (idempotent, daemon)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name=f"g3-load-{self.service}", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _run(self) -> None:
        interval = max(0.1, float(self.sample_interval_s))
        while True:
            delay = interval - (time.time() % interval) + 0.01  # just after the second boundary
            if self._stop.wait(delay):
                return
            try:
                self.sample()
            except Exception:
                pass

    # -- read side --

    def snapshot(self, requester: Optional[str] = None, *, history: bool = False) -> dict[str, Any]:
        """Body of GET /v1/load. From memory only (no NVML)."""
        requester = _sender(requester)
        now = self._clock()
        queued = 0
        if self.queue_probe is not None:
            try:
                queued = max(0, int(self.queue_probe() or 0))
            except Exception:
                queued = 0
        with self._lock:
            self._advance(now)
            last = math.floor(now) - 1  # windows end with the last completed second
            busy: dict[str, float] = {}
            rps: dict[str, float] = {}
            mine_busy: dict[str, float] = {}
            others_busy: dict[str, float] = {}
            mine_rps: dict[str, float] = {}
            others_rps: dict[str, float] = {}
            gpu_sums: dict[int, dict[str, list[float]]] = {}
            for w in WINDOWS_S:
                key = str(w)
                b = c_self = c_other = 0.0
                n = n_self = n_other = 0
                for second in range(last - w + 1, last + 1):
                    slot = self._seconds.get(second)
                    if slot is None:
                        continue
                    b += slot.busy
                    n += slot.requests
                    for cid, secs in slot.compute.items():
                        if cid == requester:
                            c_self += secs
                        else:
                            c_other += secs
                    for cid, count in slot.starts.items():
                        if cid == requester:
                            n_self += count
                        else:
                            n_other += count
                    for index, util in slot.gpu.items():
                        gpu_sums.setdefault(index, {}).setdefault(key, []).append(util)
                busy[key] = _r(min(1.0, b / w))
                rps[key] = _r(n / w)
                mine_busy[key] = _r(min(1.0, c_self / w))
                others_busy[key] = _r(min(1.0, c_other / w))
                mine_rps[key] = _r(n_self / w)
                others_rps[key] = _r(n_other / w)
            inflight = self._inflight
            self_inflight = self._inflight_by_client.get(requester, 0) if requester is not None else 0
            gpus = []
            for gpu in self._gpus:
                index = int(gpu["index"])
                samples = gpu_sums.get(index, {})
                latest = gpu.get("util") or 0.0
                util = {
                    str(w): _r(sum(samples[str(w)]) / len(samples[str(w)])) if samples.get(str(w)) else _r(latest)
                    for w in WINDOWS_S
                }
                gpus.append({
                    "index": index,
                    "uuid": gpu.get("uuid"),
                    "name": gpu.get("name"),
                    "util": util,
                    "mem_used_mb": gpu.get("mem_used_mb"),
                    "mem_total_mb": gpu.get("mem_total_mb"),
                    "power_w": None if gpu.get("power_w") is None else round(float(gpu["power_w"]), 1),
                })
            points = self._history_points(now, requester) if history else None
        body: dict[str, Any] = {
            "object": "load",
            "schema": SCHEMA,
            "service": self.service,
            "server_time": round(now, 3),
            "sample_interval_s": float(self.sample_interval_s),
            "windows_s": list(WINDOWS_S),
            "busy": busy,
            "requests_per_s": rps,
            "inflight": inflight,
            "queued": queued,
            "clients": {
                "self": {"busy": mine_busy, "requests_per_s": mine_rps, "inflight": self_inflight},
                "others": {"busy": others_busy, "requests_per_s": others_rps, "inflight": inflight - self_inflight},
            },
            "gpus": gpus,
        }
        if points is not None:
            body["history"] = {"bucket_s": BUCKET_S, "points": points}
        return body

    def _history_points(self, now: float, requester: Optional[str]) -> list[dict[str, Any]]:
        last = math.floor(now) - 1
        current_bucket = math.floor(now) - math.floor(now) % BUCKET_S
        points = []
        for i in range(HISTORY_POINTS - 1, -1, -1):
            t = current_bucket - i * BUCKET_S
            bucket = self._buckets.get(t)
            if bucket is None:
                points.append({"t": t, "busy": 0.0, "others_busy": 0.0, "gpu_util_max": 0.0, "requests": 0})
                continue
            # The running bucket covers only its completed seconds so far.
            span = BUCKET_S if t + BUCKET_S - 1 <= last else max(1, last - t + 1)
            others = sum(secs for cid, secs in bucket.compute.items() if cid != requester)
            points.append({
                "t": t,
                "busy": _r(min(1.0, bucket.busy / span)),
                "others_busy": _r(min(1.0, others / span)),
                "gpu_util_max": _r(bucket.gpu_max),
                "requests": bucket.requests,
            })
        return points


# ---------------------------------------------------------------- process-wide tracker

_tracker: Optional[LoadTracker] = None
_tracker_lock = threading.Lock()


def configure_load_meter(service: str, **kwargs: Any) -> LoadTracker:
    """Create (or replace) the process-wide tracker. kwargs: queue_probe, cards ("service"/"all"), gpu_source, clock."""
    global _tracker
    with _tracker_lock:
        if _tracker is not None:
            _tracker.stop()
        _tracker = LoadTracker(service, **kwargs)
        return _tracker


def get_load_tracker() -> Optional[LoadTracker]:
    return _tracker


# ---------------------------------------------------------------- ASGI middleware


def _matches(path: str, paths: frozenset[str], prefixes: tuple[str, ...]) -> bool:
    if path == LOAD_ROUTE:
        return False
    return path in paths or any(path.startswith(prefix) for prefix in prefixes)


class LoadMiddleware:
    """Pure ASGI middleware: a work request counts from its start until the last body chunk is sent (streaming
    responses included) or the app gives up. Only `paths` (exact) and `prefixes` count; /v1/load never does.
    Starts the sampler thread on the first ASGI call (lifespan or request) unless start_sampler=False."""

    def __init__(
        self,
        app: Any,
        tracker: Optional[LoadTracker] = None,
        paths: Iterable[str] = (),
        prefixes: Iterable[str] = (),
        start_sampler: bool = True,
    ) -> None:
        self.app = app
        self.tracker = tracker
        self.paths = frozenset(paths)
        self.prefixes = tuple(prefixes)
        self.start_sampler = start_sampler
        self._started = False

    def _tracker(self) -> Optional[LoadTracker]:
        return self.tracker if self.tracker is not None else _tracker

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        tracker = self._tracker()
        if tracker is not None and self.start_sampler and not self._started:
            self._started = True
            try:
                tracker.start()
            except Exception:
                pass
        if tracker is None or scope.get("type") != "http" or not _matches(scope.get("path") or "", self.paths, self.prefixes):
            await self.app(scope, receive, send)
            return
        cid: Optional[str] = None
        try:
            cid = tracker.begin(client_id_from_scope(scope))
        except Exception:
            cid = None
        finished = False

        def finish() -> None:
            nonlocal finished
            if finished or cid is None:
                return
            finished = True
            try:
                tracker.end(cid)
            except Exception:
                pass

        async def send_and_watch(message: dict[str, Any]) -> None:
            try:
                await send(message)
            finally:
                if message.get("type") == "http.response.body" and not message.get("more_body", False):
                    finish()

        try:
            await self.app(scope, receive, send_and_watch)
        finally:
            finish()


# ---------------------------------------------------------------- route


def _wants_history(request: Any) -> bool:
    try:
        value = (request.query_params.get("history") or "").strip().lower()
    except Exception:
        return False
    return value in ("1", "true", "yes", "on")


def load_payload(request: Any, tracker: Optional[LoadTracker] = None) -> dict[str, Any]:
    """JSON body of GET /v1/load for this request (self = its sender). For services with their own route code."""
    meter = tracker if tracker is not None else _tracker
    if meter is None:
        raise RuntimeError("g3_load: configure_load_meter() was not called")
    return meter.snapshot(client_id_for_request(request), history=_wants_history(request))


def load_endpoint(authorize: Optional[Callable[[Any], Any]] = None, tracker: Optional[LoadTracker] = None):
    """A Starlette/FastAPI endpoint for GET /v1/load. `authorize(request)` is the gate of GET /v1/models (sync or
    async; raises HTTPException to refuse)."""

    async def g3_load(request: Request):
        if authorize is not None:
            result = authorize(request)
            if inspect.isawaitable(result):
                await result
        return JSONResponse(load_payload(request, tracker), headers={"Cache-Control": "no-store"})

    return g3_load


def add_load_route(
    router: Any,
    authorize: Optional[Callable[[Any], Any]] = None,
    tracker: Optional[LoadTracker] = None,
    path: str = LOAD_ROUTE,
) -> None:
    """Register GET /v1/load on a FastAPI app or APIRouter."""
    router.add_api_route(path, load_endpoint(authorize, tracker), methods=["GET"], summary="Service load (G3 /v1/load)")


def install_load_meter(
    app: Any,
    service: str,
    *,
    paths: Iterable[str] = (),
    prefixes: Iterable[str] = (),
    authorize: Optional[Callable[[Any], Any]] = None,
    queue_probe: Optional[Callable[[], int]] = None,
    cards: str = "service",
    start_sampler: bool = True,
    **tracker_kwargs: Any,
) -> LoadTracker:
    """All in one for a FastAPI app: tracker + middleware on the work paths + GET /v1/load. Returns the tracker."""
    tracker = configure_load_meter(service, queue_probe=queue_probe, cards=cards, **tracker_kwargs)
    app.add_middleware(LoadMiddleware, tracker=tracker, paths=tuple(paths), prefixes=tuple(prefixes), start_sampler=start_sampler)
    add_load_route(app, authorize=authorize, tracker=tracker)
    return tracker
