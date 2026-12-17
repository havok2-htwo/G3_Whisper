"""Shared tests of g3_load.py (identical in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice)."""
from __future__ import annotations

import hashlib
import importlib
import time
from types import SimpleNamespace

import pytest


def _import_g3_load():
    for name in ("backend.g3_load", "omnivoice_tts_server.g3_load"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError("g3_load")


g3_load = _import_g3_load()


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class NoGpus:
    def read(self):
        return []


def approx(value):
    return pytest.approx(value, abs=1e-4)


def make_tracker(clock=None, **kwargs):
    return g3_load.LoadTracker("embed", clock=clock or FakeClock(), gpu_source=kwargs.pop("gpu_source", NoGpus()), **kwargs)


def run_request(tracker, clock, client, start, end):
    clock.now = start
    tracker.begin(client)
    clock.now = end
    tracker.end(client)


# ---------------------------------------------------------------- window math


def test_busy_windows_over_completed_seconds():
    clock = FakeClock()
    tracker = make_tracker(clock)
    run_request(tracker, clock, "a", 100.0, 102.5)
    clock.now = 103.1  # last completed second: 102
    body = tracker.snapshot("a")
    assert body["object"] == "load" and body["service"] == "embed"
    assert body["windows_s"] == [1, 5, 10, 30, 60]
    assert body["busy"]["1"] == approx(0.5)
    assert body["busy"]["5"] == approx(2.5 / 5)
    assert body["busy"]["10"] == approx(0.25)
    assert body["busy"]["60"] == approx(2.5 / 60)
    assert body["requests_per_s"]["1"] == 0.0  # started in second 100
    assert body["requests_per_s"]["5"] == approx(0.2)
    assert body["inflight"] == 0 and body["queued"] == 0


def test_busy_is_wall_clock_not_the_sum_of_parallel_requests():
    clock = FakeClock()
    tracker = make_tracker(clock)
    clock.now = 200.0
    tracker.begin("a")
    tracker.begin("b")
    clock.now = 201.0
    tracker.end("a")
    tracker.end("b")
    clock.now = 202.5
    body = tracker.snapshot("a")
    assert body["busy"]["5"] == approx(1 / 5)
    assert body["clients"]["self"]["busy"]["5"] == approx(1 / 5)
    assert body["clients"]["others"]["busy"]["5"] == approx(1 / 5)
    assert body["requests_per_s"]["5"] == approx(2 / 5)


def test_request_in_progress_counts_up_to_now():
    clock = FakeClock()
    tracker = make_tracker(clock)
    clock.now = 300.0
    tracker.begin("x")
    clock.now = 310.0
    body = tracker.snapshot("me")
    assert body["inflight"] == 1
    assert body["busy"]["5"] == approx(1.0)
    assert body["busy"]["10"] == approx(1.0)
    assert body["busy"]["30"] == approx(10 / 30)
    assert body["clients"]["others"]["inflight"] == 1
    assert body["clients"]["self"]["inflight"] == 0


def test_old_activity_leaves_the_windows():
    clock = FakeClock()
    tracker = make_tracker(clock)
    run_request(tracker, clock, "a", 400.0, 401.0)
    clock.now = 470.0
    body = tracker.snapshot("a")
    assert all(value == 0.0 for value in body["busy"].values())
    assert all(value == 0.0 for value in body["requests_per_s"].values())


def test_self_and_others_split_by_sender_and_cap_at_one():
    clock = FakeClock()
    tracker = make_tracker(clock)
    clock.now = 500.0
    for _ in range(3):  # three parallel requests of another sender: 3 s of processing per second
        tracker.begin("bulk")
    tracker.begin("me")
    clock.now = 505.0
    for _ in range(3):
        tracker.end("bulk")
    clock.now = 506.0
    tracker.end("me")
    clock.now = 506.2
    body = tracker.snapshot("me")
    assert body["clients"]["others"]["busy"]["5"] == 1.0  # capped
    assert body["clients"]["others"]["busy"]["10"] == approx(min(1.0, 15 / 10))
    assert body["clients"]["self"]["busy"]["10"] == approx(6 / 10)
    assert body["clients"]["others"]["busy"]["30"] == approx(15 / 30)
    assert body["clients"]["self"]["requests_per_s"]["10"] == approx(0.1)
    assert body["clients"]["others"]["requests_per_s"]["10"] == approx(0.3)
    # Another reader sees the same work the other way round.
    other_view = tracker.snapshot("bulk")
    assert other_view["clients"]["self"]["busy"]["30"] == approx(15 / 30)
    assert other_view["clients"]["others"]["busy"]["30"] == approx(6 / 30)


def test_end_without_begin_is_harmless():
    tracker = make_tracker()
    tracker.end("nobody")
    assert tracker.snapshot()["inflight"] == 0


def test_track_counts_background_work():
    clock = FakeClock(600.0)
    tracker = make_tracker(clock)
    with tracker.track("background"):
        clock.now = 603.0
        assert tracker.snapshot("x")["inflight"] == 1
    assert tracker.snapshot("x")["inflight"] == 0


def test_queue_probe_and_its_failure():
    tracker = make_tracker(queue_probe=lambda: 4)
    assert tracker.snapshot()["queued"] == 4

    def broken():
        raise RuntimeError("boom")

    assert make_tracker(queue_probe=broken).snapshot()["queued"] == 0


# ---------------------------------------------------------------- sender id


def test_client_id_prefers_header_then_key_hash_then_ip():
    assert g3_load.client_id({"x-g3-client": "genesis3:abc-1.2", "authorization": "Bearer k"}, "1.2.3.4") == "genesis3:abc-1.2"
    key_id = g3_load.client_id({"authorization": "Bearer secret-key"}, "1.2.3.4")
    assert key_id == "key:" + hashlib.sha256(b"secret-key").hexdigest()[:16]
    assert "secret-key" not in key_id
    assert g3_load.client_id({"x-api-key": "secret-key"}, "1.2.3.4") == key_id
    assert g3_load.client_id({}, "1.2.3.4") == "ip:1.2.3.4"


def test_invalid_client_header_falls_back():
    assert g3_load.client_id({"x-g3-client": "x" * 65}, "9.9.9.9") == "ip:9.9.9.9"
    assert g3_load.client_id({"x-g3-client": "bad id/with space"}, "9.9.9.9") == "ip:9.9.9.9"


def test_client_id_from_raw_asgi_headers():
    scope = {"headers": [(b"X-G3-Client", b"bridge:p1")], "client": ("5.5.5.5", 1234)}
    assert g3_load.client_id_from_scope(scope) == "bridge:p1"
    assert g3_load.client_id_from_scope({"headers": [], "client": ("5.5.5.5", 1)}) == "ip:5.5.5.5"


# ---------------------------------------------------------------- history


def test_history_has_90_buckets_oldest_first_with_zeros():
    clock = FakeClock()
    tracker = make_tracker(clock)
    run_request(tracker, clock, "other", 2000.0, 2005.0)
    clock.now = 2031.5
    body = tracker.snapshot("me", history=True)
    points = body["history"]["points"]
    assert body["history"]["bucket_s"] == 10
    assert len(points) == 90
    assert [p["t"] for p in points] == sorted(p["t"] for p in points)
    assert points[-1]["t"] == 2030
    assert points[-1]["t"] - points[0]["t"] == 890
    bucket = next(p for p in points if p["t"] == 2000)
    assert bucket["busy"] == approx(0.5)
    assert bucket["others_busy"] == approx(0.5)
    assert bucket["requests"] == 1
    assert sum(p["requests"] for p in points) == 1
    mine = tracker.snapshot("other", history=True)["history"]["points"]
    assert next(p for p in mine if p["t"] == 2000)["others_busy"] == 0.0


def test_history_only_when_asked_and_drops_after_15_minutes():
    clock = FakeClock()
    tracker = make_tracker(clock)
    run_request(tracker, clock, "a", 3000.0, 3002.0)
    clock.now = 3005.0
    assert "history" not in tracker.snapshot("a")
    clock.now = 3000.0 + 15 * 60 + 20
    points = tracker.snapshot("a", history=True)["history"]["points"]
    assert len(points) == 90
    assert sum(p["requests"] for p in points) == 0


# ---------------------------------------------------------------- GPUs


class FakeNvml:
    def __init__(self) -> None:
        self.util = 50
        self.calls = 0

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self.calls += 1
        if isinstance(uuid, bytes):
            raise TypeError("str only")
        return ("h", uuid)

    def nvmlDeviceGetHandleByIndex(self, index):
        self.calls += 1
        return ("i", index)

    def nvmlDeviceGetUtilizationRates(self, handle):
        self.calls += 1
        return SimpleNamespace(gpu=self.util, memory=0)

    def nvmlDeviceGetMemoryInfo(self, handle):
        self.calls += 1
        return SimpleNamespace(used=1024 * 1048576, total=24576 * 1048576)

    def nvmlDeviceGetPowerUsage(self, handle):
        self.calls += 1
        return 123456


CARDS = [{"nvml_index": 1, "uuid": "GPU-aaaa", "name": "NVIDIA GeForce RTX 3090", "used_by_service": True}]


def test_nvml_missing_gives_no_gpus():
    def no_nvml():
        raise ImportError("pynvml")

    source = g3_load.NvmlGpuSource(card_list=lambda: CARDS, nvml_loader=no_nvml)
    assert source.read() == []
    tracker = make_tracker(gpu_source=source)
    tracker.sample()
    body = tracker.snapshot()
    assert body["gpus"] == []
    assert body["busy"]["1"] == 0.0


def test_gpu_windows_from_samples():
    nvml = FakeNvml()
    clock = FakeClock(5000.2)
    source = g3_load.NvmlGpuSource(card_list=lambda: CARDS, nvml_loader=lambda: nvml)
    tracker = make_tracker(clock, gpu_source=source)
    for second in range(5000, 5010):
        clock.now = second + 0.2
        nvml.util = 100 if second >= 5005 else 0
        tracker.sample()
    clock.now = 5010.3
    gpus = tracker.snapshot()["gpus"]
    assert len(gpus) == 1
    gpu = gpus[0]
    assert gpu["index"] == 1 and gpu["uuid"] == "GPU-aaaa" and gpu["name"] == "NVIDIA GeForce RTX 3090"
    assert gpu["util"]["1"] == approx(1.0)
    assert gpu["util"]["5"] == approx(1.0)
    assert gpu["util"]["10"] == approx(0.5)
    assert gpu["mem_used_mb"] == 1024 and gpu["mem_total_mb"] == 24576
    assert gpu["power_w"] == approx(123.5)
    points = tracker.snapshot(history=True)["history"]["points"]
    assert points[-2]["t"] == 5000 and points[-2]["gpu_util_max"] == approx(1.0)


def test_snapshot_does_not_touch_nvml():
    nvml = FakeNvml()
    source = g3_load.NvmlGpuSource(card_list=lambda: CARDS, nvml_loader=lambda: nvml)
    tracker = make_tracker(gpu_source=source)
    tracker.sample()
    calls = nvml.calls
    started = time.perf_counter()
    for _ in range(20):
        tracker.snapshot("me", history=True)
    elapsed_ms = (time.perf_counter() - started) * 1000 / 20
    assert nvml.calls == calls
    assert elapsed_ms < 5


def test_failing_gpu_source_never_breaks_the_sample():
    class Broken:
        def read(self):
            raise RuntimeError("nvml gone")

    tracker = make_tracker(gpu_source=Broken())
    tracker.sample()
    assert tracker.snapshot()["gpus"] == []


# ---------------------------------------------------------------- middleware + route


def _app(tracker, authorize=None):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, StreamingResponse
    from starlette.routing import Route

    async def work(request):
        return JSONResponse({"ok": True})

    async def stream(request):
        async def body():
            yield b"a"
            yield b"b"

        return StreamingResponse(body())

    async def models(request):
        return JSONResponse({"object": "list"})

    app = Starlette(routes=[
        Route("/v1/work", work, methods=["POST"]),
        Route("/v1/stream", stream, methods=["POST"]),
        Route("/v1/models", models),
        Route("/v1/load", g3_load.load_endpoint(authorize, tracker)),
    ])
    app.add_middleware(g3_load.LoadMiddleware, tracker=tracker, paths=("/v1/work",), prefixes=("/v1/stream",), start_sampler=False)
    return app


def test_middleware_counts_work_paths_only():
    from starlette.testclient import TestClient

    tracker = make_tracker(clock=time.time)
    client = TestClient(_app(tracker))
    assert client.post("/v1/work", headers={"X-G3-Client": "genesis3:t"}).status_code == 200
    assert client.post("/v1/stream", headers={"X-G3-Client": "genesis3:t"}).content == b"ab"
    client.get("/v1/models")
    client.get("/v1/load")
    time.sleep(1.05)
    body = client.get("/v1/load", headers={"X-G3-Client": "genesis3:t"}).json()
    assert body["inflight"] == 0
    assert body["requests_per_s"]["5"] == approx(2 / 5)
    assert body["clients"]["self"]["requests_per_s"]["5"] == approx(2 / 5)
    assert body["clients"]["others"]["requests_per_s"]["5"] == 0.0


def test_route_history_param_headers_and_gate():
    from starlette.exceptions import HTTPException
    from starlette.testclient import TestClient

    tracker = make_tracker(clock=time.time)
    client = TestClient(_app(tracker))
    response = client.get("/v1/load")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert "history" not in response.json()
    assert len(client.get("/v1/load?history=1").json()["history"]["points"]) == 90

    def deny(request):
        raise HTTPException(status_code=401, detail="key required")

    assert TestClient(_app(tracker, authorize=deny)).get("/v1/load").status_code == 401


def test_middleware_is_fail_open():
    from starlette.testclient import TestClient

    class Exploding(g3_load.LoadTracker):
        def begin(self, client):
            raise RuntimeError("meter broken")

    tracker = Exploding("embed", gpu_source=NoGpus())
    client = TestClient(_app(tracker))
    assert client.post("/v1/work").json() == {"ok": True}
