"""GET /v1/load on the real G3_WHISPER app: wired before the catch-all route, same gate as /v1/models, the work
routes (v1 and v2) are counted for their sender, and queued covers waiting long jobs and GPU-lock waiters."""
from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend import genesis_whisper_server as server
from backend import genesis_whisper_server_auth as auth
from backend.genesis_whisper_server_globals import batch_runtime_state, batch_state_lock
from backend.genesis_whisper_server_gpu import BACKGROUND, INTERACTIVE, PriorityGpuLock, gpu_class_scope


class LoadRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="g3-whisper-load-")
        self.store = auth.AuthStore(Path(self.temp_dir.name))
        self.store_patch = mock.patch.object(auth, "_auth_store", self.store)
        self.store_patch.start()

    def tearDown(self) -> None:
        self.store.flush()
        self.store_patch.stop()
        self.temp_dir.cleanup()

    def test_load_route_answers_json_not_the_catch_all(self) -> None:
        client = TestClient(server.app)  # no lifespan: no model load, no batch worker
        response = client.get("/v1/load?history=1")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["object"], "load")
        self.assertEqual(body["service"], "whisper")
        self.assertEqual(body["windows_s"], [1, 5, 10, 30, 60])
        self.assertEqual(len(body["history"]["points"]), 90)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn("history", client.get("/v1/load").json())

    def test_load_route_needs_a_key_once_one_exists(self) -> None:
        created = self.store.create_api_key("client")
        client = TestClient(server.app)
        self.assertEqual(client.get("/v1/load").status_code, 401)
        ok = client.get("/v1/load", headers={"Authorization": f"Bearer {created['token']}"})
        self.assertEqual(ok.status_code, 200)

    def test_v1_and_v2_requests_count_for_their_sender_and_load_itself_does_not(self) -> None:
        sender = f"genesis3:test-{uuid.uuid4().hex[:8]}"
        headers = {"X-G3-Client": sender}
        client = TestClient(server.app)
        # Bodies without audio: refused at once, but they went through the measured routes.
        client.post("/v2/audio/process", headers=headers)
        client.post("/v1/audio/transcriptions", headers=headers)
        client.post("/transcribe/", headers=headers)
        for _ in range(3):
            client.get("/v1/load", headers={"X-G3-Client": "load-only"})
            client.get("/v1/models", headers={"X-G3-Client": "load-only"})
        time.sleep(1.05)  # the windows cover completed seconds
        body = client.get("/v1/load", headers=headers).json()
        self.assertAlmostEqual(body["clients"]["self"]["requests_per_s"]["5"], 3 / 5, places=3)
        self.assertEqual(body["clients"]["self"]["inflight"], 0)
        poller = client.get("/v1/load", headers={"X-G3-Client": "load-only"}).json()
        self.assertEqual(poller["clients"]["self"]["requests_per_s"]["5"], 0)

    def test_queued_counts_waiting_long_jobs_and_gpu_lock_waiters(self) -> None:
        async def scenario() -> int:
            lock = PriorityGpuLock()
            await lock.acquire()
            with gpu_class_scope(INTERACTIVE):
                interactive = asyncio.ensure_future(lock.acquire())
            with gpu_class_scope(BACKGROUND):
                background = asyncio.ensure_future(lock.acquire())
            await asyncio.sleep(0)
            with mock.patch.object(server.app, "state", SimpleNamespace(local_gpu_lock=lock)):
                queued = server._whisper_queue_depth()
            for waiter in (interactive, background):
                waiter.cancel()
            await asyncio.gather(interactive, background, return_exceptions=True)
            return queued

        with batch_state_lock:
            before = batch_runtime_state.get("waiting_jobs")
            batch_runtime_state["waiting_jobs"] = 2
        try:
            self.assertEqual(asyncio.run(scenario()), 4)
        finally:
            with batch_state_lock:
                batch_runtime_state["waiting_jobs"] = before

    def test_queued_is_zero_without_a_lock(self) -> None:
        with mock.patch.object(server.app, "state", SimpleNamespace()):
            self.assertEqual(server._whisper_queue_depth(), 0)


if __name__ == "__main__":
    unittest.main()
