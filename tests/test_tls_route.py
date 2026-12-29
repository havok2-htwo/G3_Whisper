"""The optional HTTPS port on the real G3_WHISPER app: both ports from one start of the app, the same API keys, uploads
(v1 and v2) answered alike, admin login, the debug switch, the ports, and the start command. The ASR model is a stand-in: no GPU, no download."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import runpy
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend import g3_debug
from backend import g3_tls
from backend import genesis_whisper_server as server
from backend import genesis_whisper_server_audio as audio_module
from backend import genesis_whisper_server_auth as auth
from backend import genesis_whisper_server_history as history
from backend import genesis_whisper_server_storage as storage
from backend.genesis_whisper_server_globals import (
    current_settings,
    history_lock,
    settings_lock,
    transcription_history,
)

MODEL = "openai/whisper-large-v3-turbo"
V2_REQUEST = '{"schema_version": "2.0", "mode": "transcript"}'
PORTS = "/api/admin/ports"
WARMUPS = ("_warmup_local_asr", "_warmup_redimnet", "_warmup_lid", "_warmup_segmentation")


def _clean_environment() -> mock._patch_dict:
    """No G3_TLS_* of this machine (the server reads .env at import)."""
    return mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("G3_TLS_")}, clear=True)


def _free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]


def _wav(seconds: float) -> bytes:
    samples = np.random.default_rng(0).normal(0, 0.2, int(16000 * seconds)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class TlsRouteTests(unittest.TestCase):
    def test_off_by_default_public_and_before_the_catch_all(self) -> None:
        with tempfile.TemporaryDirectory(prefix="g3-whisper-tls-") as temp_dir:
            store = auth.AuthStore(Path(temp_dir))
            store.create_api_key("client")
            with mock.patch.object(auth, "_auth_store", store), mock.patch.object(g3_tls, "_status", g3_tls._payload()):
                response = TestClient(server.app).get("/v1/tls")
            store.flush()
        self.assertEqual(response.json(), {"schema": 1, "enabled": False})
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_start_command_uses_the_documented_ports_and_directory(self) -> None:
        with mock.patch.object(g3_tls, "run_server") as run, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # runpy: the module is already imported
            runpy.run_module("backend.genesis_whisper_server", run_name="__main__")
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs, {
            "service": "whisper", "host": "0.0.0.0", "port": 7861, "tls_dir": server.PROJECT_ROOT / "logs" / "tls",
            "access_log": False,
        })
        settings = g3_tls.read_settings("whisper", "0.0.0.0", 7861, server.PROJECT_ROOT / "logs" / "tls", env={})
        self.assertEqual(settings.port, 17861)


class BothPortsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import cryptography  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("cryptography is not installed") from None
        cls.addClassCleanup(server.app.state._state.clear)  # the batch worker of the finished event loop
        temp_dir = tempfile.TemporaryDirectory(prefix="g3-whisper-tls-")
        cls.addClassCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)

        original = dict(current_settings)

        def restore_settings() -> None:
            with settings_lock:
                current_settings.clear()
                current_settings.update(original)

        cls.addClassCleanup(restore_settings)
        settings = storage.normalize_settings({
            **storage.DEFAULT_SETTINGS, "local_model": MODEL, "loaded_models": [{"id": MODEL}],
            "transcription_language": "de", "local_gpu_device": "cpu",
        })
        cls.store = auth.AuthStore(root)
        cls.addClassCleanup(cls.store.flush)
        cls.key = cls.store.create_api_key("client")["token"]
        cls.store.set_password("admin", "a-long-test-password")
        cls.starts: list[str] = []
        cls.batches: list[int] = []
        cls.left_at_warmup: list[str] = []  # old recordings that were still there when a model loaded

        def transcribe(audio_batch, processing_key):
            cls.batches.append(len(audio_batch))
            return [f"samples {len(audio)} " + hashlib.sha256(audio.tobytes()).hexdigest() for audio in audio_batch]

        def warm_up(name: str) -> None:
            cls.starts.append(name)
            cls.left_at_warmup += [path.name for path in (root / "transcription_log.jsonl", cls.orphan) if path.exists()]

        # The old transcript log and the debug files of this test never lie in the folder of the service.
        cls.root = root
        (root / "transcription_log.jsonl").write_text("old transcripts", encoding="utf-8")
        server.configure_debug(root, root / "transcription_log.jsonl")
        cls.addClassCleanup(server.configure_debug)
        # An upload copy a killed process left behind an hour ago.
        handle, orphan = tempfile.mkstemp(prefix=audio_module.INPUT_PREFIX, suffix=".wav")
        os.close(handle)
        os.utime(orphan, (time.time() - 3600,) * 2)
        cls.orphan = Path(orphan)
        cls.addClassCleanup(cls.orphan.unlink, missing_ok=True)
        cls.log = io.StringIO()  # stdout and stderr of the service, uvicorn included

        tls_port = _free_port()
        patches = [
            _clean_environment(),
            mock.patch.dict(os.environ, {"G3_TLS_ENABLED": "1", "G3_TLS_PORT": str(tls_port),
                                         "G3_TLS_NAMES": "whisper.example"}),
            mock.patch.object(g3_tls, "_status", g3_tls._payload()),
            mock.patch.multiple(g3_tls, _http=(None, None), _two_ports=None),  # set by build_server
            mock.patch.object(auth, "_auth_store", cls.store),
            mock.patch.object(history, "_history_audio_store", history.HistoryDebugAudioStore(
                transcription_history, history_lock, root / "debug-audio", visible_limit=25)),
            mock.patch.object(server, "load_settings_or_first_start_preset", lambda: (settings, False)),
            mock.patch.object(server, "process_local_asr_batch", transcribe),
            mock.patch("sys.stderr", cls.log),
            mock.patch("sys.stdout", cls.log),
            *(mock.patch.object(server, name, lambda name=name: warm_up(name)) for name in WARMUPS),
        ]
        for patch in patches:
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.tls_dir = root / "logs" / "tls"
        cls.http_port = _free_port()
        cls.server = g3_tls.build_server(
            server.app, service="whisper", host="127.0.0.1", port=cls.http_port, tls_dir=cls.tls_dir, access_log=False
        )
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        cls.addClassCleanup(cls._stop)
        deadline = time.monotonic() + 60
        while not cls.server.started:
            if not cls.thread.is_alive() or time.monotonic() > deadline:
                raise AssertionError("the server did not start")
            time.sleep(0.02)
        cls.info = httpx.get(f"http://127.0.0.1:{cls.http_port}/v1/tls", trust_env=False).json()
        if not cls.info["enabled"]:
            raise AssertionError(f"HTTPS did not start: {cls.info}")
        cls.context = ssl.create_default_context(cadata=cls.info["ca_pem"])
        cls.urls = (f"http://127.0.0.1:{cls.http_port}", f"https://127.0.0.1:{cls.info['port']}")

    @classmethod
    def _stop(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(30)
        if cls.thread.is_alive():
            raise AssertionError("the server did not stop")

    @contextlib.contextmanager
    def _client(self, url: str, key: str | None = None):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with httpx.Client(base_url=url, verify=self.context, trust_env=False, timeout=60, headers=headers) as client:
            yield client

    def _on_both(self, call) -> tuple[httpx.Response, httpx.Response]:
        answers = []
        for url in self.urls:
            with self._client(url, self.key) as client:
                answers.append(call(client))
        return answers[0], answers[1]

    def test_the_app_starts_once_and_both_ports_report_the_same_certificate(self) -> None:
        self.assertEqual(self.starts, list(WARMUPS))
        plain, secure = self._on_both(lambda client: client.get("/v1/tls"))
        self.assertEqual(plain.json(), secure.json())
        der = ssl.PEM_cert_to_DER_cert(self.info["ca_pem"])
        self.assertEqual(self.info["ca_sha256"], hashlib.sha256(der).hexdigest())
        self.assertIn("whisper.example", self.info["names"])
        self.assertEqual({path.name for path in self.tls_dir.iterdir()}, {"server.key", "server.pem", "ca.pem"})

    def test_the_same_api_key_is_needed_on_both_ports(self) -> None:
        for url in self.urls:
            with self._client(url) as nobody, self._client(url, self.key) as client, self._client(url, "wrong") as wrong:
                for path in ("/v1/models", "/v1/load"):
                    with self.subTest(url=url, path=path):
                        self.assertEqual(nobody.get(path).status_code, 401)
                        self.assertEqual(wrong.get(path).status_code, 401)
                        self.assertEqual(client.get(path).status_code, 200)
                files = {"file": ("a.wav", _wav(0.5), "audio/wav")}
                self.assertEqual(nobody.post("/v1/audio/transcriptions", files=files).status_code, 401)
                self.assertEqual(nobody.get("/v1/tls").status_code, 200)
                self.assertEqual(nobody.get("/v2/capabilities").status_code, 200)

    def test_uploads_are_transcribed_alike(self) -> None:
        audio = _wav(75)  # 2.4 MB, several chunks
        calls = {
            "v1": lambda client: client.post(
                "/v1/audio/transcriptions", files={"file": ("a.wav", audio, "audio/wav")}, data={"model": MODEL}),
            "text": lambda client: client.post(
                "/v1/audio/transcriptions", files={"file": ("a.wav", audio, "audio/wav")},
                data={"response_format": "text"}),
            "legacy": lambda client: client.post("/transcribe/", files={"file": ("a.wav", audio, "audio/wav")}),
            "v2": lambda client: client.post(
                "/v2/audio/process", files={"file": ("a.wav", audio, "audio/wav")}, data={"request": V2_REQUEST}),
        }

        def text(name: str, response: httpx.Response) -> str:
            self.assertEqual(response.status_code, 200, response.text)
            if name == "text":
                return response.text
            body = response.json()
            return {"v1": body.get("text"), "legacy": body.get("transcription"),
                    "v2": ((body.get("result") or {}).get("transcript") or {}).get("text")}[name]

        for name, call in calls.items():
            with self.subTest(route=name):
                plain, secure = self._on_both(call)
                self.assertIn("samples ", text(name, plain))
                self.assertEqual(text(name, plain), text(name, secure))
        self.assertTrue(self.batches)

    def test_progress_of_an_https_request_is_visible_on_both_ports(self) -> None:
        headers = {"X-Progress-ID": "tlsprogress0123456789"}
        with self._client(self.urls[1], self.key) as client:
            done = client.post("/v2/audio/process", files={"file": ("a.wav", _wav(1), "audio/wav")},
                               data={"request": V2_REQUEST}, headers=headers)
        self.assertEqual(done.status_code, 200, done.text)
        for answer in self._on_both(lambda client: client.get("/v2/progress/tlsprogress0123456789")):
            self.assertEqual(answer.status_code, 200, answer.text)

    def test_a_chunked_upload_without_a_length_works_over_https(self) -> None:
        audio, boundary = _wav(3), "g3-boundary"
        head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                "Content-Type: audio/wav\r\n\r\n").encode()

        def body():
            yield head
            for start in range(0, len(audio), 8192):
                yield audio[start:start + 8192]
            yield f"\r\n--{boundary}--\r\n".encode()

        with self._client(self.urls[1], self.key) as client:
            response = client.post("/v1/audio/transcriptions", content=body(),
                                   headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("samples ", response.json()["text"])

    def test_requests_on_both_ports_count_in_one_load_meter(self) -> None:
        sender = {"X-G3-Client": "tls-load-test"}
        self._on_both(lambda client: client.post("/transcribe/", headers=sender,
                                                 files={"file": ("a.wav", _wav(0.5), "audio/wav")}))
        time.sleep(1.05)  # the windows cover completed seconds
        for answer in self._on_both(lambda client: client.get("/v1/load", headers=sender)):
            self.assertAlmostEqual(answer.json()["clients"]["self"]["requests_per_s"]["10"], 2 / 10, places=3)

    def test_admin_login_works_over_https_with_a_secure_cookie(self) -> None:
        for url, secure in zip(self.urls, (False, True)):
            with self.subTest(url=url), self._client(url) as client:
                login = client.post("/api/admin/auth/login", headers={"Origin": url},
                                    json={"username": "admin", "password": "a-long-test-password"})
                self.assertEqual(login.status_code, 200, login.text)
                self.assertEqual("secure" in login.headers["set-cookie"].lower(), secure)
                self.assertEqual(client.get("/api/admin/auth/whoami").status_code, 200)
                refused = client.post("/api/admin/auth/logout", headers={"Origin": "https://127.0.0.1:1"})
                self.assertEqual(refused.status_code, 403)

    @contextlib.contextmanager
    def _admin(self):
        with self._client(self.urls[0]) as client:
            login = client.post("/api/admin/auth/login", json={"username": "admin", "password": "a-long-test-password"})
            self.assertEqual(login.status_code, 200, login.text)
            yield client

    def _transcribe_on_both(self) -> list[str]:
        upload = {"file": ("canary-name.wav", _wav(1), "audio/wav")}
        v1, v2 = (lambda client: client.post("/transcribe/", files=upload),
                  lambda client: client.post("/v2/audio/process", files=upload, data={"request": V2_REQUEST}))
        texts = [answer.json()["transcription"] for answer in self._on_both(v1)]
        texts += [answer.json()["result"]["transcript"]["text"] for answer in self._on_both(v2)]
        self.assertTrue(all(text.startswith("samples ") for text in texts), texts)
        return texts

    def test_debug_off_leaves_no_trace_of_a_request_on_disk_or_in_the_log(self) -> None:
        self.assertFalse((self.root / "transcription_log.jsonl").exists())  # deleted by the start
        self.assertFalse(self.orphan.exists())  # as well
        self.assertEqual(self.left_at_warmup, [])
        self._transcribe_on_both()
        with self._admin() as client:
            self.assertEqual(client.get("/api/admin/debug").json()["on"], False)
            stats = client.get("/api/admin/stats")
        self.assertGreaterEqual(stats.json()["summary"]["total_requests"], 4)
        self.assertEqual({entry["transcript_chars"] for entry in stats.json()["history"][:4]}, {78})
        written = "".join(path.read_text(encoding="utf-8", errors="replace")
                          for path in self.root.rglob("*") if path.is_file())
        self.assertFalse((self.root / "debug.log").exists())
        for text in (stats.text, written, self.log.getvalue()):
            self.assertNotIn("samples ", text)
            self.assertNotIn("canary-name", text)
        self.assertNotIn("/transcribe/", self.log.getvalue())

    def test_debug_on_records_both_ports_and_off_deletes_it(self) -> None:
        log = self.root / "debug.log"
        with self._client(self.urls[0]) as nobody:
            self.assertEqual(nobody.put("/api/admin/debug", json={"on": True}).status_code, 401)
        with self._admin() as client:
            self.assertEqual(client.put("/api/admin/debug", json={"on": True, "hours": None}).json()["until"], None)
            self.addCleanup(g3_debug._configured().switch, False)
            texts = self._transcribe_on_both()
            time.sleep(0.1)  # uvicorn writes the access line after the answer
            self.assertEqual({entry["transcript"] for entry in client.get("/api/admin/stats").json()["history"][:4]},
                             set(texts))
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["transcript"] for record in records if record["kind"] == "transcript"], texts)
            paths = [record["path"] for record in records if record["kind"] == "access"]
            self.assertEqual((paths.count("/transcribe/"), paths.count("/v2/audio/process")), (2, 2))
            self.assertNotIn("samples ", self.log.getvalue())
            self.assertEqual(client.put("/api/admin/debug", json={"on": False}).json()["on"], False)
            self.assertFalse(log.exists())
            self.assertNotIn("samples ", client.get("/api/admin/stats").text)

    def test_ports_need_the_admin_and_no_other_site(self) -> None:
        with self._client(self.urls[0]) as nobody, self._client(self.urls[1], self.key) as client:
            for caller in (nobody, client):
                self.assertEqual(caller.get(PORTS).status_code, 401)
                self.assertEqual(caller.put(PORTS, json={"https_port": _free_port()}).status_code, 401)
        with self._admin() as client:
            for headers in ({"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
                refused = client.put(PORTS, json={"https_port": _free_port()}, headers=headers)
                self.assertEqual(refused.status_code, 403)
            self.assertEqual(client.get("/v1/tls").json(), self.info)
        self.assertFalse((self.root / "logs" / "tls-port.json").exists())

    def test_the_admin_changes_the_https_port_while_the_service_runs(self) -> None:
        old, new, saved = self.info["port"], _free_port(), self.root / "logs" / "tls-port.json"
        https = {"enabled": True, "port": old, "saved_port": None, "default_port": old, "error": None}
        state = {"schema": 1, "http": {"host": "127.0.0.1", "port": self.http_port}, "https": https}
        with self._admin() as client:
            shown = client.get(PORTS)
            self.assertEqual(shown.json(), state)
            self.assertEqual(shown.headers["cache-control"], "no-store")
            refused = client.put(PORTS, json={"https_port": self.http_port})
            self.assertEqual((refused.status_code, refused.json()["code"]), (400, "invalid_port"))

            answer = client.put(PORTS, json={"https_port": new}, headers={"Origin": self.urls[0]})
            self.addCleanup(saved.unlink, missing_ok=True)
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertEqual(answer.json(), {**state, "https": {**https, "port": new, "saved_port": new}})
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["https_port"], new)
            with self._client(self.urls[1]) as closed, self.assertRaises(httpx.ConnectError):
                closed.get("/v1/tls")
            with self._client(f"https://127.0.0.1:{new}", self.key) as moved:  # same certificate
                self.assertEqual(moved.get("/v1/tls").json(), {**self.info, "port": new})
                files = {"file": ("a.wav", _wav(0.5), "audio/wav")}
                self.assertEqual(moved.post("/transcribe/", files=files).status_code, 200)

            self.assertEqual(client.put(PORTS, json={"https_port": None}).json(), state)
        self.assertFalse(saved.exists())
        self.assertEqual(self.starts, list(WARMUPS))  # no model was loaded again

    def test_an_unknown_ca_is_refused(self) -> None:
        with self.assertRaises(httpx.ConnectError):
            httpx.get(f"{self.urls[1]}/v1/tls", trust_env=False)


if __name__ == "__main__":
    sys.exit(unittest.main())
