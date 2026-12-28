"""What the debug switch means for this service: with debug off nothing about a single request stays longer than
5 minutes, no transcript stays at all and nothing reaches the disk or the normal log. The switch itself is tested in
test_g3_debug.py, the running service on both ports in test_tls_route.py. CPU only, no models."""
from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import weakref
from collections import deque
from pathlib import Path
from unittest import mock

from backend import g3_debug
from backend import genesis_whisper_server as server
from backend import genesis_whisper_server_audio as audio
from backend import genesis_whisper_server_auth as auth
from backend import genesis_whisper_server_batching as batching
from backend import genesis_whisper_server_history as history
from backend import genesis_whisper_server_lid as lid
from backend import genesis_whisper_server_local_asr_engine as engine
from backend import genesis_whisper_server_progress as progress
from backend import genesis_whisper_server_storage as storage
from backend.genesis_whisper_server_debug import describe_error
from backend.genesis_whisper_server_globals import (
    batch_history,
    batch_runtime_state,
    batch_state_lock,
    current_settings,
    job_history,
)
from tests.test_asr_batching import _SchedulerTestCase

CANARY = "canary transcript of a private call"
LIMIT = g3_debug.MAX_AGE_S


@contextlib.contextmanager
def later(seconds: float):
    now = time.monotonic
    with mock.patch.object(time, "monotonic", lambda: now() + seconds):
        yield


class DebugTestCase(unittest.TestCase):
    """A debug switch, a history and an audio store of their own, wired like the service."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory(prefix="g3-whisper-debug-")
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.legacy = self.root / "transcription_log.jsonl"
        self.log = self.root / "debug.log"
        self.entries: deque = deque(maxlen=100)
        self.store = history.HistoryDebugAudioStore(self.entries, threading.Lock(), self.root / "debug-audio")
        for patch in (
            mock.patch.object(history, "_history_audio_store", self.store),
            mock.patch.dict(current_settings, {"debug_retain_history_audio": False}),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        server.configure_debug(self.root, self.legacy)
        self.addCleanup(server.configure_debug)
        self.debug = g3_debug._configured()

    def request(self, **values) -> str:
        entry = {"timestamp": "2026-12-28 10:00:00", "source_ip": "203.0.113.7", "transcript": CANARY,
                 "total_duration_ms": 40, "transcription_duration_ms": 10, **values}
        history_id = history.append_history_entry(entry)
        storage.log_transcription(entry)
        return history_id


class HistoryTests(DebugTestCase):
    def test_debug_off_keeps_the_length_but_never_the_text(self) -> None:
        self.request()
        self.assertNotIn(CANARY, repr(self.entries))
        shown = history.get_history_snapshot()[0]
        self.assertEqual(shown["transcript_chars"], len(CANARY))
        self.assertNotIn("transcript", shown)
        self.assertEqual([path.name for path in self.root.iterdir()], [])

    def test_entries_go_five_minutes_after_the_end_and_the_sums_stay(self) -> None:
        self.request()
        self.request(total_duration_ms=20, transcription_duration_ms=None)
        with later(LIMIT - 5):
            history.prune_history(LIMIT)
            self.assertEqual(len(self.entries), 2)
        with later(LIMIT + 1):
            history.prune_history(LIMIT)
        self.assertEqual(history.get_history_snapshot(), [])
        self.assertEqual(history.get_history_summary(), {
            "total_requests": 2, "avg_total_duration_ms": 30.0, "avg_transcription_duration_ms": 10.0,
        })

    def test_the_cleanup_of_the_service_reaches_every_list(self) -> None:
        self.request()
        with batch_state_lock:
            batch_history.clear()
            job_history.clear()
        batching._remember(batch_history, {"batch_id": "b"})
        batching._remember(job_history, {"request_id": "j"})
        server.login_rate_limiter.begin("203.0.113.7")
        with later(LIMIT + 1):
            self.debug._check()
        self.assertEqual((len(self.entries), len(batch_history), len(job_history)), (0, 0, 0))
        self.assertNotIn("203.0.113.7", server.login_rate_limiter._attempts)

    def test_the_time_of_the_end_is_not_shown(self) -> None:
        self.request()
        self.assertNotIn(history.ENDED_AT, history.get_history_snapshot()[0])

    def test_debug_on_records_the_text_and_switching_off_drops_it(self) -> None:
        self.debug.switch(True)
        self.request()
        self.assertEqual(history.get_history_snapshot()[0]["transcript"], CANARY)
        record = json.loads(self.log.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual((record["kind"], record["transcript"], record["source_ip"]), ("transcript", CANARY, "203.0.113.7"))
        self.assertFalse(self.legacy.exists())
        with later(LIMIT + 60):  # debug on: no cleanup
            self.debug._check()
        self.assertEqual(len(self.entries), 1)

        self.debug.switch(False)
        self.assertNotIn(CANARY, repr(self.entries))
        self.assertEqual([path.name for path in self.root.iterdir()], [])

    def test_the_old_transcript_log_is_deleted_at_a_start_with_debug_off(self) -> None:
        self.legacy.write_text(CANARY, encoding="utf-8")
        settings = self.root / "genesis_whisper_settings.json"
        settings.write_text("{}", encoding="utf-8")
        self.debug.start()
        self.debug.stop()
        self.assertEqual([path.name for path in self.root.iterdir()], [settings.name])


class AudioTests(DebugTestCase):
    def capture(self, history_id: str) -> str:
        return history.capture_history_audio(history_id, b"RIFF-audio", "a.wav", "audio/wav")["status"]

    def test_the_setting_alone_keeps_no_audio(self) -> None:
        current_settings["debug_retain_history_audio"] = True
        history.sync_history_audio()
        self.assertFalse(history.history_audio_wanted())
        self.assertEqual(self.capture(self.request()), "not_retained")

    def test_debug_alone_keeps_no_audio(self) -> None:
        self.debug.switch(True)
        self.assertEqual(self.capture(self.request()), "not_retained")

    def test_both_keep_it_from_the_next_request_on_and_the_end_of_debug_deletes_it(self) -> None:
        current_settings["debug_retain_history_audio"] = True
        self.debug.switch(True)
        history_id = self.request()
        self.assertEqual(self.capture(history_id), "available")
        self.assertEqual(len(list((self.root / "debug-audio").iterdir())), 1)
        self.debug.switch(False)
        self.assertEqual(list((self.root / "debug-audio").iterdir()), [])
        self.assertIsNone(history.acquire_history_audio(history_id))


class SchedulerTests(_SchedulerTestCase):
    async def asyncSetUp(self) -> None:
        self.log = io.StringIO()
        patch = mock.patch("sys.stderr", self.log)
        patch.start()
        self.addCleanup(patch.stop)
        await super().asyncSetUp()

    async def test_a_failed_batch_leaves_the_place_of_the_error_not_its_text(self) -> None:
        self.scenario.failing_owner = "bad"
        self.scenario.manual = False
        task = self.submit("bad", 1)
        with self.assertRaisesRegex(RuntimeError, "simulierter Modellfehler"):  # the caller still gets the text
            await self.scenario.drain(task)
            await task
        state = self.manager.snapshot()
        for text in (state["last_error"], state["recent_batches"][0]["error"], state["recent_jobs"][0]["error"]):
            self.assertRegex(text, r"^RuntimeError at test_asr_batching\.py:\d+")
        self.assertIn("RuntimeError at test_asr_batching.py", self.log.getvalue())
        self.assertNotIn("simulierter Modellfehler", self.log.getvalue() + json.dumps(state))

    async def test_only_what_ended_is_forgotten_and_the_totals_stay(self) -> None:
        done = self.submit("done", 1)
        await self.scenario.wait_for_batches(1)
        self.scenario.release()
        await done
        await self.settle()
        processed = batch_runtime_state["total_batches_processed"]
        running = self.submit("running", 1)
        await self.scenario.wait_for_batches(2)
        state = self.manager.snapshot()
        self.assertEqual([entry["request_id"] for entry in state["recent_jobs"]], ["done"])
        self.assertNotIn(batching.ENDED_AT, state["recent_batches"][0] | state["recent_jobs"][0])
        with later(LIMIT + 1):
            batching.prune_recent(LIMIT)
        state = self.manager.snapshot()
        self.assertEqual((state["recent_batches"], state["recent_jobs"]), ([], []))
        self.assertEqual([job["request_id"] for job in state["jobs"]], ["running"])
        self.assertEqual((state["last_batch_completed_at"], state["last_batch_duration_ms"]), (None, None))
        self.assertEqual(state["total_batches_processed"], processed)
        await self.scenario.drain(running)
        self.assertEqual([item.text for item in await running], ["running:0"])


    async def test_the_idle_worker_holds_neither_the_last_recording_nor_its_text(self) -> None:
        self.scenario.failing_owner = "bad"
        for count, owner in enumerate(("good", "bad"), 1):  # after a failed batch as well
            task = self.submit(owner, 1)
            await self.scenario.wait_for_batches(count)
            job = weakref.ref(*self.manager._jobs.values())  # it owns the audio and the results
            self.scenario.release()
            await asyncio.wait((task,))
            self.assertEqual(task.exception() is None, owner == "good")
            del task
            await self.settle()
            gc.collect()
            self.assertIsNone(job(), owner)


class StartTests(DebugTestCase, unittest.IsolatedAsyncioTestCase):
    async def test_old_recordings_go_before_the_models_load_and_a_failed_start_ends_the_cleanup(self) -> None:
        self.legacy.write_text(CANARY, encoding="utf-8")
        hook = sys.excepthook

        async def models_fail(app) -> None:
            self.assertFalse(self.legacy.exists())
            self.assertTrue(self.debug._thread.is_alive())
            self.assertIsNot(sys.excepthook, hook)
            raise RuntimeError("no model")

        with mock.patch.object(server, "startup_server", models_fail), self.assertRaisesRegex(RuntimeError, "no model"):
            async with server.lifespan(server.app):
                self.fail("started")
        self.assertFalse(self.debug._thread.is_alive())
        self.assertIs(sys.excepthook, hook)


class UploadCopyTests(DebugTestCase):
    """The file ffmpeg reads: what a killed process left goes soon, what this process converts stays."""

    def setUp(self) -> None:
        super().setUp()
        self.temp = self.root / "tmp"
        self.temp.mkdir()
        patch = mock.patch.object(tempfile, "gettempdir", return_value=str(self.temp))
        patch.start()
        self.addCleanup(patch.stop)

    @staticmethod
    def age(path, seconds: float) -> None:
        os.utime(path, (time.time() - seconds,) * 2)

    def round(self) -> list[str]:
        self.debug._next_cleanup = 0.0
        self.debug._check()
        return [path.name for path in self.temp.iterdir()]

    def test_a_copy_that_is_still_young_at_the_restart_goes_within_five_minutes(self) -> None:
        orphan = self.temp / "genesis-whisper-input-abcd1234.m4a"
        for debug_on in (False, True):
            with self.subTest(debug_on=debug_on):
                self.debug.switch(debug_on)
                orphan.write_bytes(b"x")
                self.age(orphan, 10)  # systemd starts the service again after 10 s
                self.debug.start()
                self.addCleanup(self.debug.stop)
                self.assertEqual(self.round(), [orphan.name])
                self.age(orphan, 300 - g3_debug.CLEANUP_EVERY_S)  # the last round before the 5 minutes are over
                self.assertEqual(self.round(), [])

    def test_a_running_conversion_keeps_its_file_however_long_it_takes(self) -> None:
        with audio._seekable_ffmpeg_input(io.BytesIO(b"recording"), "a.m4a") as path:
            self.age(path, 3600)
            self.assertEqual(self.round(), [os.path.basename(path)])
        self.assertEqual(self.round(), [])
        self.assertEqual(audio._active_inputs, set())

    def test_a_copy_that_could_not_be_deleted_is_tried_again(self) -> None:
        with mock.patch.object(audio.os, "unlink", side_effect=PermissionError):
            with audio._seekable_ffmpeg_input(io.BytesIO(b"recording"), "a.m4a") as path:
                pass
        self.age(path, 300)
        self.assertEqual(self.round(), [])


class NormalLogTests(DebugTestCase):
    def printed(self, call) -> str:
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
            call()
        return err.getvalue() + out.getvalue()

    def test_error_texts_go_to_debug_log_only(self) -> None:
        def fail() -> None:
            try:
                raise KeyError(CANARY)
            except KeyError as exc:
                print(describe_error(exc))

        self.assertRegex(self.printed(fail), r"^KeyError at test_debug_switch\.py:\d+ \(fail\)\n$")
        self.assertFalse(self.log.exists())
        self.debug.switch(True)
        self.assertNotIn(CANARY, self.printed(fail))
        self.assertIn(CANARY, self.log.read_text(encoding="utf-8"))

    def test_the_detected_language_of_a_request_is_no_line_of_the_normal_log(self) -> None:
        decision = lid.LanguageDecision(languages=["de"], language="de", source="detected", model="m",
                                        seconds={"de": 4.04}, duration_ms=3)
        self.assertEqual(self.printed(lambda: lid.log_decision(decision, ["de:0.9"])), "")
        self.debug.switch(True)
        self.assertEqual(self.printed(lambda: lid.log_decision(decision, ["de:0.9"])), "")
        record = json.loads(self.log.read_text(encoding="utf-8"))
        self.assertEqual((record["kind"], record["language"], record["seconds"]), ("language_detection", "de", {"de": 4.0}))

    def test_a_request_on_a_loaded_model_prints_nothing(self) -> None:
        identifier = ("m", "cpu", "", "fp16")
        slots = {"m": {"model": object(), "model_identifier": identifier}}
        with mock.patch.dict(engine.loaded_asr_models, slots, clear=True):
            self.assertEqual(self.printed(lambda: engine.load_local_asr_model(*identifier, admin=True)), "")

    def test_a_failed_load_keeps_its_reason_but_prints_no_values_of_the_traceback(self) -> None:
        with (
            mock.patch.object(engine, "_prepare_model_loading_options", side_effect=RuntimeError("CUDA out of memory")),
            mock.patch.dict(engine.loaded_asr_models, {}, clear=True),
            mock.patch.dict(engine.LOCAL_ASR_LOAD_ERRORS, {}, clear=True),
            mock.patch.dict(engine._LOAD_FAILED_AT, {}, clear=True),
            mock.patch.object(engine, "LAST_LOCAL_ASR_LOAD_ERROR", None),
        ):
            text = self.printed(lambda: engine.load_local_asr_model("openai/whisper-tiny", "cpu", "", "fp16", admin=True))
        self.assertEqual(text.count("CUDA out of memory"), 1)
        self.assertIn("in _load_into_slot", text)


class OtherTracesTests(unittest.TestCase):
    def test_progress_is_forgotten_within_five_minutes_without_another_request(self) -> None:
        self.assertEqual(progress.capability()["ttl_seconds"], int(LIMIT))
        self.assertLessEqual(progress.registry._ttl_s + g3_debug.CLEANUP_EVERY_S, 300)
        now = [1000.0]
        registry = progress.ProgressRegistry(clock=lambda: now[0])
        registry.finish(registry.start("finished-0123456789", None), "completed")
        registry.start("running-00123456789", None)
        now[0] += LIMIT + 1
        registry.prune()
        self.assertEqual(list(registry._entries), ["running-00123456789"])

    def test_login_addresses_go_after_the_window_and_a_block_stays(self) -> None:
        limiter = auth.LoginRateLimiter(max_failures=1, window_seconds=60)
        limiter.begin("203.0.113.7")
        limiter.prune()
        self.assertGreater(limiter.begin("203.0.113.7"), 0)
        with later(61):
            limiter.prune()
        self.assertEqual(len(limiter._attempts), 0)

    def test_only_old_upload_copies_of_this_service_are_removed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="g3-whisper-inputs-") as folder:
            root = Path(folder)
            old, fresh = root / "genesis-whisper-input-abcd1234.m4a", root / "genesis-whisper-input-efgh5678.m4a"
            others = [root / name for name in (
                "genesis-whisper-input-notes.txt", "genesis-whisper-input-abcd1234.m4a.bak", "x-genesis-whisper-input-abcd1234.wav")]
            for path in (old, fresh, *others):
                path.write_bytes(b"x")
                if path != fresh:
                    os.utime(path, (time.time() - 400,) * 2)
            kept = {path.name for path in (fresh, *others)}
            with contextlib.suppress(OSError, NotImplementedError):
                (root / "genesis-whisper-input-link0000.wav").symlink_to(others[0])
                os.utime(root / "genesis-whisper-input-link0000.wav", (0, 0), follow_symlinks=False)
                kept.add("genesis-whisper-input-link0000.wav")
            with mock.patch.object(tempfile, "gettempdir", return_value=folder):
                self.assertEqual(audio.remove_orphaned_inputs(), 1)
            self.assertEqual({path.name for path in root.iterdir()}, kept)

    def test_the_names_of_real_upload_copies_match(self) -> None:
        for filename in ("a.wav", "a.MP4", "noname", "a.tar.gz"):
            with audio._seekable_ffmpeg_input(io.BytesIO(b"x"), filename) as path:
                self.assertRegex(os.path.basename(path), rf"^{audio._INPUT_NAME.pattern}$")


if __name__ == "__main__":
    unittest.main()
