"""Startup warmup: a synthetic clip replaces the missing testaudio sample, so model load and graph capture still
happen at startup. Runs without a GPU: the ASR engine calls are mocked.
"""
import asyncio
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from backend import genesis_whisper_server as server
from backend import genesis_whisper_server_lid as lid
from backend import genesis_whisper_server_local_asr_engine as engine
from backend.genesis_whisper_server_globals import current_settings

WARMUP_SETTINGS = {
    "local_model": "CohereLabs/cohere-transcribe-2.0",
    "local_gpu_device": "cpu",
    "local_model_cache_path": "",
    "local_model_precision": "bf16",
    "transcription_language": "de",
}


class StartupWarmupTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(current_settings, WARMUP_SETTINGS, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _missing_sample(self):
        temp_dir = tempfile.TemporaryDirectory(prefix="genesis-whisper-warmup-tests-")
        self.addCleanup(temp_dir.cleanup)
        return mock.patch.object(server, "WARMUP_SAMPLE", Path(temp_dir.name) / "testaudio" / "Testaudio_02.wav")

    def test_synthetic_clip_is_quiet_mono_float32_at_16_khz(self) -> None:
        audio = server._synthetic_warmup_audio()

        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(len(audio), int(server.WARMUP_SYNTHETIC_SECONDS * 16000))
        self.assertLess(float(np.max(np.abs(audio))), 0.1)
        self.assertGreater(float(np.sqrt(np.mean(audio**2))), 0.01)
        np.testing.assert_array_equal(audio, server._synthetic_warmup_audio())

    def test_missing_sample_falls_back_to_the_synthetic_clip(self) -> None:
        with self._missing_sample():
            audio, label = server._warmup_audio()
        self.assertEqual(len(audio), int(server.WARMUP_SYNTHETIC_SECONDS * 16000))
        self.assertIn("synthetisch", label)

    def test_present_sample_is_still_used(self) -> None:
        temp_dir = tempfile.TemporaryDirectory(prefix="genesis-whisper-warmup-tests-")
        self.addCleanup(temp_dir.cleanup)
        sample = Path(temp_dir.name) / "Testaudio_02.wav"
        sample.write_bytes(b"RIFF")
        decoded = np.ones(1600, dtype=np.float32)
        with (
            mock.patch.object(server, "WARMUP_SAMPLE", sample),
            mock.patch("backend.genesis_whisper_server_audio.load_audio_bytes", return_value=decoded) as load,
        ):
            audio, label = server._warmup_audio()
        load.assert_called_once_with(b"RIFF", "Testaudio_02.wav")
        self.assertIs(audio, decoded)
        self.assertEqual(label, "Testaudio_02.wav")

    def test_the_log_shows_the_length_of_the_sample_transcript_not_its_text(self) -> None:
        with (
            self._missing_sample(),
            mock.patch.object(engine, "load_local_asr_model", return_value=True),
            mock.patch.object(engine, "transcribe_local_asr", return_value="canary words"),
            mock.patch.object(engine, "get_cohere_v2_graph_stats", return_value=None),
            contextlib.redirect_stderr(io.StringIO()) as log,
        ):
            server._warmup_local_asr()
        self.assertIn("12 Zeichen", log.getvalue())
        self.assertNotIn("canary", log.getvalue())

    def test_warmup_loads_and_transcribes_without_the_sample_file(self) -> None:
        with (
            self._missing_sample(),
            mock.patch.object(engine, "load_local_asr_model", return_value=True) as load,
            mock.patch.object(engine, "transcribe_local_asr", return_value="") as transcribe,
            mock.patch.object(engine, "get_cohere_v2_graph_stats", return_value=None),
        ):
            server._warmup_local_asr()

        load.assert_called_once_with(
            "CohereLabs/cohere-transcribe-2.0", "cpu", "", "bf16", cohere_cuda_graphs=True, allow_download=True
        )
        transcribe.assert_called_once()
        audio = transcribe.call_args.args[0]
        self.assertEqual(len(audio), int(server.WARMUP_SYNTHETIC_SECONDS * 16000))
        self.assertEqual(
            transcribe.call_args.kwargs, {"language": "de", "model_id": "CohereLabs/cohere-transcribe-2.0"}
        )

    def test_every_served_model_loads_default_first_each_with_its_own_settings(self) -> None:
        current_settings.update(
            {
                "loaded_models": [
                    {"id": "openai/whisper-large-v3-turbo", "local_gpu_device": "cuda:1", "local_model_precision": "fp16"},
                    {"id": "CohereLabs/cohere-transcribe-2.0"},
                ],
            }
        )
        with (
            self._missing_sample(),
            mock.patch.object(engine, "load_local_asr_model", return_value=True) as load,
            mock.patch.object(engine, "transcribe_local_asr", return_value="") as transcribe,
            mock.patch.object(engine, "get_cohere_v2_graph_stats", return_value=None),
        ):
            server._warmup_local_asr()
        self.assertEqual(
            [call.args[:4] for call in load.call_args_list],
            [
                ("CohereLabs/cohere-transcribe-2.0", "cpu", "", "bf16"),
                ("openai/whisper-large-v3-turbo", "cuda:1", "", "fp16"),
            ],
        )
        self.assertEqual(
            [call.kwargs["model_id"] for call in transcribe.call_args_list],
            ["CohereLabs/cohere-transcribe-2.0", "openai/whisper-large-v3-turbo"],
        )

    def test_a_model_that_fails_to_load_does_not_stop_the_next(self) -> None:
        current_settings["loaded_models"] = [
            {"id": "CohereLabs/cohere-transcribe-2.0"},
            {"id": "openai/whisper-large-v3-turbo"},
        ]
        with (
            self._missing_sample(),
            mock.patch.object(engine, "load_local_asr_model", side_effect=[RuntimeError("OOM"), True]) as load,
            mock.patch.object(engine, "transcribe_local_asr", return_value="") as transcribe,
            mock.patch.object(engine, "get_cohere_v2_graph_stats", return_value=None),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            server._warmup_local_asr()
        self.assertEqual(load.call_count, 2)
        self.assertEqual(transcribe.call_args.kwargs["model_id"], "openai/whisper-large-v3-turbo")

    def test_failed_model_load_skips_the_transcription(self) -> None:
        with (
            self._missing_sample(),
            mock.patch.object(engine, "load_local_asr_model", return_value=False),
            mock.patch.object(engine, "transcribe_local_asr") as transcribe,
        ):
            server._warmup_local_asr()
        transcribe.assert_not_called()


class LanguageDetectionWarmupTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(current_settings, {**WARMUP_SETTINGS, "cohere_language_detection": True}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cohere_with_detection_runs_the_detector_once(self) -> None:
        with (
            mock.patch.object(lid, "load_lid_model", return_value=True) as load,
            mock.patch.object(lid, "detect_languages", return_value=[]) as detect,
        ):
            server._warmup_lid()
        load.assert_called_once_with()
        detect.assert_called_once()
        self.assertEqual(len(detect.call_args.args[0]), 1)

    def test_no_detector_for_other_backends_or_when_switched_off(self) -> None:
        for values in ({"local_model": "openai/whisper-large-v3-turbo"}, {"cohere_language_detection": False}):
            with self.subTest(values=values):
                current_settings.update(values)
                with mock.patch.object(lid, "load_lid_model") as load:
                    server._warmup_lid()
                load.assert_not_called()
                current_settings.update({**WARMUP_SETTINGS, "cohere_language_detection": True})

    def test_no_pass_while_the_asr_model_is_not_loaded(self) -> None:
        # The detector is the ASR model: after a failed ASR load there is nothing to warm, and nothing is loaded here.
        with (
            mock.patch.dict(engine.loaded_asr_models, {}, clear=True),
            mock.patch.object(lid, "detect_languages") as detect,
        ):
            server._warmup_lid()
        detect.assert_not_called()

    def test_a_detector_failure_never_escapes_the_warmup(self) -> None:
        with mock.patch.object(lid, "load_lid_model", side_effect=RuntimeError("CUDA error")):
            server._warmup_lid()

    def test_startup_warms_asr_then_redimnet_then_the_detector(self) -> None:
        order = []

        async def phase(function, *args, **kwargs):
            order.append(function.__name__)

        app = mock.Mock()
        manager = mock.Mock()
        manager.start = mock.AsyncMock()
        with (
            mock.patch.object(server, "load_settings_or_first_start_preset", return_value=(dict(current_settings), False)),
            mock.patch.object(server, "reset_history_audio_store"),
            mock.patch.object(server, "WhisperBatchManager", return_value=manager),
            mock.patch.object(server, "run_blocking_gpu_phase", side_effect=phase),
        ):
            asyncio.run(server.startup_server(app))
        # The detector is the ASR model, so its warmup has to come after the ASR load.
        self.assertEqual(order, ["_warmup_local_asr", "_warmup_redimnet", "_warmup_lid", "_warmup_segmentation"])


class SegmentationWarmupTests(unittest.TestCase):
    def test_always_loads_the_model_turn_helpers_follow_the_switch_and_never_raises(self) -> None:
        from backend import genesis_whisper_server_diarization_engine as diarization_engine
        from backend import genesis_whisper_server_segmentation as seg

        model = mock.Mock()
        cases = (
            ({"speaker_turns_enabled": False}, 1, 0),
            ({"speaker_turns_enabled": True}, 1, 1),
            # a stale engine value of an old settings snapshot changes nothing (the diarization is always local)
            ({"diarization_engine": "dia", "speaker_turns_enabled": False}, 1, 0),
        )
        for values, loads, helpers in cases:
            with self.subTest(values=values):
                with (
                    mock.patch.dict(current_settings, values),
                    mock.patch.object(seg, "load_segmentation_model", return_value=model) as load,
                    mock.patch.object(diarization_engine, "prepare_window_length") as prepare,
                    mock.patch.object(diarization_engine, "_warmup_speaker_turns_helpers") as warm_helpers,
                    mock.patch.object(diarization_engine, "_warmup_local_diarization") as warm_diarization,
                ):
                    server._warmup_segmentation()
                self.assertEqual(load.call_count, loads)
                # the windows of a live section (1.5 s) and of a closer look at voice input (0.75 s)
                self.assertEqual([call.args for call in prepare.call_args_list], [(24000,), (12000,)])
                # the batch diarization (FP16 windows, Viterbi) is warmed whatever the speaker_turns switch says
                self.assertEqual(warm_diarization.call_count, loads)
                self.assertEqual(warm_helpers.call_count, helpers)
        # counter-check: without a seg-3.0 checkpoint nothing further is warmed
        with (
            mock.patch.dict(current_settings, {"speaker_turns_enabled": True}),
            mock.patch.object(seg, "load_segmentation_model", return_value=None),
            mock.patch.object(diarization_engine, "prepare_window_length") as prepare,
            mock.patch.object(diarization_engine, "_warmup_speaker_turns_helpers") as warm_helpers,
            mock.patch.object(diarization_engine, "_warmup_local_diarization") as warm_diarization,
        ):
            server._warmup_segmentation()
        prepare.assert_not_called()
        warm_diarization.assert_not_called()
        warm_helpers.assert_not_called()
        with (
            mock.patch.dict(current_settings, {"speaker_turns_enabled": True}),
            mock.patch.object(seg, "load_segmentation_model", side_effect=RuntimeError("CUDA error")),
        ):
            server._warmup_segmentation()

    def test_speaker_turns_warms_mms_and_silero_only_from_local_files(self) -> None:
        from backend import genesis_whisper_server_diarization_engine as diarization_engine

        wxc = diarization_engine._wxc
        for local in (True, False):
            with self.subTest(local=local):
                with (
                    mock.patch.object(wxc, "mms_available_locally", return_value=local),
                    mock.patch.object(wxc, "silero_available_locally", return_value=local),
                    mock.patch.object(wxc, "_load_mms") as load_mms,
                    mock.patch.object(wxc, "silero_frame_probs") as silero,
                ):
                    diarization_engine._warmup_speaker_turns_helpers()
                if local:
                    load_mms.assert_called_once_with(allow_download=False)
                    silero.assert_called_once()
                else:
                    load_mms.assert_not_called()
                    silero.assert_not_called()
        with (
            mock.patch.object(wxc, "mms_available_locally", return_value=True),
            mock.patch.object(wxc, "silero_available_locally", return_value=True),
            mock.patch.object(wxc, "_load_mms", side_effect=RuntimeError("CUDA error")),
            mock.patch.object(wxc, "silero_frame_probs", side_effect=RuntimeError("kaputt")),
        ):
            diarization_engine._warmup_speaker_turns_helpers()  # logs only


class PackageEnvironmentTests(unittest.TestCase):
    def test_numpy_never_looks_for_large_memory_pages(self) -> None:
        """Read once, when numpy is imported: the package must set it first, and an explicit value wins."""

        for given, expected in ((None, "0"), ("1", "1")):
            env = {name: value for name, value in os.environ.items() if name != "NUMPY_MADVISE_HUGEPAGE"}
            if given is not None:
                env["NUMPY_MADVISE_HUGEPAGE"] = given
            code = "import os, sys, backend; print('numpy' in sys.modules, os.environ['NUMPY_MADVISE_HUGEPAGE'])"
            out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], env=env,
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=True)
            self.assertEqual(out.stdout.split(), ["False", expected])


if __name__ == "__main__":
    unittest.main()
