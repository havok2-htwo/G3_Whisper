"""Server-decided served models (loaded_models): migration, per-model overrides, routing by the request's model
(never by language), listings, the v1 404 / v2 MODEL_NOT_LOADED errors and the admin apply.

Runs without a GPU: model loads and transcriptions are faked.
"""
import asyncio
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import genesis_whisper_server_admin as admin
from backend import genesis_whisper_server_api as api
from backend import genesis_whisper_server_models as models
from backend import genesis_whisper_server_storage as storage
from backend import genesis_whisper_server_v2 as v2
from backend.genesis_whisper_server_lid import LanguageDecision
from backend.genesis_whisper_server_globals import (
    COHERE_LANGUAGE_CODES,
    COHERE_V2_MODEL_ID,
    PARAKEET_MODEL_ID,
    current_settings,
    loaded_asr_models,
)
from tests.test_model_selection import _AdminCase, status_rows
from tests.test_v2_api import _CapturingApp, _payload, _request, _upload

WHISPER_TURBO = "openai/whisper-large-v3-turbo"
WHISPER_TINY = "openai/whisper-tiny"

# The shape of the live settings file before loaded_models existed (Optimus, 17.12.; secrets left out).
OLD_SETTINGS_FILE = {
    "local_model": COHERE_V2_MODEL_ID,
    "local_gpu_device": "cuda:0",
    "local_model_precision": "bf16",
    "local_model_cache_path": "/models",
    "transcription_language": "auto",
    "batch_max_segments": 16,
    "cohere_cuda_graphs": True,
    "model_profiles": {WHISPER_TURBO: {"batch_max_segments": 4, "local_model_precision": "fp16"}},
}


def two_models(**values):
    """Cohere (default) plus Whisper turbo on the second card, normalised like a saved file."""
    return storage.normalize_settings(
        {
            **storage.DEFAULT_SETTINGS,
            "local_model_cache_path": "cache",
            "local_gpu_device": "cuda:0",
            "loaded_models": [
                {"id": COHERE_V2_MODEL_ID},
                {"id": WHISPER_TURBO, "local_gpu_device": "cuda:1", "local_model_precision": "fp16"},
            ],
            **values,
        }
    )


class MigrationTests(unittest.TestCase):
    def test_an_old_file_serves_exactly_its_model_with_the_values_of_today(self) -> None:
        normalized = storage.normalize_settings(OLD_SETTINGS_FILE)
        self.assertEqual(normalized["loaded_models"], [{"id": COHERE_V2_MODEL_ID}])
        self.assertEqual(normalized["local_model"], COHERE_V2_MODEL_ID)
        self.assertEqual(models.served_model_ids(normalized), [COHERE_V2_MODEL_ID])
        # The default model runs with the top-level values, exactly the processing key of before.
        self.assertEqual(
            models.processing_key_for(None, settings=normalized),
            (COHERE_V2_MODEL_ID, "cuda:0", "/models", "auto", "bf16"),
        )
        effective = models.model_settings(normalized, COHERE_V2_MODEL_ID)
        for key in ("local_gpu_device", "local_model_precision", "batch_max_segments", "cohere_cuda_graphs"):
            self.assertEqual(effective[key], normalized[key])

    def test_loading_an_old_file_never_fails_and_adds_the_key(self) -> None:
        with tempfile.TemporaryDirectory(prefix="genesis-whisper-migration-") as temp_dir:
            settings_file = os.path.join(temp_dir, "settings.json")
            with open(settings_file, "w", encoding="utf-8") as file_obj:
                json.dump(OLD_SETTINGS_FILE, file_obj)
            with mock.patch.object(storage, "LOGS_DIR", temp_dir), mock.patch.object(storage, "SETTINGS_FILE", settings_file):
                loaded = storage.load_settings()
        self.assertEqual(loaded["loaded_models"], [{"id": COHERE_V2_MODEL_ID}])
        self.assertEqual(loaded["local_gpu_device"], "cuda:0")

    def test_garbage_entries_fall_back_to_the_default_model(self) -> None:
        for value in (None, [], "x", [{"id": "no/such-model"}], [{"nope": 1}], [42]):
            with self.subTest(value=value):
                normalized = storage.normalize_settings({**OLD_SETTINGS_FILE, "loaded_models": value})
                self.assertEqual(normalized["loaded_models"], [{"id": COHERE_V2_MODEL_ID}])

    def test_entries_are_catalog_ids_without_repeats_and_keep_their_order(self) -> None:
        normalized = storage.normalize_settings(
            {
                **OLD_SETTINGS_FILE,
                "loaded_models": [WHISPER_TURBO, {"id": "no/such"}, {"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}],
            }
        )
        self.assertEqual([entry["id"] for entry in normalized["loaded_models"]], [WHISPER_TURBO, COHERE_V2_MODEL_ID])

    def test_a_default_that_is_not_served_becomes_the_first_served_model(self) -> None:
        normalized = storage.normalize_settings({**OLD_SETTINGS_FILE, "loaded_models": [{"id": WHISPER_TURBO}]})
        self.assertEqual(normalized["local_model"], WHISPER_TURBO)

    def test_overrides_are_checked_and_unknown_keys_dropped(self) -> None:
        normalized = storage.normalize_settings(
            {
                **OLD_SETTINGS_FILE,
                "loaded_models": [
                    {"id": COHERE_V2_MODEL_ID},
                    {
                        "id": WHISPER_TURBO,
                        "local_gpu_device": " cuda:1 ",
                        "local_model_precision": "nonsense",
                        "languages": ["uk"],
                        "whatever": 1,
                    },
                ],
            }
        )
        entry = normalized["loaded_models"][1]
        self.assertEqual(entry["local_gpu_device"], "cuda:1")
        # An invalid precision falls back to this model's own default (Whisper: fp16).
        self.assertEqual(entry["local_model_precision"], "fp16")
        self.assertNotIn("languages", entry)
        self.assertNotIn("whatever", entry)


class PerModelSettingsTests(unittest.TestCase):
    def test_an_override_wins_and_a_missing_one_uses_the_profile_or_the_global_value(self) -> None:
        settings = two_models(model_profiles={WHISPER_TURBO: {"batch_max_segments": 4}})
        whisper = models.model_settings(settings, WHISPER_TURBO)
        self.assertEqual(whisper["local_gpu_device"], "cuda:1")
        self.assertEqual(whisper["local_model_precision"], "fp16")
        self.assertEqual(whisper["batch_max_segments"], 4)
        self.assertEqual(whisper["local_model"], WHISPER_TURBO)
        cohere = models.model_settings(settings, COHERE_V2_MODEL_ID)
        self.assertEqual(cohere["local_gpu_device"], "cuda:0")
        self.assertEqual(
            models.processing_key_for(WHISPER_TURBO, settings=settings)[:2], (WHISPER_TURBO, "cuda:1")
        )

    def test_load_signature_changes_only_with_that_models_load_values(self) -> None:
        before = two_models()
        after = two_models(
            loaded_models=[
                {"id": COHERE_V2_MODEL_ID},
                {"id": WHISPER_TURBO, "local_gpu_device": "cuda:0", "local_model_precision": "fp16"},
            ]
        )
        self.assertEqual(models.load_signature(before, COHERE_V2_MODEL_ID), models.load_signature(after, COHERE_V2_MODEL_ID))
        self.assertNotEqual(models.load_signature(before, WHISPER_TURBO), models.load_signature(after, WHISPER_TURBO))


class RoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = two_models()

    def test_empty_and_generic_aliases_mean_the_default(self) -> None:
        for name in (None, "", "  ", "whisper-1", "WHISPER-1"):
            with self.subTest(name=name):
                self.assertEqual(models.resolve_model_name(name, self.settings), COHERE_V2_MODEL_ID)

    def test_a_served_model_is_found_by_id_case_short_name_and_label(self) -> None:
        for name in (WHISPER_TURBO, WHISPER_TURBO.upper(), "whisper-large-v3-turbo"):
            with self.subTest(name=name):
                self.assertEqual(models.resolve_model_name(name, self.settings), WHISPER_TURBO)

    def test_a_catalog_model_that_is_not_served_is_refused_even_with_the_fallback(self) -> None:
        with self.assertRaises(models.ModelNotLoadedError) as raised:
            models.resolve_model_name(WHISPER_TINY, self.settings, unknown_fallback=True)
        self.assertEqual(raised.exception.loaded, [COHERE_V2_MODEL_ID, WHISPER_TURBO])

    def test_a_name_that_is_no_catalog_model_needs_the_fallback(self) -> None:
        with self.assertRaises(models.ModelNotLoadedError):
            models.resolve_model_name("gpt-4o-transcribe", self.settings)
        self.assertEqual(
            models.resolve_model_name("gpt-4o-transcribe", self.settings, unknown_fallback=True), COHERE_V2_MODEL_ID
        )

    def test_no_language_routing_a_request_without_model_always_runs_on_the_default(self) -> None:
        self.assertEqual(models.route_request(None, "de", self.settings), COHERE_V2_MODEL_ID)
        self.assertEqual(models.route_request(None, "auto", self.settings), COHERE_V2_MODEL_ID)
        # uk is something only Whisper can do, but the default (Cohere) is not swapped for it: 422 as before.
        with self.assertRaises(models.UnsupportedLanguageError):
            models.route_request(None, "uk", self.settings)
        self.assertEqual(models.route_request(WHISPER_TURBO, "uk", self.settings), WHISPER_TURBO)

    def test_a_named_model_that_cannot_do_the_language_is_refused(self) -> None:
        with self.assertRaises(models.UnsupportedLanguageError):
            models.route_request(COHERE_V2_MODEL_ID, "uk", self.settings)


class _PublicCase(unittest.TestCase):
    def setUp(self) -> None:
        settings = mock.patch.dict(current_settings, two_models(), clear=True)
        settings.start()
        self.addCleanup(settings.stop)
        slots = mock.patch.dict(loaded_asr_models, {}, clear=True)
        slots.start()
        self.addCleanup(slots.stop)
        loaded_asr_models[COHERE_V2_MODEL_ID] = {"model": object(), "model_identifier": (COHERE_V2_MODEL_ID,)}


class V1PublicTests(_PublicCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = FastAPI()
        api.create_api(self.app)
        self.app.state.whisper_batch_manager = object()
        self.app.state.local_gpu_lock = asyncio.Lock()
        self.client = TestClient(self.app)
        self.keys = []

        async def fake_submit(_manager, segments, key, _languages, _request_id):
            self.keys.append(key)
            return [SimpleNamespace(text="hallo", batch_id="b1", model_id=key[0]) for _ in segments]

        for patcher in (
            mock.patch.object(api, "authorize_api_key", return_value=None),
            mock.patch.object(api, "load_audio_file", return_value=np.zeros(16000, dtype=np.float32)),
            mock.patch.object(api, "submit_by_language", side_effect=fake_submit),
            mock.patch.object(api, "append_history_entry"),
            mock.patch.object(api, "log_transcription"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def post(self, model: str | None):
        data = {} if model is None else {"model": model}
        return self.client.post(
            "/v1/audio/transcriptions", data=data, files={"file": ("a.wav", io.BytesIO(b"x"), "audio/wav")}
        )

    def test_models_lists_exactly_the_served_models_default_first_then_whisper_1(self) -> None:
        body = self.client.get("/v1/models").json()
        self.assertEqual([row["id"] for row in body["data"]], [COHERE_V2_MODEL_ID, WHISPER_TURBO, "whisper-1"])
        self.assertEqual([row["default"] for row in body["data"]], [True, False, False])
        # Configured but not resident (still loading, failed): listed, loaded false. Never an empty list.
        self.assertEqual([row["loaded"] for row in body["data"][:2]], [True, False])

    def test_two_served_models_are_routed_by_id(self) -> None:
        loaded_asr_models[WHISPER_TURBO] = {"model": object()}
        for model, expected in ((None, COHERE_V2_MODEL_ID), ("whisper-1", COHERE_V2_MODEL_ID), (WHISPER_TURBO, WHISPER_TURBO)):
            with self.subTest(model=model):
                self.keys.clear()
                response = self.post(model)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {"text": "hallo"})
                self.assertEqual({key[0] for key in self.keys}, {expected})
        # The routed model runs with its own values (device override).
        self.keys.clear()
        self.post(WHISPER_TURBO)
        self.assertEqual(self.keys[0][1], "cuda:1")

    def test_a_model_that_is_not_served_is_404_and_nothing_runs(self) -> None:
        response = self.post(WHISPER_TINY)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {
                "error": {
                    "code": "model_not_loaded",
                    "message": f"model '{WHISPER_TINY}' is not loaded on this server",
                    "type": "invalid_request_error",
                    "param": "model",
                    "loaded_models": [COHERE_V2_MODEL_ID, WHISPER_TURBO],
                }
            },
        )
        # Nothing was queued, so the batch worker (the only place a request loads) never sees it; its own guard is
        # BatchWorkerDefenceTests.
        self.assertEqual(self.keys, [])

    def test_unknown_names_follow_the_fallback_switch(self) -> None:
        self.assertEqual(self.post("my-client-default").status_code, 404)
        current_settings["unknown_model_fallback"] = True
        self.assertEqual(self.post("my-client-default").status_code, 200)
        self.assertEqual(self.keys[-1][0], COHERE_V2_MODEL_ID)


class BatchWorkerDefenceTests(_PublicCase):
    def test_the_batch_worker_refuses_a_model_that_is_not_served(self) -> None:
        from backend import genesis_whisper_server_local_asr_engine as engine

        with mock.patch.object(engine, "_prepare_model_loading_options", side_effect=AssertionError("no load")), \
                mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(engine.ModelNotConfiguredError):
                api.process_local_asr_batch([np.zeros(16000, dtype=np.float32)], (WHISPER_TINY, "cpu", "", "auto", "fp16"))
        self.assertNotIn(WHISPER_TINY, loaded_asr_models)


class RequestPathLoadTests(_PublicCase):
    """A request-path load (the batch worker) of a served model that is not resident: never a download, and a failed
    load is not retried under the GPU lock for every request."""

    def setUp(self) -> None:
        super().setUp()
        from backend import genesis_whisper_server_local_asr_engine as engine

        self.engine = engine
        engine._LOAD_FAILED_AT.clear()
        engine.LOCAL_ASR_LOAD_ERRORS.clear()
        self.addCleanup(engine._LOAD_FAILED_AT.clear)
        self.addCleanup(engine.LOCAL_ASR_LOAD_ERRORS.clear)
        stderr = mock.patch("sys.stderr", io.StringIO())
        stderr.start()
        self.addCleanup(stderr.stop)

    def test_a_missing_whisper_model_is_read_from_the_cache_only(self) -> None:
        engine = self.engine
        with mock.patch.object(engine, "WhisperProcessor") as processor_cls, mock.patch.object(
            engine, "WhisperForConditionalGeneration"
        ) as model_cls:
            processor_cls.from_pretrained.side_effect = OSError("not in the cache")
            with self.assertRaises(RuntimeError):
                api.process_local_asr_batch([np.zeros(16000, dtype=np.float32)], (WHISPER_TURBO, "cpu", "cache", "auto", "fp16"))
        self.assertIs(processor_cls.from_pretrained.call_args.kwargs.get("local_files_only"), True)
        model_cls.from_pretrained.assert_not_called()
        self.assertNotIn(WHISPER_TURBO, loaded_asr_models)

    def test_a_missing_cohere_or_parakeet_model_is_never_downloaded(self) -> None:
        engine = self.engine
        with tempfile.TemporaryDirectory() as cache, mock.patch.object(
            engine, "snapshot_download", side_effect=AssertionError("no download")
        ):
            with self.assertRaises(engine.ModelNotDownloadedError):
                engine._resolve_cohere_pretrained_source(COHERE_V2_MODEL_ID, cache, None, allow_download=False)
        calls = []

        def offline_only(**kwargs):
            calls.append(kwargs)
            if not kwargs.get("local_files_only"):
                raise AssertionError("no download")
            raise FileNotFoundError("not in the cache")

        with mock.patch.dict("sys.modules", {"onnx_asr": mock.Mock()}), mock.patch.object(
            engine, "snapshot_download", side_effect=offline_only
        ):
            with self.assertRaises(engine.ModelNotDownloadedError):
                engine._load_parakeet_model(PARAKEET_MODEL_ID, False, "cache", None, allow_download=False)
        self.assertEqual(len(calls), 1)

    def test_only_an_admin_load_may_download(self) -> None:
        engine = self.engine
        seen = []

        def resolve(_model_id, _cache, _token, allow_download):
            seen.append(allow_download)
            raise engine.ModelNotDownloadedError("missing")

        with mock.patch.object(engine, "_resolve_cohere_pretrained_source", side_effect=resolve), mock.patch.dict(
            loaded_asr_models, {}, clear=True
        ):
            self.assertFalse(engine.load_local_asr_model(COHERE_V2_MODEL_ID, "cpu", "", "bf16"))
            self.assertFalse(engine.load_local_asr_model(COHERE_V2_MODEL_ID, "cpu", "", "bf16", admin=True))
        self.assertEqual(seen, [False, True])

    def test_a_model_counts_as_loading_only_while_its_load_runs(self) -> None:
        engine = self.engine
        during = []

        def prepare(*_args):
            during.append(engine.is_local_model_loading(WHISPER_TURBO))
            raise RuntimeError("CUDA out of memory")

        with mock.patch.object(engine, "_prepare_model_loading_options", side_effect=prepare), mock.patch.dict(
            loaded_asr_models, {}, clear=True
        ):
            self.assertFalse(engine.is_local_model_loading(WHISPER_TURBO))
            self.assertFalse(engine.load_local_asr_model(WHISPER_TURBO, "cuda:1", "", "fp16", admin=True))
        self.assertEqual(during, [True])
        # A failed load is no longer loading (the admin sees "failed").
        self.assertFalse(engine.is_local_model_loading(WHISPER_TURBO))

    def test_a_failed_request_load_is_not_retried_at_once_but_an_admin_load_is(self) -> None:
        engine = self.engine
        clock = [1000.0]
        with mock.patch.object(
            engine, "_prepare_model_loading_options", side_effect=RuntimeError("CUDA out of memory")
        ) as prepare, mock.patch.object(engine.time, "monotonic", side_effect=lambda: clock[0]), mock.patch.dict(
            loaded_asr_models, {}, clear=True
        ):
            self.assertFalse(engine.load_local_asr_model(WHISPER_TURBO, "cuda:1", "", "fp16"))
            self.assertFalse(engine.load_local_asr_model(WHISPER_TURBO, "cuda:1", "", "fp16"))
            self.assertEqual(prepare.call_count, 1)
            self.assertIn("out of memory", engine.get_last_local_asr_load_error(WHISPER_TURBO))
            # Other load values (the admin changed the entry) are a new attempt.
            self.assertFalse(engine.load_local_asr_model(WHISPER_TURBO, "cuda:0", "", "fp16"))
            self.assertEqual(prepare.call_count, 2)
            # An admin always tries.
            self.assertFalse(engine.load_local_asr_model(WHISPER_TURBO, "cuda:0", "", "fp16", admin=True))
            self.assertEqual(prepare.call_count, 3)
            # After the back-off a request tries again.
            clock[0] += engine.LOAD_RETRY_BACKOFF_SECONDS + 1
            self.assertFalse(engine.load_local_asr_model(WHISPER_TURBO, "cuda:0", "", "fp16"))
            self.assertEqual(prepare.call_count, 4)


class Bf16DeviceTests(unittest.TestCase):
    """Amendment 10: no bf16 on a pre-Ampere card (RTX 2070 SUPER, compute capability 7.5): fp16 with a log."""

    def setUp(self) -> None:
        from backend import genesis_whisper_server_local_asr_engine as engine

        self.engine = engine

    def dtype(self, precision, device, capability):
        engine = self.engine
        stderr = io.StringIO()
        with mock.patch.object(engine.torch.cuda, "get_device_capability", return_value=capability) as probe, \
                mock.patch("sys.stderr", stderr):
            result = engine._resolve_requested_torch_dtype(precision, True, device)
        return result, probe, stderr.getvalue()

    def test_bf16_on_turing_falls_back_to_fp16_with_a_log(self) -> None:
        dtype, probe, log = self.dtype("bf16", "cuda:1", (7, 5))
        self.assertEqual(dtype, self.engine.torch.float16)
        self.assertIn("cuda:1", log)
        # The card the model goes to is asked, not the current device.
        self.assertEqual(str(probe.call_args.args[0]), "cuda:1")

    def test_bf16_on_ampere_stays_bf16(self) -> None:
        dtype, _probe, _log = self.dtype("bf16", "cuda:0", (8, 6))
        self.assertEqual(dtype, self.engine.torch.bfloat16)

    def test_fp8_needs_bf16_on_its_own_card(self) -> None:
        with self.assertRaises(RuntimeError):
            self.dtype("fp8", "cuda:1", (7, 5))

    def test_device_options_say_which_card_has_bf16(self) -> None:
        engine = self.engine
        with mock.patch.object(engine.torch.cuda, "is_available", return_value=True), mock.patch.object(
            engine.torch.cuda, "get_device_capability", side_effect=lambda device: (8, 6) if device.index == 0 else (7, 5)
        ):
            self.assertIs(engine.device_supports_bf16("cuda:0"), True)
            self.assertIs(engine.device_supports_bf16("cuda:1"), False)
            self.assertIsNone(engine.device_supports_bf16("cpu"))
            self.assertIsNone(engine.device_supports_bf16("auto"))


class WhisperBatchSizeTests(unittest.TestCase):
    def test_whisper_runs_in_passes_of_its_own_batch_size(self) -> None:
        from backend import genesis_whisper_server_local_asr_engine as engine
        import torch

        passes = []

        class Processor:
            def __call__(self, batch, **_kwargs):
                return SimpleNamespace(input_features=torch.zeros(len(batch), 80, 3000))

            def batch_decode(self, ids, **_kwargs):
                return [" t "] * int(ids.shape[0])

        class Model:
            def generate(self, features, **kwargs):
                passes.append((int(features.shape[0]), kwargs))
                return torch.zeros(int(features.shape[0]), 2, dtype=torch.long)

        audio = [np.zeros(1600, dtype=np.float32)] * 5
        with mock.patch.object(engine, "_get_model_device_and_dtype", return_value=(torch.device("cpu"), torch.float32)):
            texts = engine._transcribe_whisper_batch(Processor(), Model(), audio, "uk", batch_size=2)
        self.assertEqual([size for size, _ in passes], [2, 2, 1])
        self.assertEqual(passes[0][1], {"task": "transcribe", "language": "uk"})
        self.assertEqual(texts, ["t"] * 5)

    def test_the_batch_worker_hands_the_models_own_batch_size_to_the_engine(self) -> None:
        settings = two_models()
        settings["loaded_models"][1]["batch_max_segments"] = 4
        with mock.patch.dict(current_settings, settings, clear=True), mock.patch.object(
            api, "load_local_asr_model", return_value=True
        ), mock.patch.object(api, "transcribe_local_asr_batch", return_value=["x"]) as transcribe:
            api.process_local_asr_batch([np.zeros(16000, dtype=np.float32)] * 16, (WHISPER_TURBO, "cuda:1", "", "auto", "fp16"))
        self.assertEqual(transcribe.call_args.kwargs["batch_size"], 4)


class V2PublicTests(_PublicCase):
    def setUp(self) -> None:
        super().setUp()
        self.app = _CapturingApp()
        v2.create_v2_api(self.app)
        self.endpoint = self.app.routes[("POST", "/v2/audio/process")]
        self.seen = []

    def call(self, request_body: dict):
        from starlette.datastructures import FormData

        upload = _upload()
        raw = json.dumps(request_body)
        form = FormData([("file", upload), ("request", raw)])

        async def fake_transcribe(_request, _audio, language_override=None):
            self.seen.append((v2.current_request_model(), v2._request_processing_key(language_override)))
            return "text", 5, 1, v2._processing_key()[0], LanguageDecision(
                languages=[], language=language_override or "de", source="request" if language_override else "setting"
            )

        with mock.patch.object(v2, "_parse_multipart_parts", new=mock.AsyncMock(return_value=(form, upload, raw))), \
                mock.patch.object(v2, "authorize_api_key", return_value=None), \
                mock.patch.object(v2, "load_audio_file", return_value=np.full(16000, 0.1, dtype=np.float32)), \
                mock.patch.object(v2, "_record_log"), \
                mock.patch.object(v2, "_transcribe_audio", side_effect=fake_transcribe):
            return asyncio.run(self.endpoint(_request(self.app)))

    def test_without_model_the_default_runs_also_with_a_language(self) -> None:
        response = self.call({"schema_version": "2.0", "mode": "transcript", "language": "de"})
        self.assertEqual(response.status_code, 200, _payload(response))
        self.assertEqual(self.seen[0][0], COHERE_V2_MODEL_ID)
        self.assertEqual(_payload(response)["models"]["asr"]["id"], COHERE_V2_MODEL_ID)

    def test_a_named_served_model_runs_with_its_own_key(self) -> None:
        response = self.call({"schema_version": "2.0", "mode": "transcript", "language": "uk", "model": WHISPER_TURBO})
        self.assertEqual(response.status_code, 200, _payload(response))
        model, key = self.seen[0]
        self.assertEqual((model, key[0], key[1], key[3]), (WHISPER_TURBO, WHISPER_TURBO, "cuda:1", "uk"))
        self.assertEqual(_payload(response)["models"]["asr"]["id"], WHISPER_TURBO)

    def test_a_model_that_is_not_served_is_model_not_loaded(self) -> None:
        response = self.call({"schema_version": "2.0", "mode": "transcript", "model": WHISPER_TINY})
        payload = _payload(response)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(payload["error"]["code"], "MODEL_NOT_LOADED")
        self.assertEqual(payload["error"]["details"]["loaded_models"], [COHERE_V2_MODEL_ID, WHISPER_TURBO])
        self.assertEqual(self.seen, [])

    def test_uk_without_model_stays_a_422_on_a_cohere_default(self) -> None:
        response = self.call({"schema_version": "2.0", "mode": "transcript", "language": "uk"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(_payload(response)["error"]["code"], "INVALID_REQUEST")
        self.assertEqual(self.seen, [])


class CapabilitiesTests(_PublicCase):
    def setUp(self) -> None:
        super().setUp()
        app = FastAPI()
        v2.create_v2_capabilities_api(app)
        self.client = TestClient(app)

    def test_models_carry_their_languages_and_options_stay_the_defaults(self) -> None:
        body = self.client.get("/v2/capabilities").json()
        self.assertEqual(body["model"]["id"], COHERE_V2_MODEL_ID)
        self.assertEqual([row["id"] for row in body["models"]], [COHERE_V2_MODEL_ID, WHISPER_TURBO])
        self.assertEqual([row["default"] for row in body["models"]], [True, False])
        self.assertEqual([row["loaded"] for row in body["models"]], [True, False])
        self.assertEqual(body["models"][0]["languages"], list(COHERE_LANGUAGE_CODES))
        self.assertIn("uk", body["models"][1]["languages"])
        self.assertEqual(set(body["models"][0]), {"id", "label", "backend", "loaded", "default", "languages"})
        # language.options keeps its meaning: what a request without model may send (the default model's list).
        self.assertEqual(body["language"]["options"], ["auto", *COHERE_LANGUAGE_CODES])


class AdminApplyTests(_AdminCase):
    def setUp(self) -> None:
        super().setUp()
        self.unloaded = []

        def fake_unload(model_id):
            self.unloaded.append(model_id)
            return admin.loaded_asr_models.pop(model_id, None) is not None

        patcher = mock.patch.object(admin, "_unload_model", side_effect=fake_unload)
        patcher.start()
        self.addCleanup(patcher.stop)

    def put(self, entries, default=None):
        body = {"loaded_models": entries}
        if default is not None:
            body["default_model"] = default
        return self.client.put("/api/admin/models/served", json=body)

    def test_adding_a_model_loads_only_it_with_its_device(self) -> None:
        response = self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO, "local_gpu_device": "cuda:1"}])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.loaded, [WHISPER_TURBO])
        self.assertEqual(self.unloaded, [])
        self.assertEqual(admin.loaded_asr_models[WHISPER_TURBO]["model_identifier"][1], "cuda:1")
        self.assertIn(COHERE_V2_MODEL_ID, admin.loaded_asr_models)
        saved = self.saved()
        self.assertEqual(saved["local_model"], COHERE_V2_MODEL_ID)
        self.assertEqual([entry["id"] for entry in saved["loaded_models"]], [COHERE_V2_MODEL_ID, WHISPER_TURBO])

    def test_changing_one_entry_reloads_only_that_entry(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO, "local_gpu_device": "cuda:1"}])
        self.loaded.clear()
        response = self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO, "local_gpu_device": "cuda:0"}])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.loaded, [WHISPER_TURBO])
        self.assertEqual(self.unloaded, [])

    def test_removing_a_model_unloads_only_it(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        self.loaded.clear()
        response = self.put([{"id": COHERE_V2_MODEL_ID}])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.unloaded, [WHISPER_TURBO])
        self.assertEqual(self.loaded, [])
        self.assertEqual(list(admin.loaded_asr_models), [COHERE_V2_MODEL_ID])

    def test_a_model_that_is_not_downloaded_cannot_be_added(self) -> None:
        self.statuses = status_rows(ready=(COHERE_V2_MODEL_ID,))
        response = self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.loaded, [])

    def test_invalid_payloads_are_400(self) -> None:
        for entries, default in (
            ([], None),
            ([{"id": "no/such"}], None),
            ([{"id": COHERE_V2_MODEL_ID}, {"id": COHERE_V2_MODEL_ID}], None),
            ([{"id": COHERE_V2_MODEL_ID, "languages": ["uk"]}], None),
            ([{"id": COHERE_V2_MODEL_ID}], WHISPER_TURBO),
        ):
            with self.subTest(entries=entries, default=default):
                self.assertEqual(self.put(entries, default).status_code, 400)
        self.assertEqual(self.loaded, [])

    def test_a_failed_load_is_reported_and_the_others_keep_serving(self) -> None:
        self.failing.add(WHISPER_TURBO)
        response = self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn(WHISPER_TURBO, body["load_errors"])
        rows = {row["id"]: row for row in body["models"]}
        self.assertEqual(rows[WHISPER_TURBO]["serving_state"], "failed")
        self.assertEqual(rows[COHERE_V2_MODEL_ID]["serving_state"], "resident")
        self.assertIn(COHERE_V2_MODEL_ID, admin.loaded_asr_models)

    def test_a_model_whose_load_is_running_reports_loading(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        with mock.patch.object(admin, "is_local_model_loading", side_effect=lambda model_id: model_id == WHISPER_TURBO):
            rows = {row["id"]: row for row in self.client.get("/api/admin/models").json()["models"]}
        self.assertEqual(rows[WHISPER_TURBO]["serving_state"], "loading")
        self.assertEqual(rows[COHERE_V2_MODEL_ID]["serving_state"], "resident")
        # Not served: no state, even while something loads.
        self.assertIsNone(rows[WHISPER_TINY]["serving_state"])

    def test_a_resident_torch_model_reports_its_real_precision(self) -> None:
        import torch

        # bf16 asked on a card without bf16: the weights are float16, the setting stays bf16.
        weights = torch.nn.Linear(4, 4).to(torch.float16)
        admin.loaded_asr_models[COHERE_V2_MODEL_ID] = {
            "model": weights,
            "model_identifier": (COHERE_V2_MODEL_ID, "cuda:1", "cache", "bf16"),
        }
        rows = {row["id"]: row for row in self.client.get("/api/admin/models").json()["models"]}
        self.assertEqual(rows[COHERE_V2_MODEL_ID]["precision"], "float16")
        self.assertEqual(rows[COHERE_V2_MODEL_ID]["requested_precision"], "bf16")
        self.assertEqual(rows[COHERE_V2_MODEL_ID]["weights_mb"], round((16 + 4) * 2 / (1024 * 1024), 1))
        # Not resident: no precision.
        self.assertIsNone(rows[WHISPER_TURBO]["precision"])
        self.assertIsNone(rows[WHISPER_TURBO]["requested_precision"])

    def test_a_new_default_brings_its_values_and_keeps_both_resident(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        self.loaded.clear()
        response = self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}], default=WHISPER_TURBO)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved()["local_model"], WHISPER_TURBO)
        self.assertEqual(set(admin.loaded_asr_models), {COHERE_V2_MODEL_ID, WHISPER_TURBO})

    def test_settings_put_with_a_new_local_model_replaces_only_the_default_entry(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": PARAKEET_MODEL_ID}])
        self.loaded.clear()
        response = self.client.put("/api/admin/settings", json={"local_model": WHISPER_TURBO})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [entry["id"] for entry in self.saved()["loaded_models"]], [WHISPER_TURBO, PARAKEET_MODEL_ID]
        )
        self.assertEqual(self.unloaded, [COHERE_V2_MODEL_ID])
        self.assertEqual(self.loaded, [WHISPER_TURBO])

    def test_a_settings_change_of_a_value_the_default_overrides_takes_effect(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID, "local_model_precision": "fp16"}, {"id": WHISPER_TURBO}])
        self.loaded.clear()
        previous = self.saved()["local_model_precision"]
        # Sent unchanged (the whole form is saved): the override stays.
        response = self.client.put("/api/admin/settings", json={"local_model_precision": previous})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved()["loaded_models"][0], {"id": COHERE_V2_MODEL_ID, "local_model_precision": "fp16"})
        self.assertEqual(self.loaded, [])
        # Changed in the settings form: it is the default model's value now, the shadowing override goes.
        new_value = "fp32" if previous != "fp32" else "bf16"
        response = self.client.put("/api/admin/settings", json={"local_model_precision": new_value})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.saved()["loaded_models"][0], {"id": COHERE_V2_MODEL_ID})
        self.assertEqual(self.loaded, [COHERE_V2_MODEL_ID])
        self.assertEqual(admin.loaded_asr_models[COHERE_V2_MODEL_ID]["model_identifier"][3], new_value)

    def test_a_served_apply_cannot_run_while_a_settings_save_applies(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        inner = []
        load = self.fake_load

        def load_and_race(settings):
            # Runs inside the settings PUT's apply: a second admin apply must be refused, not run alongside. (The same
            # entries with both models resident: without the lock it would answer 200 at once, it needs no GPU.)
            body = {"loaded_models": [{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}]}
            inner.append(self.client.put("/api/admin/models/served", json=body))
            return load(settings)

        with mock.patch.object(admin, "_load_model_for_settings", side_effect=load_and_race):
            response = self.client.put("/api/admin/settings", json={"local_gpu_device": "cuda:1"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(inner)
        self.assertTrue(all(item.status_code == 409 for item in inner))
        self.assertEqual([entry["id"] for entry in self.saved()["loaded_models"]], [COHERE_V2_MODEL_ID, WHISPER_TURBO])

    def test_queued_jobs_of_a_removed_model_keep_their_language_only_where_the_default_can(self) -> None:
        captured = {}
        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(
                    whisper_batch_manager=SimpleNamespace(
                        fail_over_model=lambda model_id, retarget: captured.update(model=model_id, retarget=retarget)
                    )
                )
            )
        )
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        failed = models.model_settings(admin._settings_snapshot(), WHISPER_TURBO)
        admin._fail_over_queued_jobs(request, failed, removed=True)
        self.assertEqual(captured["model"], WHISPER_TURBO)
        retarget = captured["retarget"]
        short = [np.zeros(16000, dtype=np.float32)]
        key = retarget((WHISPER_TURBO, "cuda:1", "cache", "de", "fp16"), short)
        self.assertEqual((key[0], key[3]), (COHERE_V2_MODEL_ID, "de"))
        # uk on Cohere: an error like a direct request, not a transcript in the wrong language.
        with self.assertRaises(admin.ModelFailoverError) as raised:
            retarget((WHISPER_TURBO, "cuda:1", "cache", "uk", "fp16"), short)
        self.assertIn("uk", str(raised.exception))

    def test_settings_put_with_unchanged_models_reloads_nothing(self) -> None:
        self.put([{"id": COHERE_V2_MODEL_ID}, {"id": WHISPER_TURBO}])
        self.loaded.clear()
        response = self.client.put("/api/admin/settings", json={"batch_max_segments": 3})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.loaded, [])
        self.assertEqual(self.unloaded, [])


if __name__ == "__main__":
    unittest.main()
