"""Cohere Transcribe 2.0 (cohere_asr_v2, native in transformers 5) as a local ASR backend.

CPU only: the processor and the model are faked. Covers the registry, the language rules (2.0 keeps "auto", it
detects by itself), the engine batch path and the "native" language detection, where 2.0 itself is the detector.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from backend import genesis_whisper_server as server
from backend import genesis_whisper_server_admin as admin
from backend import genesis_whisper_server_lid as lid
from backend import genesis_whisper_server_local_asr_engine as engine
from backend import genesis_whisper_server_model_manager as model_manager
from backend import genesis_whisper_server_storage as storage
from backend.genesis_whisper_server_globals import (
    COHERE_LANGUAGE_CODES,
    COHERE_V2_MODEL_ID,
    LEGACY_COHERE_MODEL_ID,
    LOCAL_ASR_MODEL_MAP,
    PARAKEET_MODEL_ID,
    current_settings,
    get_effective_transcription_language,
    get_local_model_backend,
    language_detection_applies,
    loaded_asr_models,
    migrate_legacy_model_id,
    uses_cohere_v2_backend,
    uses_language_detection_backend,
    uses_whisper_backend,
    uses_whole_audio_backend,
)

# 2.0's prompt: <|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|xx or unklang|>
_VOCAB = [
    "<pad>", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|clean|>", "<|unklang|>",
    *[f"<|{code}|>" for code in COHERE_LANGUAGE_CODES],
]
_TOKEN_IDS = {token: index for index, token in enumerate(_VOCAB)}


class _FakeTokenizer:
    unk_token_id = -1

    def convert_tokens_to_ids(self, token: str) -> int:
        return _TOKEN_IDS.get(token, self.unk_token_id)


class _Inputs(dict):
    """BatchFeature stand-in: ``to`` returns itself, ``get`` reads like a dict."""

    def to(self, device, dtype=None):
        self.moved_to = (str(device), dtype)
        return self


class _FakeProcessor:
    def __init__(self, chunks_per_item: int = 1) -> None:
        self.tokenizer = _FakeTokenizer()
        self.requests: list[dict] = []
        self.decodes: list[dict] = []
        self.chunks_per_item = chunks_per_item

    def apply_transcription_request(self, audio, language=None, transcript_mode="verbatim"):
        self.requests.append({"count": len(audio), "language": language, "transcript_mode": transcript_mode})
        rows = len(audio) * self.chunks_per_item
        slot = "<|unklang|>" if language is None else f"<|{language}|>"
        prompt = [_TOKEN_IDS[token] for token in ("<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", slot)]
        chunk_index = [(item, chunk) for item in range(len(audio)) for chunk in range(self.chunks_per_item)]
        return _Inputs(
            input_features=torch.zeros((rows, 10, 128)),
            attention_mask=torch.ones((rows, 10), dtype=torch.long),
            decoder_input_ids=torch.tensor([prompt] * rows),
            audio_chunk_index=chunk_index,
            lengths=[len(item) for item in audio],
        )

    def decode(self, predicted_ids, skip_special_tokens, audio_chunk_index):
        self.decodes.append({"skip_special_tokens": skip_special_tokens, "audio_chunk_index": audio_chunk_index})
        items = sorted({item for item, _ in audio_chunk_index})
        return [f"text-{int(predicted_ids[0][0])}-{item}" for item in items]


class _FakeModel:
    """generate echoes a marker; a forward pass returns language-slot logits favouring ``preferred``."""

    def __init__(self, preferred: str = "en") -> None:
        self.preferred = preferred
        self.forward_prefixes: list[list[list[int]]] = []
        self.generate_calls = 0
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))

    def parameters(self):
        return iter([self.weight])

    def generate(self, **inputs):
        self.generate_calls += 1
        return torch.full((int(inputs["input_features"].shape[0]), 3), 7)

    def __call__(self, input_features, attention_mask, decoder_input_ids):
        self.forward_prefixes.append(decoder_input_ids.tolist())
        batch, length = decoder_input_ids.shape
        logits = torch.zeros((batch, length, len(_VOCAB)))
        logits[:, -1, _TOKEN_IDS["<|unklang|>"]] = 30.0  # not a language: must never win
        logits[:, -1, _TOKEN_IDS[f"<|{self.preferred}|>"]] = 8.0
        logits[:, -1, _TOKEN_IDS["<|de|>"]] = 4.0 if self.preferred != "de" else 8.0
        return SimpleNamespace(logits=logits)


class RegistryTests(unittest.TestCase):
    def test_model_is_its_own_backend(self) -> None:
        self.assertEqual(get_local_model_backend(COHERE_V2_MODEL_ID), "cohere_transcribe_v2")
        self.assertTrue(uses_cohere_v2_backend(COHERE_V2_MODEL_ID))
        self.assertFalse(uses_whisper_backend(COHERE_V2_MODEL_ID))
        self.assertTrue(uses_whole_audio_backend(COHERE_V2_MODEL_ID))
        self.assertTrue(uses_language_detection_backend(COHERE_V2_MODEL_ID))

    def test_it_is_the_default_model_with_bf16(self) -> None:
        self.assertEqual(storage.DEFAULT_SETTINGS["local_model"], COHERE_V2_MODEL_ID)
        self.assertEqual(storage.DEFAULT_SETTINGS["local_model_precision"], "bf16")
        defaults = storage.normalize_settings({})
        self.assertEqual(defaults["local_model"], COHERE_V2_MODEL_ID)
        self.assertEqual(defaults["local_model_precision"], "bf16")

    def test_the_removed_03_2026_is_no_model_any_more(self) -> None:
        self.assertNotIn(LEGACY_COHERE_MODEL_ID, LOCAL_ASR_MODEL_MAP.values())
        self.assertNotIn("cohere_transcribe", {get_local_model_backend(value) for value in LOCAL_ASR_MODEL_MAP.values()})
        self.assertNotIn(LEGACY_COHERE_MODEL_ID, model_manager._supported_model_specs())
        self.assertNotIn("cohere_transcribe", storage.MODEL_SETTINGS_FIELDS)
        # Not migrated here: a request to delete the old model's files must never reach the 2.0 cache.
        with self.assertRaises(ValueError):
            model_manager.delete_model_cache(LEGACY_COHERE_MODEL_ID, "")

    def test_the_removed_id_migrates_to_2_0(self) -> None:
        self.assertEqual(LEGACY_COHERE_MODEL_ID, "CohereLabs/cohere-transcribe-03-2026")
        self.assertEqual(migrate_legacy_model_id(LEGACY_COHERE_MODEL_ID), COHERE_V2_MODEL_ID)
        self.assertEqual(migrate_legacy_model_id("  coherelabs/COHERE-transcribe-03-2026 "), COHERE_V2_MODEL_ID)
        self.assertEqual(migrate_legacy_model_id(COHERE_V2_MODEL_ID), COHERE_V2_MODEL_ID)
        self.assertEqual(migrate_legacy_model_id("openai/whisper-base"), "openai/whisper-base")
        self.assertIsNone(migrate_legacy_model_id(None))

    def test_download_and_cache_check_need_no_remote_code(self) -> None:
        spec = model_manager._supported_model_specs()[COHERE_V2_MODEL_ID]
        self.assertEqual(spec["backend"], "cohere_transcribe_v2")
        self.assertIn("processor_config.json", spec["required_files"])
        self.assertIn("tokenizer.json", spec["required_files"])
        self.assertFalse(any(name.endswith(".py") for name in spec["required_files"]))
        self.assertNotIn("preprocessor_config.json", spec["required_files"])
        self.assertIn(COHERE_V2_MODEL_ID, model_manager._DOWNLOAD_IGNORE_PATTERNS)

    def test_engine_counts_a_native_snapshot_as_ready(self) -> None:
        with tempfile.TemporaryDirectory() as snapshot:
            for name in ("config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json"):
                open(os.path.join(snapshot, name), "w").close()
            self.assertFalse(engine._is_snapshot_ready_for_model(COHERE_V2_MODEL_ID, snapshot))
            open(os.path.join(snapshot, "model.safetensors"), "w").close()
            self.assertTrue(engine._is_snapshot_ready_for_model(COHERE_V2_MODEL_ID, snapshot))
            os.remove(os.path.join(snapshot, "tokenizer.json"))
            self.assertFalse(engine._is_snapshot_ready_for_model(COHERE_V2_MODEL_ID, snapshot))

    def test_admin_form_offers_detection_and_graphs_but_no_detector_choice(self) -> None:
        fields = storage.MODEL_SETTINGS_FIELDS["cohere_transcribe_v2"]
        self.assertIn("local_model_precision", fields)
        self.assertIn("transcription_language", fields)
        self.assertIn("cohere_language_detection", fields)
        self.assertNotIn("language_detection_model", fields)
        self.assertIn("cohere_cuda_graphs", fields)

    def test_benchmark_names_its_own_workflow(self) -> None:
        self.assertEqual(admin._benchmark_workflow(COHERE_V2_MODEL_ID), "cohere_v2_audio_batch")


class LanguageRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(current_settings, {"cohere_language_detection": True}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_auto_stays_auto_with_and_without_detection(self) -> None:
        # 2.0 identifies the language by itself: "auto" reaches the engine with the detection switch on or off.
        self.assertEqual(get_effective_transcription_language(COHERE_V2_MODEL_ID, "auto"), "auto")
        current_settings["cohere_language_detection"] = False
        self.assertEqual(get_effective_transcription_language(COHERE_V2_MODEL_ID, "auto"), "auto")
        self.assertEqual(get_effective_transcription_language(COHERE_V2_MODEL_ID, "en"), "en")

    def test_detection_applies_to_auto_only_and_follows_the_switch(self) -> None:
        self.assertTrue(language_detection_applies(COHERE_V2_MODEL_ID, "auto"))
        self.assertTrue(language_detection_applies(COHERE_V2_MODEL_ID, None))
        self.assertFalse(language_detection_applies(COHERE_V2_MODEL_ID, "de"))
        current_settings["cohere_language_detection"] = False
        self.assertFalse(language_detection_applies(COHERE_V2_MODEL_ID, "auto"))

    def test_prompt_language_maps_auto_and_unknown_codes_to_the_models_own_detection(self) -> None:
        self.assertIsNone(engine.cohere_v2_prompt_language("auto"))
        self.assertIsNone(engine.cohere_v2_prompt_language(None))
        self.assertIsNone(engine.cohere_v2_prompt_language("ru"))
        self.assertEqual(engine.cohere_v2_prompt_language("DE"), "de")


class EngineBatchTests(unittest.TestCase):
    def run_batch(self, audio, language, batch_size=16, processor=None):
        processor = processor or _FakeProcessor()
        model = _FakeModel()
        components = {"model": model, "processor": processor, "model_backend": "cohere_transcribe_v2",
                      "model_identifier": (COHERE_V2_MODEL_ID, "cpu", "", "bf16")}
        with mock.patch.dict(loaded_asr_models, {COHERE_V2_MODEL_ID: components}, clear=True):
            texts = engine.transcribe_local_asr_batch(
                audio, language=language, batch_size=batch_size, model_id=COHERE_V2_MODEL_ID
            )
        return texts, processor, model

    def test_auto_prompts_unklang_and_texts_keep_their_order(self) -> None:
        audio = [np.zeros(16000 * n, dtype=np.float32) for n in (1, 2, 3)]
        texts, processor, _ = self.run_batch(audio, "auto")
        self.assertEqual(texts, ["text-7-0", "text-7-1", "text-7-2"])
        self.assertEqual(processor.requests, [{"count": 3, "language": None, "transcript_mode": "verbatim"}])
        self.assertTrue(processor.decodes[0]["skip_special_tokens"])

    def test_an_explicit_language_is_the_prompt(self) -> None:
        _, processor, _ = self.run_batch([np.zeros(16000, dtype=np.float32)], "en")
        self.assertEqual(processor.requests[0]["language"], "en")

    def test_batches_are_split_at_the_inference_cap(self) -> None:
        audio = [np.zeros(1600, dtype=np.float32) for _ in range(20)]
        texts, processor, model = self.run_batch(audio, "de", batch_size=64)
        self.assertEqual(len(texts), 20)
        self.assertEqual([request["count"] for request in processor.requests], [16, 4])
        self.assertEqual(model.generate_calls, 2)

    def test_long_items_chunked_by_the_processor_come_back_as_one_text_each(self) -> None:
        texts, processor, _ = self.run_batch(
            [np.zeros(16000, dtype=np.float32)] * 2, "auto", processor=_FakeProcessor(chunks_per_item=3)
        )
        self.assertEqual(len(texts), 2)
        self.assertEqual(len(processor.decodes[0]["audio_chunk_index"]), 6)

    def test_a_count_mismatch_fails_instead_of_shifting_texts(self) -> None:
        processor = _FakeProcessor()
        processor.decode = lambda *args, **kwargs: ["only one"]
        with self.assertRaises(RuntimeError):
            self.run_batch([np.zeros(1600, dtype=np.float32)] * 2, "de", processor=processor)


class _NativeLidCase(unittest.TestCase):
    def setUp(self) -> None:
        settings = mock.patch.dict(
            current_settings,
            {
                "local_model": COHERE_V2_MODEL_ID,
                "local_model_cache_path": "",
                "local_gpu_device": "cpu",
                "cohere_language_detection": True,
            },
            clear=True,
        )
        settings.start()
        self.addCleanup(settings.stop)
        components = dict(lid._lid_components)
        failure = dict(lid._lid_failure)
        lid._clear_components()
        lid._lid_failure["error"] = None

        def restore() -> None:
            lid._lid_components.clear()
            lid._lid_components.update(components)
            lid._lid_failure.clear()
            lid._lid_failure.update(failure)

        self.addCleanup(restore)

    def load_asr(self, preferred: str = "en"):
        self.model = _FakeModel(preferred=preferred)
        self.processor = _FakeProcessor()
        patcher = mock.patch.dict(
            loaded_asr_models,
            {COHERE_V2_MODEL_ID: {"model": self.model, "processor": self.processor, "model_backend": "cohere_transcribe_v2",
             "model_identifier": (COHERE_V2_MODEL_ID, "cpu", "", "bf16")}},
            clear=True,
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class NativeDetectionTests(_NativeLidCase):
    def test_the_detector_is_the_asr_model(self) -> None:
        self.assertEqual(lid.configured_lid_model(), COHERE_V2_MODEL_ID)
        self.assertFalse(lid.load_lid_model())
        self.load_asr()
        self.assertTrue(lid.load_lid_model())

    def test_language_slot_logits_decide_among_the_14_languages(self) -> None:
        self.load_asr(preferred="en")
        results = lid.detect_languages([np.zeros(16000 * 3, dtype=np.float32)] * 2)

        self.assertEqual([result.language for result in results], ["en", "en"])
        self.assertEqual(set(results[0].probs), set(COHERE_LANGUAGE_CODES))
        self.assertAlmostEqual(sum(results[0].probs.values()), 1.0, places=6)
        # The forward pass saw the prompt up to the language slot: <|unklang|> itself is cut off.
        prefix = self.model.forward_prefixes[0][0]
        self.assertEqual(prefix[-1], _TOKEN_IDS["<|verbatim|>"])
        self.assertNotIn(_TOKEN_IDS["<|unklang|>"], prefix)
        self.assertEqual(self.processor.requests[0]["language"], None)

    def test_windows_are_cropped_sorted_by_length_and_results_keep_their_order(self) -> None:
        self.load_asr()
        seen: list[list[int]] = []
        de, en = COHERE_LANGUAGE_CODES.index("de"), COHERE_LANGUAGE_CODES.index("en")

        def fake_batch(windows):
            seen.append([len(window) for window in windows])
            logits = np.zeros((len(windows), len(COHERE_LANGUAGE_CODES)), dtype=np.float32)
            for row, window in enumerate(windows):
                logits[row, en if len(window) > 16000 * 5 else de] = 20.0
            return logits

        windows = [np.zeros(16000 * 25, dtype=np.float32), np.zeros(16000 * 2, dtype=np.float32), np.zeros(16000 * 10, dtype=np.float32)]
        with mock.patch.object(lid, "_run_native_batch", side_effect=fake_batch):
            results = lid.detect_languages(windows)
        self.assertEqual([result.language for result in results], ["en", "de", "en"])
        self.assertEqual(seen, [[16000 * 2, 16000 * 10, 16000 * 25]])
        cropped = lid._native_window(np.arange(16000 * 25, dtype=np.float32))
        self.assertEqual(len(cropped), int(lid.NATIVE_LID_MAX_SECONDS * 16000))
        self.assertEqual(float(cropped[0]), float(16000 * 5))

    def test_without_the_loaded_asr_model_detection_is_unavailable(self) -> None:
        with self.assertRaises(lid.LanguageDetectionUnavailable) as raised:
            lid.detect_languages([np.zeros(16000, dtype=np.float32)])
        self.assertIn("Cohere Transcribe 2.0 is not loaded", str(raised.exception))
        status = lid.lid_status()
        self.assertEqual(status["model"], COHERE_V2_MODEL_ID)
        self.assertFalse(status["loaded"])
        self.assertIn("not loaded", status["error"])

    def test_another_loaded_asr_model_is_no_detector(self) -> None:
        loaded = {"model": object(), "processor": object(), "model_backend": "whisper",
                  "model_identifier": ("openai/whisper-large-v3-turbo", "cpu", "", "fp16")}
        with mock.patch.dict(loaded_asr_models, {"openai/whisper-large-v3-turbo": loaded}, clear=True):
            with self.assertRaises(lid.LanguageDetectionUnavailable):
                lid.detect_languages([np.zeros(16000, dtype=np.float32)])
            self.assertFalse(lid.load_lid_model())

    def test_status_names_no_detector_for_other_asr_models(self) -> None:
        self.load_asr()
        for model_id in ("openai/whisper-large-v3-turbo", PARAKEET_MODEL_ID):
            current_settings["local_model"] = model_id
            self.assertEqual(lid.lid_status(), {"model": None, "loaded": False, "error": None})

    def test_status_reports_loaded_with_the_asr_model(self) -> None:
        self.load_asr()
        self.assertEqual(lid.lid_status(), {"model": COHERE_V2_MODEL_ID, "loaded": True, "error": None})

    def test_an_out_of_memory_batch_is_halved_until_the_asr_model_is_reloaded(self) -> None:
        self.load_asr()
        sizes: list[int] = []

        def fake_batch(windows):
            sizes.append(len(windows))
            if len(windows) > 4:
                raise RuntimeError("CUDA out of memory")
            return np.zeros((len(windows), len(COHERE_LANGUAGE_CODES)), dtype=np.float32)

        windows = [np.zeros(16000, dtype=np.float32)] * 10
        with mock.patch.object(lid, "_run_native_batch", side_effect=fake_batch):
            self.assertEqual(len(lid.detect_languages(windows)), 10)
        # Ten short windows start as one batch; after the failure the size is halved and batches stop growing.
        self.assertEqual(sizes, [10, 5, 2, 2, 2, 2, 2])
        self.assertEqual(lid._lid_components["batch_size"], 2)
        self.assertFalse(lid._lid_components["grow_batches"])
        # A reloaded model (a new processor) may sit on another card: the batch size starts over.
        self.load_asr()
        lid.detect_languages(windows[:1])
        self.assertEqual(lid._lid_components["batch_size"], lid.NATIVE_LID_BATCH_SIZE)
        self.assertTrue(lid._lid_components["grow_batches"])

    def test_startup_warms_the_native_detector_only_with_detection_on(self) -> None:
        self.assertTrue(server._lid_warmup_wanted())
        current_settings["cohere_language_detection"] = False
        self.assertFalse(server._lid_warmup_wanted())


class SubmitByLanguageTests(unittest.TestCase):
    """2.0 decodes detected chunks with its own detection: one job, the request's key, labels left to the caller."""

    def submit(self, model_id: str):
        import asyncio

        manager = SimpleNamespace(calls=[])

        async def submit_job(segments, token, key):
            manager.calls.append((len(segments), key[3]))
            return [f"{key[3]}:{index}" for index in range(len(segments))]

        manager.submit_job = submit_job
        key = (model_id, "cuda:0", "", "auto", "bf16")
        segments = [np.zeros(160, dtype=np.float32)] * 3
        results = asyncio.run(lid.submit_by_language(manager, segments, key, ["de", "en", "de"]))
        return manager.calls, results

    def test_2_0_sends_one_auto_job(self) -> None:
        calls, results = self.submit(COHERE_V2_MODEL_ID)
        self.assertEqual(calls, [(3, "auto")])
        self.assertEqual(results, ["auto:0", "auto:1", "auto:2"])

    def test_the_measured_switch_prompts_one_job_per_detected_language(self) -> None:
        with mock.patch.object(lid, "COHERE_V2_PROMPT_DETECTED_LANGUAGE", True):
            calls, results = self.submit(COHERE_V2_MODEL_ID)
        self.assertEqual(sorted(calls), [(1, "en"), (2, "de")])
        self.assertEqual(results, ["de:0", "en:0", "de:1"])


class Transformers5CompatibilityTests(unittest.TestCase):
    def test_snapshot_download_gets_no_resume_download(self) -> None:
        # huggingface_hub >= 1.0 rejects resume_download; 2.0 skips the repo's example audio and tests.
        with tempfile.TemporaryDirectory() as cache, mock.patch.object(engine, "snapshot_download", return_value=cache) as download:
            engine._resolve_cohere_pretrained_source(COHERE_V2_MODEL_ID, cache, None)
            engine._resolve_cohere_pretrained_source(COHERE_V2_MODEL_ID, cache, "hf_token")
        self.assertEqual(download.call_count, 2)
        for call in download.call_args_list:
            self.assertNotIn("resume_download", call.kwargs)
            self.assertIn("assets/*", call.kwargs["ignore_patterns"])
        self.assertEqual(download.call_args_list[1].kwargs["token"], "hf_token")

    def test_the_model_is_loaded_without_remote_code(self) -> None:
        kwargs = engine._build_model_kwargs("bf16", False, "cpu", torch.bfloat16, "sdpa")
        self.assertNotIn("trust_remote_code", kwargs)


class GraphBucketTests(unittest.TestCase):
    def test_pick_bucket(self):
        from backend.genesis_whisper_server_cohere_v2_graphs import pick_bucket

        self.assertEqual(pick_bucket(1, 500), (1, 10.0))
        self.assertEqual(pick_bucket(3, 1001), (4, 10.0))
        self.assertEqual(pick_bucket(3, 1002), (4, 20.0))
        # 26 s holds the 25 s superchunks of long files.
        self.assertEqual(pick_bucket(8, 2601), (8, 26.0))
        self.assertEqual(pick_bucket(8, 2602), (8, 35.0))
        self.assertEqual(pick_bucket(16, 3501), (16, 35.0))
        self.assertIsNone(pick_bucket(17, 100))
        self.assertIsNone(pick_bucket(1, 3502))

    def test_pad_inputs_keeps_rows_and_masks_padding(self):
        import torch

        from backend.genesis_whisper_server_cohere_v2_graphs import bucket_frames, pad_inputs

        inputs = {
            "input_features": torch.ones((3, 700, 128)),
            "attention_mask": torch.ones((3, 700), dtype=torch.long),
            "decoder_input_ids": torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 5]]),
        }
        padded = pad_inputs(inputs, 4, 10.0)
        self.assertEqual(tuple(padded["input_features"].shape), (4, bucket_frames(10.0), 128))
        self.assertEqual(int(padded["attention_mask"][0].sum()), 700)
        self.assertEqual(float(padded["input_features"][0, 700:].abs().sum()), 0.0)
        self.assertTrue(torch.equal(padded["decoder_input_ids"][:3], inputs["decoder_input_ids"]))
        self.assertTrue(torch.equal(padded["decoder_input_ids"][3], inputs["decoder_input_ids"][0]))

    def test_engine_uses_graphs_and_falls_back(self):
        import torch

        from backend import genesis_whisper_server_local_asr_engine as engine

        processor, model = _FakeProcessor(), _FakeModel()

        class _Graphs:
            def __init__(self, result):
                self.model, self.result, self.calls = model, result, 0

            def generate(self, inputs):
                self.calls += 1
                if isinstance(self.result, Exception):
                    raise self.result
                return self.result

        audio = [np.zeros(16000, dtype=np.float32)]
        for result in (None, RuntimeError("boom")):
            graphs = _Graphs(result)
            engine._transcribe_cohere_v2_batch(processor, model, audio, language="auto", batch_size=16, graphs=graphs)
            self.assertEqual(graphs.calls, 1)
        self.assertEqual(model.generate_calls, 2)


class CudaGraphSettingTests(unittest.TestCase):
    def test_setting_defaults_on_and_is_strict_bool(self) -> None:
        self.assertTrue(storage.DEFAULT_SETTINGS["cohere_cuda_graphs"])
        self.assertTrue(storage.normalize_settings({})["cohere_cuda_graphs"])
        self.assertTrue(storage.normalize_settings({"cohere_cuda_graphs": "no"})["cohere_cuda_graphs"])
        self.assertTrue(storage.normalize_settings({"cohere_cuda_graphs": 0})["cohere_cuda_graphs"])
        self.assertFalse(storage.normalize_settings({"cohere_cuda_graphs": False})["cohere_cuda_graphs"])
        self.assertTrue(storage.normalize_settings({"cohere_cuda_graphs": True})["cohere_cuda_graphs"])

    def test_engine_reads_the_setting(self) -> None:
        with mock.patch.dict(current_settings, {}, clear=True):
            self.assertTrue(engine._cohere_cuda_graphs_enabled())
            current_settings["cohere_cuda_graphs"] = False
            self.assertFalse(engine._cohere_cuda_graphs_enabled())

    def test_a_models_own_override_wins_over_the_setting(self) -> None:
        with mock.patch.dict(current_settings, {"cohere_cuda_graphs": False}, clear=True):
            self.assertTrue(engine._cohere_cuda_graphs_enabled(True))
            current_settings["cohere_cuda_graphs"] = True
            self.assertFalse(engine._cohere_cuda_graphs_enabled(False))


class EngineGraphInstallTests(unittest.TestCase):
    """The engine's glue around the 2.0 graphs; the graphs themselves are faked (no CUDA here)."""

    def setUp(self) -> None:
        slots = mock.patch.dict(loaded_asr_models, {}, clear=True)
        slots.start()
        self.addCleanup(slots.stop)
        settings = mock.patch.dict(current_settings, {"cohere_cuda_graphs": True}, clear=True)
        settings.start()
        self.addCleanup(settings.stop)
        self.cuda_device = mock.patch.object(
            engine, "_get_model_device_and_dtype", return_value=(torch.device("cuda", 0), torch.bfloat16)
        )

    def test_cpu_model_gets_no_graphs(self) -> None:
        with mock.patch.object(engine, "install_cohere_v2_graphs") as install:
            handle = engine._install_cohere_v2_graphs(_FakeModel(), _FakeProcessor())
        install.assert_not_called()
        self.assertIsNone(handle)
        self.assertIsNone(engine.get_cohere_v2_graph_stats())

    def test_disabled_setting_installs_nothing(self) -> None:
        current_settings["cohere_cuda_graphs"] = False
        with self.cuda_device, mock.patch.object(engine, "install_cohere_v2_graphs") as install:
            handle = engine._install_cohere_v2_graphs(_FakeModel(), _FakeProcessor())
        install.assert_not_called()
        self.assertIsNone(handle)

    def test_a_models_own_switch_decides_over_the_setting(self) -> None:
        current_settings["cohere_cuda_graphs"] = True
        with self.cuda_device, mock.patch.object(engine, "install_cohere_v2_graphs") as install:
            self.assertIsNone(engine._install_cohere_v2_graphs(_FakeModel(), _FakeProcessor(), False))
        install.assert_not_called()

    def test_successful_install_keeps_the_handle_and_reports_its_stats(self) -> None:
        model, processor = _FakeModel(), _FakeProcessor()
        handle = SimpleNamespace(model=model, stats={"graphs": 12, "graph_memory_mb": 1200.0, "replays": 0})
        with self.cuda_device, mock.patch.object(engine, "install_cohere_v2_graphs", return_value=handle) as install:
            installed = engine._install_cohere_v2_graphs(model, processor)
        install.assert_called_once_with(model, processor, mock.ANY)
        self.assertIs(installed, handle)
        loaded_asr_models[COHERE_V2_MODEL_ID] = {"model": model, "cohere_graphs": installed}
        self.assertEqual(engine.get_cohere_v2_graph_stats(COHERE_V2_MODEL_ID), handle.stats)
        self.assertEqual(engine.get_cohere_v2_graph_stats(), handle.stats)

    def test_failed_install_leaves_eager_generate(self) -> None:
        with self.cuda_device, mock.patch.object(
            engine, "install_cohere_v2_graphs", return_value=None
        ), mock.patch.object(engine.torch.cuda, "empty_cache") as empty_cache:
            handle = engine._install_cohere_v2_graphs(_FakeModel(), _FakeProcessor())
        self.assertIsNone(handle)
        empty_cache.assert_called_once()

    def test_cleanup_uninstalls_graphs_before_emptying_the_cache(self) -> None:
        # Their private graph pools stay reserved when empty_cache runs while the graphs still exist.
        events: list[str] = []
        graphs = SimpleNamespace(stats={})
        loaded_asr_models[COHERE_V2_MODEL_ID] = {"model": object(), "processor": object(), "cohere_graphs": graphs}
        with mock.patch.object(
            engine, "uninstall_cohere_v2_graphs", side_effect=lambda handle: events.append(("uninstall", handle))
        ), mock.patch.object(engine.torch.cuda, "is_available", return_value=True), mock.patch.object(
            engine.torch.cuda, "synchronize"
        ), mock.patch.object(
            engine.torch.cuda, "empty_cache", side_effect=lambda: events.append("empty_cache")
        ), mock.patch.object(engine, "DYNAMO_AVAILABLE", False):
            self.assertTrue(engine._unload_slot(COHERE_V2_MODEL_ID))
        self.assertEqual(events, [("uninstall", graphs), "empty_cache"])
        self.assertNotIn(COHERE_V2_MODEL_ID, loaded_asr_models)

    def test_unloading_one_model_leaves_the_other_and_its_graphs_alone(self) -> None:
        # Two resident models: unloading the compiled Whisper frees its torch.compile cache (dynamo.reset) but leaves
        # Cohere's own CUDA graphs alone; Cohere is not compiled, so the reset does not touch it.
        cohere_graphs = SimpleNamespace(stats={"graphs": 3})
        whisper = {"model": object(), "processor": object(), "model_backend": "whisper", "cohere_graphs": None,
                   "compiled": True}
        loaded_asr_models[COHERE_V2_MODEL_ID] = {"model": object(), "processor": object(), "cohere_graphs": cohere_graphs}
        loaded_asr_models["openai/whisper-large-v3-turbo"] = whisper
        dynamo = mock.Mock()
        with mock.patch.object(engine, "uninstall_cohere_v2_graphs") as uninstall, mock.patch.object(
            engine.torch.cuda, "is_available", return_value=False
        ), mock.patch.object(engine, "DYNAMO_AVAILABLE", True), mock.patch.object(engine, "dynamo", dynamo, create=True):
            self.assertTrue(engine.unload_local_asr_model("openai/whisper-large-v3-turbo"))
            uninstall.assert_not_called()
            dynamo.reset.assert_called_once()
            self.assertIs(loaded_asr_models[COHERE_V2_MODEL_ID]["cohere_graphs"], cohere_graphs)
            # The last resident model goes: the cache is reset as before.
            self.assertTrue(engine.unload_local_asr_model(COHERE_V2_MODEL_ID))
            uninstall.assert_called_once_with(cohere_graphs)
            self.assertEqual(dynamo.reset.call_count, 2)
        self.assertEqual(loaded_asr_models, {})

    def test_unloading_an_uncompiled_model_keeps_a_compiled_one(self) -> None:
        loaded_asr_models[COHERE_V2_MODEL_ID] = {"model": object(), "processor": object(), "cohere_graphs": None}
        loaded_asr_models["openai/whisper-large-v3-turbo"] = {"model": object(), "compiled": True}
        loaded_asr_models["openai/whisper-large-v3"] = {"model": object(), "compiled": True}
        dynamo = mock.Mock()
        with mock.patch.object(engine.torch.cuda, "is_available", return_value=False), mock.patch.object(
            engine, "DYNAMO_AVAILABLE", True
        ), mock.patch.object(engine, "dynamo", dynamo, create=True), contextlib.redirect_stderr(io.StringIO()):
            # Cohere is not compiled and others stay: no reset.
            self.assertTrue(engine.unload_local_asr_model(COHERE_V2_MODEL_ID))
            dynamo.reset.assert_not_called()
            # A compiled model while another compiled one stays: a reset would drop that one's graphs too.
            self.assertTrue(engine.unload_local_asr_model("openai/whisper-large-v3"))
            dynamo.reset.assert_not_called()
            # The last compiled model goes: its cache is freed.
            self.assertTrue(engine.unload_local_asr_model("openai/whisper-large-v3-turbo"))
            dynamo.reset.assert_called_once()


class LegacyModelLoadTests(unittest.TestCase):
    def test_a_load_of_the_removed_id_is_a_load_of_2_0(self) -> None:
        # Without the guard the unknown id would be loaded as a Whisper checkpoint.
        loaded = {"model": object(), "processor": object(), "model_backend": "cohere_transcribe_v2",
                  "model_identifier": (COHERE_V2_MODEL_ID, "cpu", "", "bf16")}
        stderr = io.StringIO()
        with mock.patch.dict(loaded_asr_models, {COHERE_V2_MODEL_ID: loaded}, clear=True), mock.patch.dict(
            current_settings, {"local_model": COHERE_V2_MODEL_ID}, clear=True
        ), mock.patch.object(
            engine, "_unload_slot", side_effect=AssertionError("must count as already loaded")
        ), contextlib.redirect_stderr(stderr):
            self.assertTrue(engine.load_local_asr_model(LEGACY_COHERE_MODEL_ID, "cpu", "", "bf16"))
        self.assertIn(LEGACY_COHERE_MODEL_ID, stderr.getvalue())
        self.assertIn(COHERE_V2_MODEL_ID, stderr.getvalue())


class LoadDefenceTests(unittest.TestCase):
    """The lowest load function refuses a model the admin did not configure (loaded_models)."""

    def test_an_unconfigured_model_is_never_loaded_by_a_public_path(self) -> None:
        settings = {"local_model": COHERE_V2_MODEL_ID, "loaded_models": [{"id": COHERE_V2_MODEL_ID}]}
        with mock.patch.dict(current_settings, settings, clear=True), mock.patch.dict(
            loaded_asr_models, {}, clear=True
        ), mock.patch.object(engine, "_unload_slot", side_effect=AssertionError("nothing may be touched")), mock.patch.object(
            engine, "_prepare_model_loading_options", side_effect=AssertionError("nothing may be loaded")
        ), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(engine.ModelNotConfiguredError):
                engine.load_local_asr_model("openai/whisper-large-v3-turbo", "cpu", "", "fp16")
        self.assertEqual(loaded_asr_models, {})

    def test_an_admin_load_of_a_model_about_to_be_served_passes_the_check(self) -> None:
        settings = {"local_model": COHERE_V2_MODEL_ID, "loaded_models": [{"id": COHERE_V2_MODEL_ID}]}
        with mock.patch.dict(current_settings, settings, clear=True), mock.patch.dict(
            loaded_asr_models, {}, clear=True
        ), mock.patch.object(
            engine, "_prepare_model_loading_options", side_effect=RuntimeError("reached the loader")
        ), contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(engine.load_local_asr_model("openai/whisper-large-v3-turbo", "cpu", "", "fp16", admin=True))
            self.assertIn("reached the loader", engine.get_last_local_asr_load_error("openai/whisper-large-v3-turbo"))

    def test_loading_a_second_model_keeps_the_first_resident(self) -> None:
        first = {"model": object(), "processor": object(), "model_backend": "cohere_transcribe_v2",
                 "model_identifier": (COHERE_V2_MODEL_ID, "cpu", "", "bf16"), "cohere_graphs": None}
        settings = {
            "local_model": COHERE_V2_MODEL_ID,
            "loaded_models": [{"id": COHERE_V2_MODEL_ID}, {"id": "openai/whisper-tiny"}],
        }
        fake_model = mock.MagicMock()
        fake_model.parameters.return_value = iter([torch.zeros(1)])
        with mock.patch.dict(current_settings, settings, clear=True), mock.patch.dict(
            loaded_asr_models, {COHERE_V2_MODEL_ID: first}, clear=True
        ), mock.patch.object(engine, "WhisperProcessor") as processor_cls, mock.patch.object(
            engine, "WhisperForConditionalGeneration"
        ) as model_cls, mock.patch.object(engine, "_get_model_device_and_dtype", return_value=(torch.device("cpu"), torch.float32)), contextlib.redirect_stderr(io.StringIO()):
            model_cls.from_pretrained.return_value = fake_model
            self.assertTrue(engine.load_local_asr_model("openai/whisper-tiny", "cpu", "", "fp32"))
            self.assertIs(loaded_asr_models[COHERE_V2_MODEL_ID], first)
            self.assertIs(loaded_asr_models["openai/whisper-tiny"]["model"], fake_model)
            self.assertEqual(
                loaded_asr_models["openai/whisper-tiny"]["model_identifier"], ("openai/whisper-tiny", "cpu", "", "fp32")
            )
            processor_cls.from_pretrained.assert_called_once()


if __name__ == "__main__":
    unittest.main()
