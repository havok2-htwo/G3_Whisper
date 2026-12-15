"""Settings presets: built-in GPU tiers, card matching for the two-GPU tier, saved presets and the admin routes.

Runs without a GPU: the detected cards are faked, and the presets file lives in a temporary directory so a test
never writes into the real logs/ directory.
"""
import json
import os
import tempfile
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import genesis_whisper_server_admin as admin
from backend import genesis_whisper_server_presets as presets
from backend import genesis_whisper_server_storage as storage
from backend.genesis_whisper_server_globals import COHERE_V2_MODEL_ID, LEGACY_COHERE_MODEL_ID

TIER_NAMES = ["32GB VRAM", "24GB VRAM", "24+8 VRAM"]
PARAKEET_TIER = "Parakeet 8GB VRAM"
ALL_BUILTIN_NAMES = TIER_NAMES + [PARAKEET_TIER]


class ParakeetTierTests(unittest.TestCase):
    def test_parakeet_tier_is_single_card_and_bounded_for_the_scheduler(self) -> None:
        values = presets.BUILTIN_PRESETS[PARAKEET_TIER]["values"]
        self.assertEqual(values["local_model"], "istupakov/parakeet-tdt-0.6b-v3-onnx")
        self.assertIsNone(presets.BUILTIN_PRESETS[PARAKEET_TIER]["target_vram_gb"])
        # Parakeet ignores the precision; a Whisper model selected afterwards inherits this one.
        self.assertEqual(values["local_model_precision"], "fp16")
        self.assertNotIn("local_gpu_device", values)
        self.assertLessEqual(values["batch_max_segments"], 4)
        self.assertEqual(values["batch_max_audio_seconds"], 100.0)
        self.assertEqual(values["redimnet_max_batch_size"], 2)
        self.assertIn("local_model", presets.PRESET_KEYS)


class _PresetTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="genesis-whisper-presets-tests-")
        self.presets_file = os.path.join(self.temp_dir.name, "genesis_whisper_presets.json")
        self.patches = [
            mock.patch.object(presets, "PRESETS_FILE", self.presets_file),
            # Never touch the real settings file either, even if a route under test would save settings.
            mock.patch.object(storage, "LOGS_DIR", self.temp_dir.name),
            mock.patch.object(storage, "SETTINGS_FILE", os.path.join(self.temp_dir.name, "settings.json")),
            mock.patch.object(storage, "SETTINGS_SEED_FILE", os.path.join(self.temp_dir.name, "settings.seed.json")),
        ]
        for patcher in self.patches:
            patcher.start()
        self.cards()

    def tearDown(self) -> None:
        for patcher in reversed(self.patches):
            patcher.stop()
        self.temp_dir.cleanup()

    def cards(self, *cards_mib: int) -> None:
        patcher = mock.patch.object(presets, "_cuda_cards_mib", return_value=list(cards_mib))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tier(self, name: str) -> dict:
        return next(preset for preset in presets.resolve_presets() if preset["name"] == name)


class BuiltinPresetTests(_PresetTestCase):
    def test_builtin_tiers_come_first_in_tier_order(self) -> None:
        self.cards(32607)
        names = [preset["name"] for preset in presets.resolve_presets()]
        self.assertEqual(names[: len(TIER_NAMES)], TIER_NAMES)

    def test_whisper_has_no_8_plus_24_tier(self) -> None:
        self.assertNotIn("8+24 VRAM", presets.BUILTIN_PRESETS)

    def test_builtin_values_are_valid_settings(self) -> None:
        for name in TIER_NAMES:
            with self.subTest(name=name):
                values = presets.BUILTIN_PRESETS[name]["values"]
                self.assertLessEqual(set(values), set(presets.PRESET_KEYS))
                normalized = storage.normalize_settings(values)
                self.assertEqual(
                    {key: normalized[key] for key in values}, values, "a built-in value would be clamped or rejected"
                )

    def test_tier_values(self) -> None:
        # bf16 is the measured precision of Cohere Transcribe 2.0 (faster than fp16, same text). The other values
        # were chosen for its predecessor and are kept: 400 s batches reach the 16-segment cap, ReDimNet batch 4
        # keeps the diarization peak lower on the 24 GB cards.
        common = {
            "local_model_precision": "bf16",
            "cohere_cuda_graphs": True,
            "batch_max_segments": 16,
            "batch_max_audio_seconds": 400.0,
            "cuda_memory_trim_after_batch": True,
        }
        expected = {"32GB VRAM": 8, "24GB VRAM": 4, "24+8 VRAM": 4}
        for name, redimnet_batch in expected.items():
            with self.subTest(name=name):
                self.assertEqual(
                    presets.BUILTIN_PRESETS[name]["values"], {**common, "redimnet_max_batch_size": redimnet_batch}
                )

    def test_tiers_leave_the_model_choice_alone(self) -> None:
        for name in TIER_NAMES:
            with self.subTest(name=name):
                values = presets.BUILTIN_PRESETS[name]["values"]
                self.assertNotIn("local_model", values)
                self.assertNotIn("local_gpu_device", values)

    def test_tier_descriptions_state_only_vram_measured_with_cohere_2_0(self) -> None:
        # Measured with 2.0 is the RTX 5090 only (2026-12-15); the 24 GB cards must say so instead of carrying
        # the numbers of the removed 03-2026.
        expected = {
            "32GB VRAM": ("Cohere Transcribe 2.0", "7.4 GB idle", "12.9 GB peak", "RTX 5090"),
            "24GB VRAM": ("RTX 4090", "RTX 3090", "not measured with Cohere Transcribe 2.0 yet"),
            "24+8 VRAM": ("RTX 3090", "not measured with Cohere Transcribe 2.0 on the RTX 3090 yet"),
        }
        for name, fragments in expected.items():
            with self.subTest(name=name):
                description = presets.BUILTIN_PRESETS[name]["description"]
                for fragment in fragments:
                    self.assertIn(fragment, description)
                self.assertNotIn("fp16", description)
                for stale in ("6.3 GB", "9.7 GB", "8.3 GB", "6.6 GB", "9.9 GB", "20.7 GB"):
                    self.assertNotIn(stale, description)
        for name in ("24GB VRAM", "24+8 VRAM"):
            self.assertNotRegex(presets.BUILTIN_PRESETS[name]["description"], r"\d GB (idle|peak)")

    def test_gpu_tiers_belong_to_cohere_2_0_and_it_starts_on_the_24gb_tier(self) -> None:
        for name in TIER_NAMES:
            self.assertEqual(presets.BUILTIN_PRESET_MODELS[name], COHERE_V2_MODEL_ID)
        self.assertEqual(presets.MODEL_START_PRESETS[COHERE_V2_MODEL_ID], "24GB VRAM")
        self.assertNotIn(LEGACY_COHERE_MODEL_ID, presets.MODEL_START_PRESETS)

    def test_two_card_tier_no_longer_describes_an_external_diarization_service(self) -> None:
        description = presets.BUILTIN_PRESETS["24+8 VRAM"]["description"]
        self.assertNotIn("DIA", description)
        self.assertIn("diarization runs in this process", description)
        self.assertEqual(presets.BUILTIN_PRESETS["24+8 VRAM"]["target_vram_gb"], 24)

    def test_redimnet_max_batch_is_a_preset_key(self) -> None:
        self.assertIn("redimnet_max_batch_size", presets.PRESET_KEYS)
        saved = presets.save_user_preset("small", {"redimnet_max_batch_size": 3})
        self.assertEqual(saved["values"], {"redimnet_max_batch_size": 2})

    def test_preset_keys_hold_no_secrets_or_paths(self) -> None:
        for key in ("huggingface_token", "dia_api_key", "dia_server_base_url", "local_model_cache_path"):
            self.assertNotIn(key, presets.PRESET_KEYS)
        self.assertLessEqual(set(presets.PRESET_KEYS), set(storage.DEFAULT_SETTINGS))

    def test_two_gpu_tier_picks_the_24gb_card_wherever_it_sits(self) -> None:
        for cards, expected in (((24576, 8192), "cuda:0"), ((8192, 24576), "cuda:1"), ((7982, 24268), "cuda:1")):
            with self.subTest(cards=cards):
                self.cards(*cards)
                tier = self.tier("24+8 VRAM")
                self.assertEqual(tier["values"]["local_gpu_device"], expected)
                self.assertIsNone(tier["note"])

    def test_two_gpu_tier_without_a_matching_card_leaves_the_gpu_alone(self) -> None:
        self.cards(32607)
        tier = self.tier("24+8 VRAM")
        self.assertNotIn("local_gpu_device", tier["values"])
        self.assertIn("No 24 GB card", tier["note"])

    def test_two_gpu_tier_without_any_card_explains_it(self) -> None:
        tier = self.tier("24+8 VRAM")
        self.assertNotIn("local_gpu_device", tier["values"])
        self.assertIn("cards: none", tier["note"])

    def test_single_card_tiers_never_set_the_gpu(self) -> None:
        self.cards(24576, 8192)
        for preset in presets.resolve_presets():
            if preset["name"] in ("32GB VRAM", "24GB VRAM"):
                self.assertNotIn("local_gpu_device", preset["values"])
                self.assertIsNone(preset["note"])

    def test_resolving_does_not_mutate_the_builtin_values(self) -> None:
        self.cards(24576)
        presets.resolve_presets()
        self.assertNotIn("local_gpu_device", presets.BUILTIN_PRESETS["24+8 VRAM"]["values"])


class UserPresetTests(_PresetTestCase):
    def test_saved_preset_keeps_only_preset_keys_normalised(self) -> None:
        saved = presets.save_user_preset(
            "  my   tier ",
            {
                "batch_max_segments": 0,
                "scheduler_long_job_min_chunks": "7",
                "batch_wait_time_ms": 250,
                "huggingface_token": "hf_secret",
                "dia_api_key": "dia_secret",
                "local_model_cache_path": "D:\\models",
                "nonsense": 1,
                "local_model_precision": "BF16",
            },
        )
        self.assertEqual(saved["name"], "my tier")
        self.assertEqual(
            saved["values"],
            {"batch_max_segments": 1, "scheduler_long_job_min_chunks": 7, "local_model_precision": "bf16"},
        )
        listed = [preset for preset in presets.resolve_presets() if not preset["built_in"]]
        self.assertEqual([(preset["name"], preset["values"]) for preset in listed], [("my tier", saved["values"])])
        with open(self.presets_file, "r", encoding="utf-8") as file_obj:
            stored = file_obj.read()
        self.assertNotIn("hf_secret", stored)
        self.assertNotIn("dia_secret", stored)
        self.assertNotIn("models", stored)

    def test_a_saved_preset_with_the_removed_batch_wait_loads_without_it(self) -> None:
        with open(self.presets_file, "w", encoding="utf-8") as file_obj:
            json.dump(
                {
                    "old": {
                        "name": "old",
                        "values": {"batch_wait_time_ms": 150, "batch_max_segments": 5},
                        "created_at": "2026-10-01T10:00:00",
                    },
                    "only wait": {"name": "only wait", "values": {"batch_wait_time_ms": 150}, "created_at": None},
                },
                file_obj,
            )

        listed = {preset["name"]: preset for preset in presets.resolve_presets() if not preset["built_in"]}

        # Counter-check: the rest of the preset is still there, so the file was read and not skipped.
        self.assertEqual(listed["old"]["values"], {"batch_max_segments": 5})
        self.assertEqual(listed["only wait"]["values"], {})
        self.assertNotIn("batch_wait_time_ms", presets.PRESET_KEYS)

        # The next write of the file leaves the key out.
        presets.save_user_preset("new", {"batch_max_segments": 4})
        with open(self.presets_file, "r", encoding="utf-8") as file_obj:
            stored = json.load(file_obj)
        self.assertEqual(stored["old"]["values"], {"batch_max_segments": 5})
        self.assertNotIn("batch_wait_time_ms", json.dumps(stored))
        with self.assertRaisesRegex(ValueError, "no settings"):
            presets.save_user_preset("wait", {"batch_wait_time_ms": 150})

    def test_resaving_keeps_created_at_and_sorts_by_name(self) -> None:
        first = presets.save_user_preset("beta", {"batch_max_segments": 8})
        presets.save_user_preset("Alpha", {"batch_max_segments": 4})
        again = presets.save_user_preset("beta", {"batch_max_segments": 12})
        self.assertEqual(again["created_at"], first["created_at"])
        user = [preset["name"] for preset in presets.resolve_presets() if not preset["built_in"]]
        self.assertEqual(user, ["Alpha", "beta"])
        self.assertEqual(self.tier("beta")["values"], {"batch_max_segments": 12})

    def test_builtin_names_are_protected(self) -> None:
        with self.assertRaises(ValueError):
            presets.save_user_preset("32GB VRAM", {"batch_max_segments": 8})
        with self.assertRaises(ValueError):
            presets.delete_user_preset("24GB VRAM")

    def test_delete_saved_preset(self) -> None:
        presets.save_user_preset("tmp", {"batch_max_segments": 8})
        self.assertTrue(presets.delete_user_preset("tmp"))
        self.assertFalse(presets.delete_user_preset("tmp"))
        self.assertTrue(all(preset["built_in"] for preset in presets.resolve_presets()))

    def test_empty_or_long_names_and_empty_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            presets.save_user_preset("   ", {"batch_max_segments": 8})
        with self.assertRaises(ValueError):
            presets.save_user_preset("x" * 65, {"batch_max_segments": 8})
        with self.assertRaises(ValueError):
            presets.save_user_preset("only unknown keys", {"nonsense": 1})

    def test_corrupt_presets_file_lists_only_builtins(self) -> None:
        with open(self.presets_file, "w", encoding="utf-8") as file_obj:
            file_obj.write("{not json")
        self.assertEqual([preset["name"] for preset in presets.resolve_presets()], ALL_BUILTIN_NAMES)

    def test_file_entry_under_a_builtin_name_is_ignored(self) -> None:
        with open(self.presets_file, "w", encoding="utf-8") as file_obj:
            file_obj.write('{"24GB VRAM": {"values": {"batch_max_segments": 2}}}')
        self.assertEqual([preset["name"] for preset in presets.resolve_presets()], ALL_BUILTIN_NAMES)
        self.assertEqual(self.tier("24GB VRAM")["values"], presets.BUILTIN_PRESETS["24GB VRAM"]["values"])


class FirstStartPresetTests(_PresetTestCase):
    def test_first_start_preset_is_the_single_card_24gb_tier(self) -> None:
        self.assertEqual(presets.FIRST_START_PRESET, "24GB VRAM")
        self.assertIsNone(presets.BUILTIN_PRESETS[presets.FIRST_START_PRESET]["target_vram_gb"])

    def test_first_start_applies_the_24gb_tier_and_saves_it(self) -> None:
        self.assertFalse(os.path.exists(storage.SETTINGS_FILE))
        settings, applied = presets.load_settings_or_first_start_preset()
        self.assertTrue(applied)
        for key, value in presets.BUILTIN_PRESETS["24GB VRAM"]["values"].items():
            self.assertEqual(settings[key], value, key)
        self.assertEqual((settings["local_model"], settings["local_model_precision"]), (COHERE_V2_MODEL_ID, "bf16"))
        self.assertNotIn("language_detection_model", settings)
        self.assertEqual(settings["local_gpu_device"], "auto")
        self.assertEqual(settings["local_model_cache_path"], storage.DEFAULT_SETTINGS["local_model_cache_path"])
        self.assertTrue(os.path.exists(storage.SETTINGS_FILE))
        self.assertEqual(storage.load_settings(), settings)

    def test_a_seed_that_names_the_removed_model_starts_on_2_0(self) -> None:
        with open(storage.SETTINGS_SEED_FILE, "w", encoding="utf-8") as file_obj:
            json.dump({"local_model": LEGACY_COHERE_MODEL_ID, "language_detection_model": "openai/whisper-small"}, file_obj)
        settings, applied = presets.load_settings_or_first_start_preset()
        self.assertTrue(applied)
        self.assertEqual(settings["local_model"], COHERE_V2_MODEL_ID)
        self.assertNotIn("language_detection_model", settings)
        self.assertEqual(storage.load_settings(), settings)

    def test_first_start_keeps_the_seeded_cache_path(self) -> None:
        # docker/entrypoint.sh seeds the model cache volume; the tier still applies.
        with open(storage.SETTINGS_SEED_FILE, "w", encoding="utf-8") as file_obj:
            file_obj.write('{"local_model_cache_path": "/app/models", "unknown_key": 1}')
        settings, applied = presets.load_settings_or_first_start_preset()
        self.assertTrue(applied)
        self.assertEqual(settings["local_model_cache_path"], "/app/models")
        self.assertEqual(settings["redimnet_max_batch_size"], 4)
        self.assertEqual(settings["batch_max_audio_seconds"], 400.0)
        self.assertNotIn("unknown_key", settings)

    def test_corrupt_seed_file_still_applies_the_tier(self) -> None:
        with open(storage.SETTINGS_SEED_FILE, "w", encoding="utf-8") as file_obj:
            file_obj.write("{broken")
        settings, applied = presets.load_settings_or_first_start_preset()
        self.assertTrue(applied)
        self.assertEqual(settings["redimnet_max_batch_size"], 4)

    def test_undecodable_seed_file_still_applies_the_tier(self) -> None:
        with open(storage.SETTINGS_SEED_FILE, "wb") as file_obj:
            file_obj.write(b"\xff\xfe\x00garbage")
        settings, applied = presets.load_settings_or_first_start_preset()
        self.assertTrue(applied)
        self.assertEqual(settings["redimnet_max_batch_size"], 4)
        self.assertEqual(settings["local_model_cache_path"], storage.DEFAULT_SETTINGS["local_model_cache_path"])

    def test_saved_settings_are_kept_on_later_starts(self) -> None:
        storage.save_settings({**storage.DEFAULT_SETTINGS, "batch_max_audio_seconds": 100.0, "redimnet_max_batch_size": 8})
        with open(storage.SETTINGS_SEED_FILE, "w", encoding="utf-8") as file_obj:
            file_obj.write('{"local_model_cache_path": "/app/models"}')
        settings, applied = presets.load_settings_or_first_start_preset()
        self.assertFalse(applied)
        self.assertEqual((settings["batch_max_audio_seconds"], settings["redimnet_max_batch_size"]), (100.0, 8))
        self.assertEqual(settings["local_model_cache_path"], storage.DEFAULT_SETTINGS["local_model_cache_path"])


class AdminPresetRouteTests(_PresetTestCase):
    def setUp(self) -> None:
        super().setUp()
        list_patch = mock.patch.object(admin, "list_model_statuses", return_value=[])
        list_patch.start()
        self.addCleanup(list_patch.stop)
        self.app = admin.create_admin_api(FastAPI())
        self.app.dependency_overrides[admin.require_admin] = lambda: {"username": "admin"}
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.app.dependency_overrides.clear()
        super().tearDown()

    def test_admin_preset_routes(self) -> None:
        self.cards(32607)
        listed = self.client.get("/api/admin/settings/presets").json()["presets"]
        self.assertEqual([preset["name"] for preset in listed], ALL_BUILTIN_NAMES)

        response = self.client.put(
            "/api/admin/settings/presets/lab",
            json={"values": {"batch_max_segments": 8, "local_gpu_device": "cuda:1", "huggingface_token": "hf_x"}},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["preset"]["values"], {"batch_max_segments": 8, "local_gpu_device": "cuda:1"})

        self.assertEqual(
            self.client.put("/api/admin/settings/presets/32GB VRAM", json={"values": {"batch_max_segments": 8}}).status_code,
            400,
        )
        self.assertEqual(self.client.delete("/api/admin/settings/presets/24GB VRAM").status_code, 400)
        self.assertEqual(self.client.delete("/api/admin/settings/presets/lab").status_code, 200)
        self.assertEqual(self.client.delete("/api/admin/settings/presets/lab").status_code, 404)

    def test_preset_routes_require_admin(self) -> None:
        self.app.dependency_overrides.clear()
        self.assertIn(self.client.get("/api/admin/settings/presets").status_code, (401, 403))
        self.assertIn(
            self.client.put("/api/admin/settings/presets/x", json={"values": {"batch_max_segments": 8}}).status_code,
            (401, 403),
        )
        self.assertFalse(os.path.exists(self.presets_file))


if __name__ == "__main__":
    unittest.main()
