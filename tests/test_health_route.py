"""GET /health on the real G3_WHISPER app: JSON before the catch-all route, public, always 200, nothing secret."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend import genesis_whisper_server as server
from backend import genesis_whisper_server_auth as auth
from backend import genesis_whisper_server_local_asr_engine as engine
from backend.genesis_whisper_server_globals import current_settings, loaded_asr_models

DEFAULT = "openai/whisper-large-v3-turbo"
LOADING = "openai/whisper-tiny"
FAILED = "istupakov/parakeet-tdt-0.6b-v3-onnx"


class HealthRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory(prefix="g3-whisper-health-")
        self.addCleanup(temp_dir.cleanup)
        self.store = auth.AuthStore(Path(temp_dir.name))
        self.addCleanup(self.store.flush)
        for patch in (
            mock.patch.object(auth, "_auth_store", self.store),
            mock.patch.dict(current_settings, {
                "local_model": DEFAULT, "loaded_models": [{"id": LOADING}, {"id": DEFAULT}, {"id": FAILED}],
                "local_model_cache_path": "/secret/cache", "huggingface_token": "hf_secret",
            }),
            mock.patch.dict(loaded_asr_models, {DEFAULT: {"model": object()}}, clear=True),
            mock.patch.object(engine, "_LOADING_MODELS", {LOADING}),
            mock.patch.dict(engine.LOCAL_ASR_LOAD_ERRORS, {FAILED: "no file /secret/cache/x"}, clear=True),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = TestClient(server.app)  # no lifespan: no model load

    def test_json_with_the_state_of_every_served_model(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "ok": True, "service": "G3_WHISPER", "default_model": DEFAULT,
            "served_models": [DEFAULT, LOADING, FAILED], "loaded_models": [DEFAULT],
            "model_states": {DEFAULT: "resident", LOADING: "loading", FAILED: "failed"},
        })
        self.assertNotIn("secret", response.text)

    def test_stays_200_without_any_model(self) -> None:
        loaded_asr_models.clear()
        response = self.client.get("/health")
        self.assertEqual((response.status_code, response.json()["loaded_models"]), (200, []))
        self.assertEqual(response.json()["model_states"][DEFAULT], "not_loaded")

    def test_public_also_with_a_wrong_key(self) -> None:
        self.store.create_api_key("client")
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"X-API-Key": "wrong"}):
            self.assertEqual(self.client.get("/health", headers=headers).status_code, 200)


if __name__ == "__main__":
    unittest.main()
