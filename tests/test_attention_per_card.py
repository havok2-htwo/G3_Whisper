"""FlashAttention 2 only on cards that can run it (Ampere+, like bf16).

On Optimus the second card (RTX 2070 SUPER, Turing) failed every Whisper request with
"FlashAttention only supports Ampere GPUs or newer" because flash_attn is installed for the 3090.
"""
import sys
import types
import unittest
from unittest import mock

from backend import genesis_whisper_server_local_asr_engine as engine


class AttentionPerCardTests(unittest.TestCase):
    def _prepare(self, supports_ampere: bool):
        fake_flash = types.ModuleType("flash_attn")
        with mock.patch.object(engine.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(engine, "_device_supports_bf16", return_value=supports_ampere), \
                mock.patch.dict(sys.modules, {"flash_attn": fake_flash}):
            return engine._prepare_model_loading_options("cuda:1", "fp16")

    def test_pre_ampere_card_uses_sdpa_even_with_flash_attn_installed(self):
        use_gpu, device, _dtype, attn = self._prepare(supports_ampere=False)
        self.assertTrue(use_gpu)
        self.assertEqual(device, "cuda:1")
        self.assertEqual(attn, "sdpa")

    def test_ampere_card_keeps_flash_attention(self):
        _use_gpu, _device, _dtype, attn = self._prepare(supports_ampere=True)
        self.assertEqual(attn, "flash_attention_2")


class CompileAndCurrentDeviceTests(unittest.TestCase):
    def test_no_torch_compile_on_a_pre_ampere_card(self):
        model = object()
        with mock.patch.object(engine, "_device_supports_bf16", return_value=False), \
                mock.patch.object(engine.torch, "compile", side_effect=AssertionError("must not compile")):
            self.assertIs(engine._maybe_compile_whisper_model(model, True, "cuda:1"), model)

    def test_ampere_card_still_compiles(self):
        model, compiled = object(), object()
        with mock.patch.object(engine, "_device_supports_bf16", return_value=True), \
                mock.patch.object(engine.torch, "compile", return_value=compiled):
            self.assertIs(engine._maybe_compile_whisper_model(model, True, "cuda:0"), compiled)

    def test_whisper_batch_runs_with_the_models_card_current(self):
        seen = []

        class FakeDeviceCtx:
            def __init__(self, device):
                self.device = device

            def __enter__(self):
                seen.append(("enter", str(self.device)))

            def __exit__(self, *exc):
                seen.append(("exit", str(self.device)))
                return False

        def fake_whisper(*_args, **_kwargs):
            seen.append(("run", None))
            return ["text"]

        slot = {"model": object(), "processor": object(), "model_backend": "whisper"}
        with mock.patch.dict(engine.loaded_asr_models, {"openai/whisper-large-v3-turbo": slot}, clear=True), \
                mock.patch.object(engine, "_get_model_device_and_dtype", return_value=(engine.torch.device("cuda:1"), engine.torch.float16)), \
                mock.patch.object(engine.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(engine.torch.cuda, "device", FakeDeviceCtx), \
                mock.patch.object(engine, "_transcribe_whisper_batch", side_effect=fake_whisper):
            out = engine.transcribe_local_asr_batch(
                [engine.np.zeros(16000, dtype=engine.np.float32)], language="uk", batch_size=1,
                model_id="openai/whisper-large-v3-turbo",
            )
        self.assertEqual(out, ["text"])
        self.assertEqual(seen, [("enter", "cuda:1"), ("run", None), ("exit", "cuda:1")])


if __name__ == "__main__":
    unittest.main()
