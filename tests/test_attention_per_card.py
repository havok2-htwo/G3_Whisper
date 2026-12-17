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


if __name__ == "__main__":
    unittest.main()
