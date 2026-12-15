"""Bucketed CUDA-graph decoding for Cohere Transcribe 2.0 (cohere_asr_v2, native transformers 5).

Plain ``generate`` spends most of its time launching the eight small decoder layers token by token (about 11 ms
per step on the RTX 5090): the decoder, not the 48-layer encoder, set the speed. transformers 5 can run the
decoding steps on a static KV cache through ``torch.compile``; with the ``cudagraphs`` backend (no Triton needed,
which a Windows venv does not have) every step is one graph replay. Measured on the RTX 5090 (2026-12-15): an 8 s
clip 0.49 -> 0.21 s, 10 min in 16-chunk batches 4.4 -> 1.9 s, a random mix of 1-16 items of 0.3-35 s 1.9x faster.

A graph is recorded per input shape, so the shapes are bucketed: the batch is padded to 1/2/4/8/16 rows (copies of
the first item, their outputs dropped) and the log-mel frames to 10/20/35 s (zero features under a zero attention
mask, exactly what the processor itself does for the shorter items of a batch), each bucket with a fixed token
budget, i.e. a fixed static-cache length. All 15 shapes are recorded when the model loads (about 40 s once, about
1.6 GB of graph pools), so no request pays a compile. Rows the buckets cannot hold (more than 16 after the
processor's 35 s chunking) and any failure run the eager ``generate`` instead.

Texts equal eager decoding for about 92 % of items; the rest differ in single words in both directions (bf16
kernels of another shape, the same noise as batch versus single decoding).
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, Optional, Tuple

import torch

BATCH_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16)
SECOND_BUCKETS: Tuple[float, ...] = (10.0, 20.0, 35.0)
# Log-mel frames per second (hop 160 at 16 kHz); the processor yields seconds * 100 (+1) frames per row.
FEATURE_FRAMES_PER_SECOND = 100
# Every graph shape is one dynamo entry of the compiled decoder call; 15 are recorded, room is left for the
# eager-fallback guards.
DYNAMO_CACHE_LIMIT = 64
TOKENS_PER_SECOND = 10.0
MIN_NEW_TOKENS = 24


def bucket_token_budget(seconds: float) -> int:
    """max_new_tokens of a seconds bucket (same rule as the eager path: 10 tokens/s plus 24)."""

    return int(seconds * TOKENS_PER_SECOND) + MIN_NEW_TOKENS


def bucket_frames(seconds: float) -> int:
    return int(seconds * FEATURE_FRAMES_PER_SECOND) + 1


def pick_bucket(rows: int, frames: int) -> Optional[Tuple[int, float]]:
    """(padded rows, seconds bucket) for a batch, or None when it does not fit any graph."""

    padded_rows = next((size for size in BATCH_BUCKETS if rows <= size), None)
    seconds = next((value for value in SECOND_BUCKETS if frames <= bucket_frames(value)), None)
    if padded_rows is None or seconds is None:
        return None
    return padded_rows, seconds


def pad_inputs(inputs: Dict[str, Any], padded_rows: int, seconds: float) -> Dict[str, torch.Tensor]:
    """The processor's features, mask and prompt padded to one bucket shape (CPU tensors in, CPU tensors out)."""

    features = inputs["input_features"]
    mask = inputs["attention_mask"]
    prompt = inputs["decoder_input_ids"]
    rows, frames, mels = features.shape
    target_frames = bucket_frames(seconds)
    padded_features = torch.zeros((padded_rows, target_frames, mels), dtype=features.dtype)
    padded_mask = torch.zeros((padded_rows, target_frames), dtype=mask.dtype)
    padded_features[:rows, :frames] = features
    padded_mask[:rows, :frames] = mask
    padded_prompt = prompt[:1].repeat(padded_rows, 1)
    padded_prompt[:rows] = prompt
    if padded_rows > rows:
        # Filler rows repeat the first item: real speech decodes like it and stops; silence could run to the budget.
        padded_features[rows:] = padded_features[0]
        padded_mask[rows:] = padded_mask[0]
        padded_prompt[rows:] = prompt[0]
    return {"input_features": padded_features, "attention_mask": padded_mask, "decoder_input_ids": padded_prompt}


class CohereV2Graphs:
    """The bucketed graph decoder of one loaded Cohere 2.0 model (one per model, GPU phase thread only)."""

    def __init__(self, model: Any, processor: Any) -> None:
        from transformers import CompileConfig

        self.model = model
        self.processor = processor
        self.compile_config = CompileConfig(backend="cudagraphs", fullgraph=False, dynamic=False, mode=None)
        self.stats: Dict[str, Any] = {"graphs": 0, "graph_memory_mb": 0.0, "warmup_s": 0.0, "replays": 0, "eager": 0}

    def _device_dtype(self) -> Tuple[torch.device, torch.dtype]:
        parameter = next(self.model.parameters())
        return parameter.device, parameter.dtype

    def _run(self, padded: Dict[str, torch.Tensor], seconds: float) -> torch.Tensor:
        device, dtype = self._device_dtype()
        with torch.inference_mode():
            return self.model.generate(
                input_features=padded["input_features"].to(device=device, dtype=dtype),
                attention_mask=padded["attention_mask"].to(device),
                decoder_input_ids=padded["decoder_input_ids"].to(device),
                max_new_tokens=bucket_token_budget(seconds),
                cache_implementation="static",
                compile_config=self.compile_config,
            )

    def generate(self, inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Predicted ids of the real rows, or None when this batch has no graph (the caller decodes eagerly)."""

        rows, frames, _ = inputs["input_features"].shape
        bucket = pick_bucket(int(rows), int(frames))
        if bucket is None:
            self.stats["eager"] += 1
            return None
        padded_rows, seconds = bucket
        predicted = self._run(pad_inputs(inputs, padded_rows, seconds), seconds)
        self.stats["replays"] += 1
        return predicted[:rows]

    def warmup(self) -> None:
        """Record every bucket shape once, on the thread that will replay them."""

        import numpy as np

        device, _ = self._device_dtype()
        started = time.monotonic()
        before = torch.cuda.memory_reserved(device) if device.type == "cuda" else 0
        # A tone, not silence: the filler decodes to its end-of-text quickly and every shape gets recorded.
        sample_rate = 16000
        for seconds in SECOND_BUCKETS:
            length = int((seconds - 0.5) * sample_rate)
            tone = (0.05 * np.sin(2 * np.pi * 220.0 * np.arange(length) / sample_rate)).astype(np.float32)
            inputs = self.processor.apply_transcription_request([tone], language=None)
            for padded_rows in BATCH_BUCKETS:
                self._run(pad_inputs(inputs, padded_rows, seconds), seconds)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.stats.update(
            {
                "graphs": len(BATCH_BUCKETS) * len(SECOND_BUCKETS),
                "graph_memory_mb": round((torch.cuda.memory_reserved(device) - before) / 2**20, 1)
                if device.type == "cuda"
                else 0.0,
                "warmup_s": round(time.monotonic() - started, 2),
            }
        )


def _raise_dynamo_cache_limit() -> None:
    import torch._dynamo

    config = torch._dynamo.config
    for name in ("cache_size_limit", "recompile_limit"):
        if hasattr(config, name) and getattr(config, name) < DYNAMO_CACHE_LIMIT:
            setattr(config, name, DYNAMO_CACHE_LIMIT)


def install_cohere_v2_graphs(model: Any, processor: Any) -> Optional[CohereV2Graphs]:
    """Record the graphs of a loaded Cohere 2.0 model; None (eager decoding) on CPU or when recording fails."""

    device = next(model.parameters()).device
    if device.type != "cuda":
        return None
    try:
        _raise_dynamo_cache_limit()
        graphs = CohereV2Graphs(model, processor)
        graphs.warmup()
    except Exception as exc:
        print(f"[WARNUNG] Cohere 2.0 CUDA-Graphs nicht verfuegbar, eager weiter: {type(exc).__name__}: {exc}", file=sys.stderr)
        uninstall_cohere_v2_graphs()
        return None
    print(
        f"[INFO] Optimierung: Cohere 2.0 CUDA-Graphs aktiv ({graphs.stats['graphs']} Formen, "
        f"{graphs.stats['graph_memory_mb']} MB, Warmup {graphs.stats['warmup_s']} s).",
        file=sys.stderr,
    )
    return graphs


def uninstall_cohere_v2_graphs() -> None:
    """Drop the recorded graphs and their memory pools (model switch or unload)."""

    try:
        import torch._dynamo

        torch._dynamo.reset()
    except Exception:
        pass
