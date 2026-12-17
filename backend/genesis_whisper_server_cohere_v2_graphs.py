"""CUDA-graph decoding for Cohere Transcribe 2.0 (cohere_asr_v2, native transformers 5).

``model.generate`` spends its time on launches, not on arithmetic: the eight small decoder layers are started
token by token (about 11 ms per step on the RTX 5090, about 5 ms on transformers' static cache compiled with
``cudagraphs``), and for a short clip the 48 encoder layers cost a flat 70 ms whatever its length. This module
decodes greedily itself:

- **Decoder step graph.** One greedy step (embedding, 8 layers of self and cross attention over static key/value
  buffers, logits, argmax, prompt forcing, end-of-text bookkeeping, position + 1) works only on preallocated GPU
  tensors and is recorded once as a ``torch.cuda.CUDAGraph``. Decoding is one ``replay()`` per token, with no Python
  tensor code in between: about 1 ms per step for one row, about 1.9 ms for 16.
- **Encoder graph** for batches of up to ``ENCODER_GRAPH_MAX_ROWS`` rows, where the launches dominate (75 -> 15 ms
  for one row). Larger batches are bound by arithmetic (238 -> 218 ms for 16 x 35 s) and their graph would pin more
  than 1 GB, so they run the encoder eagerly. Pinned memory by limit (all graphs share one pool): no encoder
  graphs 326 MB, 1 row 482 MB, 2 rows 736 MB, 4 rows 1138 MB. 2 rows cover single clips and 60 s live sections.

A graph is recorded per input shape, so shapes are bucketed: the batch is padded to 1/2/4/8/16 rows (copies of the
first item, their outputs dropped) and the log-mel frames to 10/20/26/35 s (zero features under a zero attention mask,
what the processor itself does for the shorter items of a batch). All shapes are recorded when the model loads, on
the GPU phase thread that replays them. Batches the buckets cannot hold (more than 16 rows after the processor's
35 s chunking, another prompt length) and any failure are decoded by ``model.generate`` in the engine.

Measured on the RTX 5090 (2026-12-15, bf16): 10 min in 16-row batches 3.1 s (generate) -> 0.99 s, five single clips
of 2-30 s 3.55 -> 0.82 s. The encoder graph is bit-identical to the eager encoder on the same padded input. Texts
equal unpadded ``generate`` for about 9 of 10 items; the rest differ in single words in both directions (bf16
kernels of another shape, the same noise as batch versus single decoding).
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

BATCH_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16)
# 26 s holds the superchunks of long files (SUPERCHUNK_TARGET_S = 25); 35 s is the processor's own chunk limit.
SECOND_BUCKETS: Tuple[float, ...] = (10.0, 20.0, 26.0, 35.0)
# Log-mel frames per second (hop 160 at 16 kHz); the processor yields seconds * 100 (+1) frames per row.
FEATURE_FRAMES_PER_SECOND = 100
TOKENS_PER_SECOND = 10.0
MIN_NEW_TOKENS = 24
ENCODER_GRAPH_MAX_ROWS = 2
# The end-of-text flag is read back (one sync) every this many steps; a finished batch runs at most 3 steps over.
FINISH_CHECK_STEPS = 4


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
    """The processor's features, mask and prompt padded to one bucket shape (same device as the inputs)."""

    features = inputs["input_features"]
    mask = inputs["attention_mask"]
    prompt = inputs["decoder_input_ids"]
    rows, frames, mels = features.shape
    target_frames = bucket_frames(seconds)
    padded_features = torch.zeros((padded_rows, target_frames, mels), dtype=features.dtype, device=features.device)
    padded_mask = torch.zeros((padded_rows, target_frames), dtype=mask.dtype, device=mask.device)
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


class _EncoderGraph:
    """Encoder plus projector of one (rows, frames) shape as a CUDA graph over static input buffers."""

    def __init__(self, model: Any, rows: int, frames: int, mels: int, pool: Any) -> None:
        parameter = next(model.parameters())
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        self.features = torch.zeros((rows, frames, mels), device=parameter.device, dtype=parameter.dtype)
        self.mask = torch.zeros((rows, frames), device=parameter.device, dtype=torch.long)
        self.mask[:, : frames // 2] = 1
        self.hidden: Optional[torch.Tensor] = None
        self.hidden_mask: Optional[torch.Tensor] = None
        for _ in range(2):
            self._forward()
        torch.cuda.synchronize(parameter.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self._forward()

    def _forward(self) -> None:
        outputs = self.encoder(self.features, attention_mask=self.mask)
        self.hidden = self.projector(outputs.last_hidden_state)
        self.hidden_mask = outputs.attention_mask

    def run(self, features: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.features.copy_(features)
        self.mask.copy_(mask)
        self.graph.replay()
        return self.hidden, self.hidden_mask  # type: ignore[return-value]


class _DecoderBuffers:
    """Key/value buffers every step decoder of a model shares (one decode runs at a time).

    One tensor per layer with the rows first, so a decoder of fewer rows uses a contiguous prefix (attention on a
    strided view would copy it on every step). Self attention: [16, kv heads, tokens of the longest bucket, dim];
    cross attention: [16, heads, encoder frames of the longest bucket, dim]. Shorter buckets use the same buffers
    behind masks, which costs at most 0.15 ms per step (16 rows) and saves 0.4 GB and three of four step graphs.
    """

    def __init__(self, model: Any, max_tokens: int, encoder_frames: int) -> None:
        decoder = model.model.decoder
        config = decoder.config
        parameter = next(model.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        self.layers = int(config.num_hidden_layers)
        self.heads = int(config.num_attention_heads)
        self.kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.max_rows = BATCH_BUCKETS[-1]
        self.max_tokens = max_tokens
        shape = (self.max_rows, self.kv_heads, max_tokens, self.head_dim)
        self.self_keys = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.layers)]
        self.self_values = [torch.zeros(shape, device=self.device, dtype=self.dtype) for _ in range(self.layers)]
        self.encoder_frames = encoder_frames
        cross_shape = (self.max_rows, self.heads, encoder_frames, self.head_dim)
        self.cross_keys = [torch.zeros(cross_shape, device=self.device, dtype=self.dtype) for _ in range(self.layers)]
        self.cross_values = [torch.zeros(cross_shape, device=self.device, dtype=self.dtype) for _ in range(self.layers)]
        self.token_positions = torch.arange(max_tokens, device=self.device)
        # RoPE table of every position (CohereAsrV2RotaryEmbedding: cat(freqs, freqs), computed in float32).
        inverse = decoder.rotary_emb.inv_freq.to(device=self.device, dtype=torch.float)
        angles = torch.arange(max_tokens, device=self.device, dtype=torch.float)[:, None] * inverse[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        self.cos = angles.cos().to(self.dtype)
        self.sin = angles.sin().to(self.dtype)


class _StepDecoder:
    """Greedy decoding of batches of ``rows`` rows: one recorded step over the shared buffers."""

    def __init__(
        self,
        model: Any,
        buffers: _DecoderBuffers,
        rows: int,
        prompt_length: int,
        pool: Any,
        language_token_ids: Optional[List[int]] = None,
    ) -> None:
        self.model = model
        self.decoder = model.model.decoder
        config = self.decoder.config
        device = buffers.device
        self.buffers = buffers
        self.rows, self.max_tokens, self.prompt_length = rows, buffers.max_tokens, prompt_length
        self.heads, self.kv_heads, self.head_dim = buffers.heads, buffers.kv_heads, buffers.head_dim
        self.eos, self.pad = int(config.eos_token_id), int(config.pad_token_id)
        self.self_keys = [tensor[:rows] for tensor in buffers.self_keys]
        self.self_values = [tensor[:rows] for tensor in buffers.self_values]
        self.cross_keys = [tensor[:rows] for tensor in buffers.cross_keys]
        self.cross_values = [tensor[:rows] for tensor in buffers.cross_values]
        self.cross_mask = torch.ones((rows, 1, 1, buffers.encoder_frames), device=device, dtype=torch.bool)
        self.token = torch.full((rows,), self.pad, device=device, dtype=torch.long)
        self.position = torch.zeros((1,), device=device, dtype=torch.long)
        self.prompt = torch.full((rows, prompt_length), self.pad, device=device, dtype=torch.long)
        self.output = torch.full((rows, buffers.max_tokens), self.pad, device=device, dtype=torch.long)
        self.finished = torch.zeros((rows,), device=device, dtype=torch.bool)
        self.all_finished = torch.zeros((1,), device=device, dtype=torch.bool)
        # The prompt's last token is the language slot: the logits that predict it are the model's own language
        # identification, and the step that feeds the token before it computes them anyway.
        self.language_ids = (
            torch.tensor(language_token_ids, device=device, dtype=torch.long) if language_token_ids else None
        )
        self.language_logits = torch.zeros((rows, len(language_token_ids or [])), device=device, dtype=torch.float32)
        for _ in range(2):
            self.position.zero_()
            self._step()
        torch.cuda.synchronize(device)
        self.graph = torch.cuda.CUDAGraph()
        self.position.zero_()
        with torch.cuda.graph(self.graph, pool=pool):
            self._step()

    @staticmethod
    def _rotate(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = states.shape[-1] // 2
        return states * cos + torch.cat((-states[..., half:], states[..., :half]), dim=-1) * sin

    def _step(self) -> None:
        """Token ``self.token`` at ``self.position`` in, the next token out; everything in place on the buffers."""

        rows, heads, kv_heads, dim = self.rows, self.heads, self.kv_heads, self.head_dim
        groups = heads // kv_heads
        position = self.position
        hidden = self.decoder.embed_tokens(self.token).unsqueeze(1)
        cos = self.buffers.cos.index_select(0, position).view(1, 1, 1, dim)
        sin = self.buffers.sin.index_select(0, position).view(1, 1, 1, dim)
        seen = (self.buffers.token_positions <= position).view(1, 1, 1, -1)
        for index, layer in enumerate(self.decoder.layers):
            attention = layer.self_attn
            states = layer.input_layernorm(hidden)
            query = attention.q_norm(attention.q_proj(states).view(rows, 1, heads, dim)).transpose(1, 2)
            key = attention.k_norm(attention.k_proj(states).view(rows, 1, kv_heads, dim)).transpose(1, 2)
            value = attention.v_proj(states).view(rows, 1, kv_heads, dim).transpose(1, 2)
            query = self._rotate(query, cos, sin)
            self.self_keys[index].index_copy_(2, position, self._rotate(key, cos, sin))
            self.self_values[index].index_copy_(2, position, value)
            # Grouped-query attention without repeating the keys: the query heads of one key/value head
            # (consecutive, as in repeat_kv) are its "sequence" of queries.
            attended = F.scaled_dot_product_attention(
                query.reshape(rows, kv_heads, groups, dim), self.self_keys[index], self.self_values[index], attn_mask=seen
            )
            hidden = hidden + attention.o_proj(attended.reshape(rows, 1, heads * dim))

            cross = layer.encoder_attn
            states = layer.post_attention_layernorm(hidden)
            query = cross.q_norm(cross.q_proj(states).view(rows, 1, heads, dim)).transpose(1, 2)
            attended = F.scaled_dot_product_attention(
                query, self.cross_keys[index], self.cross_values[index], attn_mask=self.cross_mask
            )
            hidden = hidden + cross.o_proj(attended.transpose(1, 2).reshape(rows, 1, heads * dim))

            hidden = hidden + layer.mlp(layer.final_layernorm(hidden))
        logits = self.model.proj_out(self.decoder.norm(hidden)).squeeze(1)
        next_token = logits.argmax(dim=-1)
        next_position = position + 1
        in_prompt = next_position < self.prompt_length
        forced = self.prompt.index_select(1, next_position.clamp(max=self.prompt_length - 1)).squeeze(1)
        if self.language_ids is not None:
            at_language_slot = next_position == self.prompt_length - 1
            self.language_logits.copy_(
                torch.where(at_language_slot, logits.index_select(1, self.language_ids).float(), self.language_logits)
            )
        next_token = torch.where(in_prompt, forced, next_token)
        next_token = torch.where(self.finished, torch.full_like(next_token, self.pad), next_token)
        self.finished.logical_or_((next_token == self.eos) & ~in_prompt)
        self.output.index_copy_(1, position, next_token.unsqueeze(1))
        self.token.copy_(next_token)
        self.all_finished.copy_(self.finished.all().view(1))
        self.position.add_(1)

    def decode(self, encoder_hidden: torch.Tensor, encoder_mask: torch.Tensor, prompt: torch.Tensor, max_tokens: int) -> torch.Tensor:
        """Token ids [rows, <= max_tokens] (prompt first, pad after end-of-text) for projected encoder states."""

        rows, heads, dim = self.rows, self.heads, self.head_dim
        frames = int(encoder_hidden.shape[1])
        for index, layer in enumerate(self.decoder.layers):
            cross = layer.encoder_attn
            # Frames behind this batch's stay from an earlier, longer one: zeroed (finite) and masked below.
            self.cross_keys[index].zero_()
            self.cross_values[index].zero_()
            self.cross_keys[index][:, :, :frames].copy_(
                cross.k_norm(cross.k_proj(encoder_hidden).view(rows, -1, heads, dim)).transpose(1, 2)
            )
            self.cross_values[index][:, :, :frames].copy_(
                cross.v_proj(encoder_hidden).view(rows, -1, heads, dim).transpose(1, 2)
            )
            # Entries of an earlier decode lie behind the position mask, but a NaN there (see below) would pass
            # it: NaN times a zero attention weight is NaN.
            self.self_keys[index].zero_()
            self.self_values[index].zero_()
        # A row without any encoder frame (a clip of a few milliseconds) would attend to nothing: softmax over
        # only -inf is NaN. It attends to its first (zeroed) frame instead and decodes to noise on its own.
        mask = encoder_mask.bool().clone()
        mask[:, 0] |= ~mask.any(dim=1)
        self.cross_mask.zero_()
        self.cross_mask[:, 0, 0, :frames].copy_(mask)
        self.prompt.copy_(prompt)
        self.token.copy_(prompt[:, 0])
        self.position.zero_()
        self.finished.zero_()
        self.all_finished.zero_()
        self.output.fill_(self.pad)
        replay = self.graph.replay
        steps = 0
        for steps in range(1, min(max_tokens, self.max_tokens)):
            replay()
            if steps >= self.prompt_length and steps % FINISH_CHECK_STEPS == 0 and bool(self.all_finished.item()):
                break
        # output[:, i] is the token at sequence position i + 1; position 0 is the prompt's first token.
        return torch.cat((self.prompt[:, :1], self.output[:, :steps]), dim=1)


class CohereV2Graphs:
    """The graph decoder of one loaded Cohere 2.0 model (one per model, GPU phase thread only)."""

    def __init__(self, model: Any, processor: Any, language_token_ids: Optional[List[int]] = None) -> None:
        self.model = model
        self.processor = processor
        self.language_token_ids = list(language_token_ids) if language_token_ids else None
        # Language-slot logits [real rows, languages] of the last generate() (CPU), None without token ids.
        self.last_language_logits: Optional[torch.Tensor] = None
        self.prompt_length = 0
        self.mels = 0
        self._encoders: Dict[Tuple[int, float], _EncoderGraph] = {}
        self._decoders: Dict[int, _StepDecoder] = {}
        self._buffers: Optional[_DecoderBuffers] = None
        self.stats: Dict[str, Any] = {"graphs": 0, "graph_memory_mb": 0.0, "warmup_s": 0.0, "replays": 0, "eager": 0}

    def _device_dtype(self) -> Tuple[torch.device, torch.dtype]:
        parameter = next(self.model.parameters())
        return parameter.device, parameter.dtype

    def _encode(self, padded: Dict[str, torch.Tensor], bucket: Tuple[int, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        graph = self._encoders.get(bucket)
        if graph is not None:
            return graph.run(padded["input_features"], padded["attention_mask"])
        device, dtype = self._device_dtype()
        outputs = self.model.model.encoder(
            padded["input_features"].to(device=device, dtype=dtype),
            attention_mask=padded["attention_mask"].to(device),
        )
        return self.model.model.multi_modal_projector(outputs.last_hidden_state), outputs.attention_mask

    def generate(self, inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Predicted ids of the real rows, or None when this batch has no graph (the caller decodes eagerly)."""

        rows, frames, _ = inputs["input_features"].shape
        bucket = pick_bucket(int(rows), int(frames))
        prompt = inputs["decoder_input_ids"]
        decoder = self._decoders.get(bucket[0]) if bucket is not None else None
        self.last_language_logits = None
        if decoder is None or int(prompt.shape[1]) != self.prompt_length:
            self.stats["eager"] += 1
            return None
        device, _ = self._device_dtype()
        with torch.inference_mode():
            padded = pad_inputs(inputs, *bucket)
            hidden, hidden_mask = self._encode(padded, bucket)
            max_tokens = self.prompt_length + bucket_token_budget(bucket[1])
            predicted = decoder.decode(hidden, hidden_mask, padded["decoder_input_ids"].to(device), max_tokens)
            self.last_language_logits = (
                decoder.language_logits[:rows].to("cpu", copy=True) if self.language_token_ids else None
            )
        self.stats["replays"] += 1
        return predicted[:rows]

    def warmup(self) -> None:
        """Record every bucket shape once, on the thread that will replay them."""

        import numpy as np

        device, _ = self._device_dtype()
        started = time.monotonic()
        before = torch.cuda.memory_reserved(device)
        sample_rate = 16000
        # The graphs never replay at the same time, so they share one memory pool instead of one each.
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode():
            # Longest bucket first: its row says how long the shared buffers must be.
            for seconds in reversed(SECOND_BUCKETS):
                tone = (0.05 * np.sin(2 * np.pi * 220.0 * np.arange(int((seconds - 0.5) * sample_rate)) / sample_rate)).astype(np.float32)
                inputs = self.processor.apply_transcription_request([tone], language=None)
                self.mels = int(inputs["input_features"].shape[2])
                self.prompt_length = int(inputs["decoder_input_ids"].shape[1])
                max_tokens = self.prompt_length + bucket_token_budget(seconds)
                for rows in BATCH_BUCKETS:
                    bucket = (rows, seconds)
                    padded = pad_inputs(inputs, rows, seconds)
                    if rows <= ENCODER_GRAPH_MAX_ROWS:
                        self._encoders[bucket] = _EncoderGraph(self.model, rows, bucket_frames(seconds), self.mels, pool)
                    hidden, hidden_mask = self._encode(padded, bucket)
                    if self._buffers is None:
                        self._buffers = _DecoderBuffers(self.model, max_tokens, int(hidden.shape[1]))
                    if rows not in self._decoders:
                        self._decoders[rows] = _StepDecoder(
                            self.model, self._buffers, rows, self.prompt_length, pool, self.language_token_ids
                        )
                    self._decoders[rows].decode(hidden, hidden_mask, padded["decoder_input_ids"].to(device), max_tokens)
        torch.cuda.synchronize(device)
        # The eager encoder passes of the large buckets leave cached blocks behind; what stays reserved after
        # this is what the graphs and buffers pin.
        torch.cuda.empty_cache()
        self.stats.update(
            {
                "graphs": len(self._encoders) + len(self._decoders),
                "graph_memory_mb": round((torch.cuda.memory_reserved(device) - before) / 2**20, 1),
                "warmup_s": round(time.monotonic() - started, 2),
            }
        )

    def release(self) -> None:
        self._encoders.clear()
        self._decoders.clear()
        self._buffers = None


_installed: List[CohereV2Graphs] = []


def install_cohere_v2_graphs(
    model: Any, processor: Any, language_token_ids: Optional[List[int]] = None
) -> Optional[CohereV2Graphs]:
    """Record the graphs of a loaded Cohere 2.0 model; None (eager decoding) on CPU or when recording fails.

    With ``language_token_ids`` (the tokens of the prompt's language slot) every decode also yields the model's
    language logits per row (``last_language_logits``).
    """

    device = next(model.parameters()).device
    if device.type != "cuda":
        return None
    graphs = CohereV2Graphs(model, processor, language_token_ids)
    _installed.append(graphs)
    try:
        graphs.warmup()
    except Exception as exc:
        print(f"[WARNUNG] Cohere 2.0 CUDA-Graphs nicht verfuegbar, eager weiter: {type(exc).__name__}: {exc}", file=sys.stderr)
        uninstall_cohere_v2_graphs(graphs)
        return None
    print(
        f"[INFO] Optimierung: Cohere 2.0 CUDA-Graphs aktiv ({graphs.stats['graphs']} Graphen, "
        f"{graphs.stats['graph_memory_mb']} MB, Warmup {graphs.stats['warmup_s']} s).",
        file=sys.stderr,
    )
    return graphs


def uninstall_cohere_v2_graphs(graphs: Optional[CohereV2Graphs] = None) -> None:
    """Drop recorded graphs and their buffers (model switch or unload); the caller empties the CUDA cache.

    With ``graphs`` only that set (one model's unload must not touch another resident model's graphs), without it
    every installed set.
    """

    if graphs is not None:
        if any(item is graphs for item in _installed):
            _installed[:] = [item for item in _installed if item is not graphs]
        graphs.release()
        return
    while _installed:
        _installed.pop().release()
