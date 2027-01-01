"""Spoken language identification (LID) for Cohere Transcribe 2.0 with language "auto".

Cohere Transcribe 2.0 detects the language by itself but does not say which one it chose. So the detector is the
loaded ASR model itself: one encoder pass, one decoder step at its prompt's language slot (after
<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|>), a softmax over its 14 language tokens. Nothing is
transcribed with that pass. No second model is downloaded or kept in VRAM; the weights are read from the loaded
ASR model on every call, so a model switch never leaves them referenced here. Request handlers run it through the
sliced GPU phase so a long file never holds the GPU lock for all its windows at once.

The detected languages label every chunk, speaker and turn and cut the superchunks language-pure; the text is
still decoded with the model's own detection (COHERE_V2_PROMPT_DETECTED_LANGUAGE). Whisper detects by itself and
Parakeet ignores the language, so neither runs through this module.

Detection is advisory: while 2.0 is not the loaded ASR model or a clip has too little speech, the labels fall back
to COHERE_FALLBACK_LANGUAGE and the request reports why in its warnings. It never fails a request.
"""

from __future__ import annotations

import asyncio
import math
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from . import g3_debug
from . import genesis_whisper_server_session as session_memory
from .genesis_whisper_server_debug import describe_error
from .genesis_whisper_server_globals import (
    COHERE_FALLBACK_LANGUAGE,
    COHERE_LANGUAGE_CODES,
    COHERE_V2_MODEL_ID,
    current_settings,
    loaded_asr_models,
    settings_lock,
    uses_cohere_v2_backend,
)
from .genesis_whisper_server_gpu import run_sliced_gpu_phase, shared_gpu_lease
from .genesis_whisper_server_wxc import (
    SUPERCHUNK_TARGET_S,
    build_language_superchunks,
    build_superchunks,
    padded_chunk_audio,
    region_pieces,
    superchunk_speech_regions,
)

SAMPLE_RATE = 16000
# The longest detection window: a longer item, turn or speech piece is split. It must stay below the 35 s at which
# Cohere 2.0's processor chunks its input, so one window is exactly one encoder row (_run_native_batch).
LID_WINDOW_SECONDS = 30.0
# The thresholds from here to LID_SHORT_POOL_SECONDS were calibrated with a small Whisper checkpoint as the
# detector and not measured again on Cohere 2.0's own detection, which is near 1.00 on clear speech.
#
# Below this top probability a window, chunk or speaker does not decide on its own; it takes the file's
# duration-weighted majority instead. On 14 languages a wrong guess rarely reaches 0.5, a right one on clean
# speech is usually above 0.9.
LID_MIN_CONFIDENCE = 0.5
# Speech pooled per diarization speaker: one full window, more audio only costs time.
LID_MAX_POOL_SECONDS = 30.0
# Less speech than this is not detected at all (2 s crops were 84 % right, 1 s is mostly a guess).
LID_MIN_SPEECH_SECONDS = 1.0
# A whole-audio item longer than one window (31-60 s clips) is judged on at most this many windows.
LID_MAX_WINDOWS_PER_ITEM = 2
# Refinement below the prior (a diarization speaker's language, a long transcript's majority): a turn or speech
# piece of at least this length is detected on its own. Shorter ones keep the prior (1 s is mostly a guess,
# 2 s crops were 84 % right).
LID_TURN_MIN_SECONDS = 1.5
# A turn (or transcript piece) leaves its prior only with at least this top probability. Calibration over
# 459 de/en clips of 2-8 s (owner crops, TTS, synthetic conversations; ground truth by hand):
#   threshold        0.60  0.70  0.80  0.85  0.90  0.95
#   wrong overrides  3.9%  2.8%  1.7%  1.3%  1.1%  0.2%   (confident but wrong, share of all clips)
#   caught switches  91%   89%   87%   86%   83%   75%    (confident and right)
# 0.85 keeps a wrong switch near 1 % (2 s: 3.2 %, 4-8 s: <=0.7 %) and still catches 86 % of real switches;
# beyond it every wrong switch avoided costs about ten caught ones. All 14 languages, 607 clips: 3.5 %
# wrong, 82 % caught (nl and zh TTS read as de with up to 0.99 carry most of the rest).
LID_TURN_OVERRIDE_CONFIDENCE = 0.85
# Long transcripts: a run of speech pieces shorter than LID_TURN_MIN_SECONDS is pooled into one detection
# window up to this much speech (8 s crops were about 95 % right), so choppy speech still counts.
LID_SHORT_POOL_SECONDS = 8.0
# Cohere 2.0's 48-layer encoder costs per second of audio, so every window is cut to its middle 15 s and the
# windows are sorted by length into batches of 16 (little padding). Measured on two meetings (67 chunk windows of
# 25 s): same labels as the full windows, all at 1.00 confidence except one window that was 0.50 either way, and
# 0.89 -> 0.48 s.
NATIVE_LID_MAX_SECONDS = 15.0
NATIVE_LID_MAX_SAMPLES = int(NATIVE_LID_MAX_SECONDS * SAMPLE_RATE)
NATIVE_LID_BATCH_SIZE = 16
# Short windows share bigger batches: a batch costs about 100 ms whatever its windows' length (encoder launch
# overhead plus feature extraction; 16 windows of 2.7 s took 104 ms, of 11 s 216 ms on an RTX 5090), so a batch
# holds up to this many times NATIVE_LID_BATCH_SIZE windows as long as its padded audio stays within
# NATIVE_LID_BATCH_SIZE windows of NATIVE_LID_MAX_SECONDS.
NATIVE_LID_SHORT_BATCH_FACTOR = 3
# Windows per GPU-lock hold in request handlers (one encoder batch), so live requests get in between.
LID_SLICE_WINDOWS = 16

# Cohere 2.0 with detection: the detected languages label every chunk, speaker and turn and cut the superchunks
# language-pure, but the chunks are decoded with 2.0's own detection (prompt <|unklang|>), not prompted with the
# label. Measured on the owner's de/en meeting (2026-12-15): prompting with the label translated a short English
# interjection of a German speaker into German ("Yeah, what's your point?" -> "was ist dein Punkt?") and dropped
# a crosstalk phrase labelled Japanese; decoding with its own detection kept both and was 30 % faster (one job, no
# per-language split). On single-language files both were word for word the same. Without any detection
# (cohere_language_detection off) 2.0 lost a whole sentence at a de->en chunk boundary, so the language-pure cut stays.
COHERE_V2_PROMPT_DETECTED_LANGUAGE = False

SOURCE_DETECTED = "detected"
SOURCE_MAJORITY = "majority"
SOURCE_FALLBACK = "fallback"


class LanguageDetectionUnavailable(RuntimeError):
    """Cohere 2.0 is not the loaded ASR model; callers label everything with COHERE_FALLBACK_LANGUAGE."""


@dataclass(frozen=True)
class LidResult:
    """One detection: the most likely Cohere language, its probability and all 14 probabilities."""

    language: str
    probability: float
    probs: Dict[str, float]


# Serializes detection passes and guards the two dicts below.
_lid_lock = threading.Lock()
# What detection remembers about the loaded Cohere 2.0 model. No weights: they are read from the ASR model on
# every call, so a model switch never leaves them referenced here.
_lid_components: Dict[str, Any] = {
    "language_token_ids": None,
    # id() of the processor the token ids came from: a new one means the ASR model was (re)loaded.
    "processor_id": None,
    "batch_size": NATIVE_LID_BATCH_SIZE, "grow_batches": True,
}
# Why the last detection pass could not run (lid_status); None once one ran.
_lid_failure: Dict[str, Any] = {"error": None}


def native_detection_configured() -> bool:
    """Whether the default ASR model is Cohere 2.0 (/v2/capabilities language.detection describes the default model).

    Detection itself runs per request whenever its model is Cohere 2.0 (language_detection_applies) and uses the
    resident Cohere slot, also when a request names Cohere while another model is the default.
    """

    with settings_lock:
        return uses_cohere_v2_backend(str(current_settings.get("local_model") or ""))


def configured_lid_model() -> str:
    """The detector's model id: Cohere 2.0 detects with its own (ASR) weights, there is no other detector."""

    return COHERE_V2_MODEL_ID


def _native_asr_components() -> Optional[tuple[Any, Any]]:
    """(model, processor) of the resident Cohere 2.0 ASR model, or None while it is not resident."""

    for components in list(loaded_asr_models.values()):
        if components.get("model_backend") != "cohere_transcribe_v2":
            continue
        model, processor = components.get("model"), components.get("processor")
        if model is not None and processor is not None:
            return model, processor
    return None


def _native_token_ids(processor: Any) -> list[int]:
    """Cohere 2.0's 14 language token ids in COHERE_LANGUAGE_CODES order (cached per processor)."""

    cached = _lid_components.get("language_token_ids")
    if _lid_components.get("processor_id") == id(processor) and cached:
        return cached
    tokenizer = processor.tokenizer
    unknown = getattr(tokenizer, "unk_token_id", None)
    language_ids = [tokenizer.convert_tokens_to_ids(f"<|{code}|>") for code in COHERE_LANGUAGE_CODES]
    if any(token is None or token == unknown for token in language_ids):
        raise RuntimeError("Tokenizer of Cohere Transcribe 2.0 lacks one of the 14 language tokens.")
    language_ids = [int(token) for token in language_ids]
    # A reloaded model may sit on another card or precision: a batch size halved after an OOM starts over.
    _lid_components.update(
        {"language_token_ids": language_ids, "processor_id": id(processor), "batch_size": NATIVE_LID_BATCH_SIZE, "grow_batches": True}
    )
    return language_ids


def _clear_components() -> None:
    """Forget the cached language token ids and batch size. Production never needs it (the cache is keyed by the
    loaded processor); tests reset the module state with it."""

    _lid_components.update({"language_token_ids": None, "processor_id": None, "batch_size": NATIVE_LID_BATCH_SIZE, "grow_batches": True})


def _ensure_native() -> bool:
    """Whether Cohere 2.0 is the loaded ASR model (caller holds ``_lid_lock``).

    No retry pause: the ASR model is loaded by the model selection, not here, and detection works the moment it
    is there.
    """

    if _native_asr_components() is None:
        _lid_failure["error"] = "Cohere Transcribe 2.0 is not loaded (yet)."
        return False
    _lid_failure["error"] = None
    return True


def load_lid_model() -> bool:
    """Whether detection can run now (GPU phase thread). False while Cohere 2.0 is not the loaded ASR model.

    Nothing is loaded here: the detector is the ASR model, which the model selection loads.
    """

    with _lid_lock:
        return _ensure_native()


def lid_status() -> Dict[str, Any]:
    """The detector's model id, whether it can run now and why the last pass could not (or None).

    ``model`` is None while the configured ASR model is not Cohere 2.0: nothing detects languages then.
    """

    # No _lid_lock: this runs on the event loop (GET /v2/capabilities) and must not wait for a detection
    # that holds the lock on the GPU thread. Single dict reads are atomic; a stale answer is harmless.
    if not native_detection_configured():
        return {"model": None, "loaded": False, "error": None}
    loaded = _native_asr_components() is not None
    return {"model": COHERE_V2_MODEL_ID, "loaded": loaded, "error": None if loaded else _lid_failure["error"]}


def _logits_to_result(logits: np.ndarray) -> LidResult:
    """Softmax over the 14 Cohere language logits (in COHERE_LANGUAGE_CODES order)."""

    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    values = values - np.max(values)
    probabilities = np.exp(values)
    probabilities /= probabilities.sum()
    best = int(np.argmax(probabilities))
    return LidResult(
        language=COHERE_LANGUAGE_CODES[best],
        probability=float(probabilities[best]),
        probs={code: float(value) for code, value in zip(COHERE_LANGUAGE_CODES, probabilities)},
    )


def _native_window(window: np.ndarray) -> np.ndarray:
    """The middle NATIVE_LID_MAX_SECONDS of a window (16 kHz mono float32)."""

    samples = np.asarray(window, dtype=np.float32).reshape(-1)
    if len(samples) <= NATIVE_LID_MAX_SAMPLES:
        return samples
    start = (len(samples) - NATIVE_LID_MAX_SAMPLES) // 2
    return samples[start : start + NATIVE_LID_MAX_SAMPLES]


def _run_native_batch(windows: Sequence[np.ndarray]) -> np.ndarray:
    """Cohere 2.0's language logits [len(windows), 14]: its prompt up to the language slot, one decoder step.

    Caller holds ``_lid_lock`` and the lease. The windows are at most 30 s, below the processor's 35 s chunking, so
    every window is exactly one row.
    """

    asr = _native_asr_components()
    if asr is None:
        raise LanguageDetectionUnavailable("Cohere Transcribe 2.0 is not loaded (yet).")
    model, processor = asr
    language_ids = _native_token_ids(processor)
    parameter = next(model.parameters())
    dtype = parameter.dtype if parameter.dtype.is_floating_point else torch.float16
    inputs = None
    logits = None
    try:
        inputs = processor.apply_transcription_request(
            [_native_window(window) for window in windows],
            language=None,
        ).to(parameter.device, dtype=dtype)
        if int(inputs["input_features"].shape[0]) != len(windows):
            raise RuntimeError("Cohere 2.0 cut a language detection window into several chunks.")
        # The prompt ends with the language slot (<|unklang|>); the logits after the token before it predict it.
        prefix = inputs["decoder_input_ids"][:, :-1]
        with torch.inference_mode():
            logits = model(
                input_features=inputs["input_features"],
                attention_mask=inputs["attention_mask"],
                decoder_input_ids=prefix,
            ).logits
            selected = logits[:, -1, language_ids]
        return selected.detach().to(device="cpu", dtype=torch.float32).numpy()
    finally:
        del inputs, logits


def detection_batch_sizes(lengths: Sequence[int], rows: int = NATIVE_LID_BATCH_SIZE) -> List[int]:
    """Sizes of the consecutive batches for windows of these sample counts, sorted ascending.

    A batch always takes ``rows`` windows and grows up to NATIVE_LID_SHORT_BATCH_FACTOR times that while its padded
    audio (windows times the longest cropped one) stays within ``rows`` windows of NATIVE_LID_MAX_SECONDS.
    """

    rows = max(1, int(rows))
    budget = rows * NATIVE_LID_MAX_SAMPLES
    most = rows * NATIVE_LID_SHORT_BATCH_FACTOR
    sizes: List[int] = []
    position = 0
    while position < len(lengths):
        size = min(rows, len(lengths) - position)
        while (
            position + size < len(lengths)
            and size < most
            and (size + 1) * min(int(lengths[position + size]), NATIVE_LID_MAX_SAMPLES) <= budget
        ):
            size += 1
        sizes.append(size)
        position += size
    return sizes


def detect_languages(windows: Sequence[np.ndarray]) -> List[LidResult]:
    """One LidResult per 16 kHz mono window (the middle NATIVE_LID_MAX_SECONDS of each are seen), in few encoder calls.

    Runs on the GPU phase thread. Raises LanguageDetectionUnavailable while Cohere 2.0 is not the loaded ASR model.
    """

    items = list(windows)
    if not items:
        return []
    with _lid_lock:
        if not _ensure_native():
            raise LanguageDetectionUnavailable(f"Language detection is unavailable: {_lid_failure['error']}")
        # Similar lengths share a batch: the encoder runs over the longest one's padding.
        order = sorted(range(len(items)), key=lambda index: min(len(items[index]), NATIVE_LID_MAX_SAMPLES))
        items = [items[index] for index in order]
        results: List[LidResult] = []
        with shared_gpu_lease():
            position = 0
            while position < len(items):
                batch_size = max(1, int(_lid_components["batch_size"]))
                if _lid_components.get("grow_batches", True):
                    size = detection_batch_sizes([len(item) for item in items[position:]], batch_size)[0]
                else:
                    size = batch_size
                current = items[position : position + size]
                try:
                    logits = _run_native_batch(current)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and len(current) > 1:
                        # Halve and retry; the smaller size sticks until the ASR model is reloaded, and short
                        # windows no longer get bigger batches.
                        _lid_components["batch_size"] = len(current) // 2
                        _lid_components["grow_batches"] = False
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    raise
                results.extend(_logits_to_result(row) for row in logits)
                position += len(current)
    restored: List[Optional[LidResult]] = [None] * len(results)
    for result, index in zip(results, order):
        restored[index] = result
    return restored  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Pooling and smoothing (pure, CPU)
# ---------------------------------------------------------------------------

def windows_for_item(audio: np.ndarray) -> List[np.ndarray]:
    """The LID windows of one ASR item: the item itself up to 30 s, else equal parts of at most 30 s.

    A 31-60 s whole-audio clip becomes two windows. Longer items exist only when Silero found no speech in a
    long file (it is then sent whole); its first LID_MAX_WINDOWS_PER_ITEM windows are enough to judge it.
    """

    return split_windows(audio)[:LID_MAX_WINDOWS_PER_ITEM]


def split_windows(audio: np.ndarray) -> List[np.ndarray]:
    """The audio itself up to 30 s, else all its equal parts of at most 30 s (a long turn, a long piece)."""

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    window_samples = int(LID_WINDOW_SECONDS * SAMPLE_RATE)
    if len(samples) <= window_samples:
        return [samples]
    count = math.ceil(len(samples) / window_samples)
    size = math.ceil(len(samples) / count)
    return [samples[offset : offset + size] for offset in range(0, len(samples), size)]


def pool_results(results: Sequence[Optional[LidResult]], weights: Sequence[float]) -> Optional[LidResult]:
    """One result from several windows: log-probabilities summed with each window's speech seconds as weight.

    The sum is divided by the total weight before renormalising, so the pooled probability stays a
    probability of one window's kind instead of saturating at 1.0 with many windows (same argmax).
    """

    total_weight = 0.0
    accumulated = np.zeros(len(COHERE_LANGUAGE_CODES), dtype=np.float64)
    for result, weight in zip(results, weights):
        if result is None or weight <= 0.0:
            continue
        probabilities = np.array([result.probs.get(code, 0.0) for code in COHERE_LANGUAGE_CODES], dtype=np.float64)
        accumulated += float(weight) * np.log(np.clip(probabilities, 1e-12, 1.0))
        total_weight += float(weight)
    if total_weight <= 0.0:
        return None
    return _logits_to_result(accumulated / total_weight)


def _weighted_majority(languages_and_seconds: Sequence[tuple[str, float]]) -> Optional[str]:
    totals: Counter[str] = Counter()
    for language, seconds in languages_and_seconds:
        totals[language] += max(0.0, float(seconds))
    if not totals:
        return None
    # Ties go to the language listed first among the Cohere codes, so the result is deterministic.
    return max(totals, key=lambda code: (totals[code], -COHERE_LANGUAGE_CODES.index(code)))


def _is_confident(result: Optional[LidResult], seconds: float) -> bool:
    return result is not None and seconds >= LID_MIN_SPEECH_SECONDS and result.probability >= LID_MIN_CONFIDENCE


def smooth_chunk_languages(
    results: Sequence[Optional[LidResult]],
    seconds: Sequence[float],
    fallback: str = COHERE_FALLBACK_LANGUAGE,
) -> List[str]:
    """Per-chunk languages for a transcript: confident chunks keep theirs, the rest take the file majority.

    The majority is weighted by the confident chunks' seconds. With no confident chunk the majority of every
    chunk that has a result decides; with no result at all (too little speech, detection unavailable) every
    chunk gets ``fallback``.
    """

    confident = [
        (result.language, chunk_seconds)
        for result, chunk_seconds in zip(results, seconds)
        if _is_confident(result, chunk_seconds)
    ]
    majority = _weighted_majority(confident) or _weighted_majority(
        [
            (result.language, chunk_seconds)
            for result, chunk_seconds in zip(results, seconds)
            if result is not None and chunk_seconds >= LID_MIN_SPEECH_SECONDS
        ]
    )
    if majority is None:
        return [fallback for _ in results]
    return [
        result.language if _is_confident(result, chunk_seconds) else majority
        for result, chunk_seconds in zip(results, seconds)
    ]


def resolve_speaker_languages(
    results: Mapping[str, Optional[LidResult]],
    seconds: Mapping[str, float],
    fallback: str = COHERE_FALLBACK_LANGUAGE,
) -> Dict[str, tuple[str, str]]:
    """(language, source) per diarization speaker; one speaker keeps one language for the whole file.

    A speaker with enough speech and a confident result is "detected". Everyone else takes the majority of
    the detected speakers, weighted by their speech seconds ("majority"), or ``fallback`` when nobody was
    detected ("fallback").
    """

    detected = {
        speaker: result.language
        for speaker, result in results.items()
        if _is_confident(result, float(seconds.get(speaker, 0.0)))
    }
    majority = _weighted_majority([(language, float(seconds.get(speaker, 0.0))) for speaker, language in detected.items()])
    resolved: Dict[str, tuple[str, str]] = {}
    for speaker in results:
        if speaker in detected:
            resolved[speaker] = (detected[speaker], SOURCE_DETECTED)
        elif majority is not None:
            resolved[speaker] = (majority, SOURCE_MAJORITY)
        else:
            resolved[speaker] = (fallback, SOURCE_FALLBACK)
    return resolved


def turn_language(result: Optional[LidResult], seconds: float, prior: str) -> tuple[str, bool]:
    """(language, overridden) of one diarization turn whose speaker was decided ``prior``.

    The speaker's language stays the prior: only a turn of at least LID_TURN_MIN_SECONDS whose own detection
    reaches LID_TURN_OVERRIDE_CONFIDENCE for another language takes that language (a German interjection in a
    diarization cluster labelled with an English speaker, a speaker who switches for a sentence).
    """

    if (
        result is not None
        and seconds >= LID_TURN_MIN_SECONDS
        and result.probability >= LID_TURN_OVERRIDE_CONFIDENCE
        and result.language != prior
    ):
        return result.language, True
    return prior, False


def smooth_piece_languages(
    results: Sequence[Optional[LidResult]],
    spans: Sequence[tuple[float, float]],
    fallback: str = COHERE_FALLBACK_LANGUAGE,
    seconds: Optional[Sequence[float]] = None,
) -> List[str]:
    """Per-piece languages for a long transcript's speech pieces or detection units (time order).

    The file majority (confident pieces, weighted by seconds) is the prior. An anchor is a piece of at least
    LID_TURN_MIN_SECONDS with a confident result (LID_MIN_CONFIDENCE) for the majority, or with
    LID_TURN_OVERRIDE_CONFIDENCE for another language, the same bar a diarization turn needs to leave its
    speaker's language. Every other piece (short, weak, or a doubtful deviation) takes the language of the
    nearest anchor, the earlier one on a tie; without any anchor everything is the majority, without any
    result at all ``fallback``. ``seconds`` is each one's speech (a pooled unit spans pauses); without it the
    span lengths.
    """

    if seconds is None:
        seconds = [max(0.0, float(end) - float(start)) for start, end in spans]
    usable = [
        result if result is not None and piece_seconds >= LID_TURN_MIN_SECONDS else None
        for result, piece_seconds in zip(results, seconds)
    ]
    confident = [
        (result.language, piece_seconds)
        for result, piece_seconds in zip(usable, seconds)
        if result is not None and result.probability >= LID_MIN_CONFIDENCE
    ]
    majority = _weighted_majority(confident) or _weighted_majority(
        [(result.language, piece_seconds) for result, piece_seconds in zip(usable, seconds) if result is not None]
    )
    if majority is None:
        return [fallback for _ in spans]
    anchors: List[Optional[str]] = [
        result.language
        if result is not None
        and result.probability >= LID_MIN_CONFIDENCE
        and (result.language == majority or result.probability >= LID_TURN_OVERRIDE_CONFIDENCE)
        else None
        for result in usable
    ]
    if not any(anchors):
        return [majority for _ in spans]
    # The nearest anchor is the previous or the next one (pieces are in time order): two linear scans.
    previous: List[Optional[int]] = []
    last: Optional[int] = None
    for index, anchor in enumerate(anchors):
        if anchor is not None:
            last = index
        previous.append(last)
    following: List[Optional[int]] = [None] * len(anchors)
    upcoming: Optional[int] = None
    for index in range(len(anchors) - 1, -1, -1):
        if anchors[index] is not None:
            upcoming = index
        following[index] = upcoming
    languages: List[str] = []
    for index, anchor in enumerate(anchors):
        if anchor is not None:
            languages.append(anchor)
            continue
        before, after = previous[index], following[index]
        gap_before = float(spans[index][0]) - float(spans[before][1]) if before is not None else math.inf
        gap_after = float(spans[after][0]) - float(spans[index][1]) if after is not None else math.inf
        languages.append(anchors[before] if gap_before <= gap_after else anchors[after])
    return languages


def dominant_language(languages_and_seconds: Sequence[tuple[str, float]], fallback: str) -> str:
    return _weighted_majority(languages_and_seconds) or fallback


# ---------------------------------------------------------------------------
# Request orchestration (async, used by /transcribe/ and /v2/audio/process)
# ---------------------------------------------------------------------------

@dataclass
class LanguageDecision:
    """What a request ran with: one language per ASR item, the dominant one and how it was decided."""

    languages: List[str]
    language: str
    source: str
    model: Optional[str] = None
    seconds: Dict[str, float] = field(default_factory=dict)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def detection_ran(self) -> bool:
        return self.source in (SOURCE_DETECTED, SOURCE_FALLBACK) and self.model is not None

    def detection_block(self) -> Optional[Dict[str, Any]]:
        """models.asr.language_detection, only when detection ran for this request."""

        if not self.detection_ran:
            return None
        return {
            "model": self.model,
            "source": self.source,
            "languages": {code: round(value, 1) for code, value in sorted(self.seconds.items())},
        }


def unavailable_warning(message: str) -> Dict[str, Any]:
    # The text itself was decoded with the model's own language identification (submit_by_language); only the
    # labels of chunks, speakers and turns are missing.
    return {
        "code": "LANGUAGE_DETECTION_UNAVAILABLE",
        "message": f"{message[:300]} Language labels fall back to '{COHERE_FALLBACK_LANGUAGE}'.",
    }


async def detect_windows(gpu_lock: asyncio.Lock, windows: Sequence[np.ndarray]) -> List[LidResult]:
    """detect_languages over many windows, one GPU-lock hold per detection batch (detection_batch_sizes).

    Raises LanguageDetectionUnavailable while Cohere 2.0 is not the loaded ASR model.
    """

    memo = session_memory.current()
    if memo is not None:
        every = list(windows)
        return await memo.resolve("lid", [memo.key(window) for window in every],
                                  lambda positions: _detect_windows(gpu_lock, [every[index] for index in positions]))
    return await _detect_windows(gpu_lock, windows)


async def _detect_windows(gpu_lock: asyncio.Lock, windows: Sequence[np.ndarray]) -> List[LidResult]:
    items = list(windows)
    # Slices of similar lengths: the encoder pays for every batch's padding (see detect_languages).
    order = sorted(range(len(items)), key=lambda index: min(len(items[index]), NATIVE_LID_MAX_SAMPLES))
    items = [items[index] for index in order]
    # One lock hold per detection batch (LID_SLICE_WINDOWS windows, more when they are short).
    parts = await run_sliced_gpu_phase(
        gpu_lock, items, detect_languages, detection_batch_sizes([len(item) for item in items], LID_SLICE_WINDOWS)
    )
    results = [result for chunk in parts for result in chunk]
    restored: List[Optional[LidResult]] = [None] * len(results)
    for result, index in zip(results, order):
        restored[index] = result
    return restored  # type: ignore[return-value]


async def decide_item_languages(gpu_lock: asyncio.Lock, items: Sequence[np.ndarray]) -> LanguageDecision:
    """Detect the language of every ASR item (whole clip or superchunk) and smooth them over the file.

    Never raises: after any detection failure every item is labelled COHERE_FALLBACK_LANGUAGE, plus a warning.
    """

    started = time.monotonic()
    item_seconds = [len(np.asarray(item).reshape(-1)) / SAMPLE_RATE for item in items]
    windows: List[np.ndarray] = []
    owners: List[int] = []
    for index, item in enumerate(items):
        if item_seconds[index] < LID_MIN_SPEECH_SECONDS:
            continue
        for window in windows_for_item(item):
            windows.append(window)
            owners.append(index)

    warnings: List[Dict[str, Any]] = []
    item_results: List[Optional[LidResult]] = [None] * len(items)
    if windows:
        try:
            window_results = await detect_windows(gpu_lock, windows)
            for index in range(len(items)):
                mine = [(result, len(window) / SAMPLE_RATE) for result, window, owner in zip(window_results, windows, owners) if owner == index]
                if mine:
                    item_results[index] = pool_results([result for result, _ in mine], [weight for _, weight in mine])
        except Exception as exc:
            print(
                f"[WARNUNG-LID] Spracherkennung fehlgeschlagen, Sprach-Labels fallen auf "
                f"'{COHERE_FALLBACK_LANGUAGE}' zurueck: {describe_error(exc)}",
                file=sys.stderr,
            )
            warnings.append(unavailable_warning(str(exc)))
            item_results = [None] * len(items)

    return _decision_from_item_results(item_results, item_seconds, warnings, started)


def _decision_from_item_results(
    item_results: Sequence[Optional[LidResult]],
    item_seconds: Sequence[float],
    warnings: List[Dict[str, Any]],
    started: Optional[float] = None,
) -> LanguageDecision:
    """Smooth per-item results over the file and build the decision. ``started`` None: detection cost nothing."""

    languages = smooth_chunk_languages(item_results, item_seconds)
    detected = any(result is not None for result in item_results)
    seconds: Dict[str, float] = {}
    for language, value in zip(languages, item_seconds):
        seconds[language] = seconds.get(language, 0.0) + value
    decision = LanguageDecision(
        languages=languages,
        language=dominant_language(list(zip(languages, item_seconds)), COHERE_FALLBACK_LANGUAGE),
        source=SOURCE_DETECTED if detected else SOURCE_FALLBACK,
        model=configured_lid_model(),
        seconds=seconds,
        warnings=warnings,
        duration_ms=0 if started is None else round((time.monotonic() - started) * 1000),
    )
    log_decision(
        decision,
        [
            f"{result.language}:{result.probability:.2f}" if result is not None else "-"
            for result in item_results
        ],
    )
    return decision


def decide_from_transcription(items: Sequence[np.ndarray], results: Sequence[Any]) -> Optional[LanguageDecision]:
    """The decision of decide_item_languages, read from the transcription itself instead of a separate pass.

    Cohere 2.0 predicts the language token while it decodes; the step graphs keep those logits per item
    (BatchTranscriptionResult.language_logits). That saves a short clip the extra encoder pass and its own GPU
    lock hold. Returns None when any item of at least LID_MIN_SPEECH_SECONDS came back without logits (eager
    decoding, another model served the request): the caller then runs decide_item_languages.
    """

    if len(items) != len(results):
        return None
    item_seconds = [len(np.asarray(item).reshape(-1)) / SAMPLE_RATE for item in items]
    item_results: List[Optional[LidResult]] = [None] * len(items)
    for index, result in enumerate(results):
        if item_seconds[index] < LID_MIN_SPEECH_SECONDS:
            continue
        logits = getattr(result, "language_logits", None)
        if logits is None:
            return None
        logits = np.asarray(logits, dtype=np.float32).reshape(-1)
        if logits.shape[0] != len(COHERE_LANGUAGE_CODES) or not np.all(np.isfinite(logits)):
            return None
        item_results[index] = _logits_to_result(logits)
    return _decision_from_item_results(item_results, item_seconds, [])


async def decide_transcript_items(
    gpu_lock: asyncio.Lock,
    audio: np.ndarray,
    defer_single_item: bool = False,
) -> tuple[List[np.ndarray], Optional[LanguageDecision]]:
    """ASR items and their languages for a transcript with Cohere 2.0 and an effective "auto". Never raises.

    Audio up to WHOLE_AUDIO_MAX_S (or without any Silero speech) stays one item with one decision, exactly as
    decide_item_languages. A longer file is judged per speech piece instead of per superchunk: every Silero
    region of split_audio_into_superchunks is one piece (longer ones in parts of at most 30 s, cut at the
    quietest moment near the even split), every piece of at least LID_TURN_MIN_SECONDS is one detection unit
    and runs of shorter pieces are pooled into units (piece_detection_units), all units go through one batched
    detection pass, smooth_piece_languages labels them, and the same builder as WXC diarization cuts
    superchunks that never mix two languages. One language gives exactly the superchunks of
    split_audio_into_superchunks. The CPU work around the detection runs on worker threads.
    """

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    regions = await asyncio.to_thread(superchunk_speech_regions, samples)
    if regions is None:
        items = [samples]
        if defer_single_item:
            # The caller reads the label from the transcription itself (decide_from_transcription).
            return items, None
        return items, await decide_item_languages(gpu_lock, items)

    started = time.monotonic()
    model_id = configured_lid_model()
    pieces, units, windows, detectable = await asyncio.to_thread(_transcript_detection_plan, samples, regions)
    warnings: List[Dict[str, Any]] = []
    results: List[Optional[LidResult]] = [None] * len(units)
    if detectable:
        try:
            for index, result in zip(detectable, await detect_windows(gpu_lock, windows)):
                results[index] = result
        except Exception as exc:
            print(
                f"[WARNUNG-LID] Spracherkennung fehlgeschlagen, Sprach-Labels fallen auf "
                f"'{COHERE_FALLBACK_LANGUAGE}' zurueck: {describe_error(exc)}",
                file=sys.stderr,
            )
            warnings.append(unavailable_warning(str(exc)))
            results = [None] * len(units)
    del windows

    items, chunks, languages = await asyncio.to_thread(_transcript_chunks, samples, regions, pieces, units, results)
    seconds: Dict[str, float] = {}
    for (start, end), language in zip(chunks, languages):
        seconds[language] = seconds.get(language, 0.0) + (end - start)
    decision = LanguageDecision(
        languages=languages,
        language=dominant_language(list(seconds.items()), COHERE_FALLBACK_LANGUAGE),
        source=SOURCE_DETECTED if any(result is not None for result in results) else SOURCE_FALLBACK,
        model=model_id,
        seconds=seconds,
        warnings=warnings,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    log_decision(
        decision,
        [f"{result.language}:{result.probability:.2f}" if result is not None else "-" for result in results],
    )
    return items, decision


def piece_detection_units(pieces: Sequence[tuple[float, float]]) -> List[List[int]]:
    """Detection units over a long transcript's speech pieces (time order): lists of piece indices.

    A piece of at least LID_TURN_MIN_SECONDS is a unit of its own. A run of shorter pieces (choppy speech,
    dictated numbers, quick back-and-forth) is pooled, so its speech still counts: a unit grows until it holds
    LID_SHORT_POOL_SECONDS of speech or would span more than SUPERCHUNK_TARGET_S (one old superchunk, which
    was one detection window before). A pooled unit still under LID_TURN_MIN_SECONDS is not detected.
    """

    units: List[List[int]] = []
    pooling = False
    for index, (start, end) in enumerate(pieces):
        if end - start >= LID_TURN_MIN_SECONDS:
            units.append([index])
            pooling = False
            continue
        if pooling:
            unit = units[-1]
            speech = sum(pieces[k][1] - pieces[k][0] for k in unit)
            if speech < LID_SHORT_POOL_SECONDS and end - pieces[unit[0]][0] <= SUPERCHUNK_TARGET_S:
                unit.append(index)
                continue
        units.append([index])
        pooling = True
    return units


def _transcript_detection_plan(
    samples: np.ndarray,
    regions: Sequence[tuple[float, float]],
) -> tuple[List[tuple[float, float]], List[List[int]], List[np.ndarray], List[int]]:
    """(pieces, units, one window per detectable unit, the detectable unit indices). Worker thread.

    A single piece's window is a view into ``samples``; only pooled short pieces (at most
    LID_SHORT_POOL_SECONDS together) are copied.
    """

    pieces = region_pieces(regions, LID_WINDOW_SECONDS, audio=samples)
    units = piece_detection_units(pieces)
    windows: List[np.ndarray] = []
    detectable: List[int] = []
    for unit_index, unit in enumerate(units):
        if sum(pieces[k][1] - pieces[k][0] for k in unit) < LID_TURN_MIN_SECONDS:
            continue
        parts = [samples[max(0, round(pieces[k][0] * SAMPLE_RATE)) : round(pieces[k][1] * SAMPLE_RATE)] for k in unit]
        windows.append(parts[0] if len(parts) == 1 else np.concatenate(parts))
        detectable.append(unit_index)
    return pieces, units, windows, detectable


def _transcript_chunks(
    samples: np.ndarray,
    regions: Sequence[tuple[float, float]],
    pieces: Sequence[tuple[float, float]],
    units: Sequence[Sequence[int]],
    results: Sequence[Optional[LidResult]],
) -> tuple[List[np.ndarray], List[tuple[float, float]], List[str]]:
    """(ASR items, chunks, chunk languages) from the units' results. Worker thread."""

    unit_spans = [(pieces[unit[0]][0], pieces[unit[-1]][1]) for unit in units]
    unit_seconds = [sum(pieces[k][1] - pieces[k][0] for k in unit) for unit in units]
    unit_languages = smooth_piece_languages(results, unit_spans, seconds=unit_seconds)
    piece_languages: List[str] = [""] * len(pieces)
    for unit, language in zip(units, unit_languages):
        for k in unit:
            piece_languages[k] = language
    if len(set(piece_languages)) > 1:
        chunks, languages = build_language_superchunks(
            regions, [(start, end, language) for (start, end), language in zip(pieces, piece_languages)]
        )
        # A language change inside one long region leaves two touching chunks; padding both by CHUNK_PAD_S
        # would decode the speech at the seam twice (transcript mode has no word-level dedupe).
        items = padded_chunk_audio(samples, chunks, split_seams=True)
    else:
        chunks = build_superchunks(regions)
        languages = [piece_languages[0]] * len(chunks)
        items = padded_chunk_audio(samples, chunks)
    return items, chunks, languages


def log_decision(decision: LanguageDecision, confidences: Sequence[str]) -> None:
    """One line per request, therefore only in debug.log and only while debug is on."""

    g3_debug.write(
        "language_detection",
        model=decision.model,
        source=decision.source,
        language=decision.language,
        seconds={code: round(value, 1) for code, value in sorted(decision.seconds.items())},
        confidences=list(confidences),
        duration_ms=decision.duration_ms,
    )


def with_language(processing_key: tuple, language: str) -> tuple:
    return (processing_key[0], processing_key[1], processing_key[2], language, processing_key[4])


async def submit_by_language(
    batch_manager: Any,
    segments: Sequence[np.ndarray],
    processing_key: tuple,
    languages: Optional[Sequence[str]] = None,
    request_id: Optional[str] = None,
) -> List[Any]:
    """submit_job for a request whose segments carry detected languages, results back in segment order.

    As the server runs (COHERE_V2_PROMPT_DETECTED_LANGUAGE off) this is one submit_job call with the request's
    own key: the languages are labels, Cohere 2.0 decodes with its own detection. The split below runs only with
    that measured experiment switch on: a job carries one processing key and the scheduler batches only equal
    keys, so every language then becomes its own concurrent job with its own batches. ``request_id`` names the
    job (the first one when there are several, the others ``<request_id>#<n>``, so a progress probe finds all of
    them); without it every job gets a fresh token.
    """

    def token(index: int = 0) -> str:
        if not request_id:
            return uuid.uuid4().hex
        return request_id if index == 0 else f"{request_id}#{index}"

    if uses_cohere_v2_backend(str(processing_key[0])) and not COHERE_V2_PROMPT_DETECTED_LANGUAGE:
        # The labels stay the caller's; the model decodes every chunk with its own detection, as one job (the key
        # keeps the request's language: "auto" when detection ran, never a detected one).
        languages = None
    memo = session_memory.current()
    if memo is not None and not memo.asr_busy:
        labels = list(languages) if languages else None
        keys = [(memo.key(segment), labels[index] if labels else None, tuple(processing_key))
                for index, segment in enumerate(segments)]

        async def compute(positions: Sequence[int]) -> List[Any]:
            memo.asr_busy = True
            try:
                return await submit_by_language(batch_manager, [segments[index] for index in positions], processing_key,
                                                [labels[index] for index in positions] if labels else None, request_id)
            finally:
                memo.asr_busy = False

        results = await memo.resolve("asr", keys, compute)
        # Another model stood in for a failed one (fail_over_model): its text serves this request only.
        memo.forget("asr", [key for key, result in zip(keys, results)
                            if getattr(result, "model_id", None) not in (None, processing_key[0])])
        return results
    if not languages:
        return await batch_manager.submit_job(segments, token(), processing_key)
    distinct = list(dict.fromkeys(languages))
    if len(distinct) == 1:
        return await batch_manager.submit_job(segments, token(), with_language(processing_key, distinct[0]))

    groups = {language: [index for index, value in enumerate(languages) if value == language] for language in distinct}
    tasks = [
        asyncio.ensure_future(
            batch_manager.submit_job(
                [segments[index] for index in indices],
                token(position),
                with_language(processing_key, language),
            )
        )
        for position, (language, indices) in enumerate(groups.items())
    ]
    try:
        group_results = await asyncio.gather(*tasks)
    except BaseException:
        # One failed language must not leave the other jobs running for nobody.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    ordered: List[Any] = [None] * len(segments)
    for indices, results in zip(groups.values(), group_results):
        for index, result in zip(indices, results):
            ordered[index] = result
    return ordered


__all__ = [
    "LID_MAX_POOL_SECONDS",
    "LID_MIN_CONFIDENCE",
    "LID_MIN_SPEECH_SECONDS",
    "LID_SHORT_POOL_SECONDS",
    "LID_TURN_MIN_SECONDS",
    "LID_TURN_OVERRIDE_CONFIDENCE",
    "LanguageDecision",
    "LanguageDetectionUnavailable",
    "LidResult",
    "configured_lid_model",
    "decide_from_transcription",
    "detection_batch_sizes",
    "decide_item_languages",
    "decide_transcript_items",
    "detect_languages",
    "detect_windows",
    "dominant_language",
    "lid_status",
    "load_lid_model",
    "piece_detection_units",
    "pool_results",
    "resolve_speaker_languages",
    "smooth_chunk_languages",
    "smooth_piece_languages",
    "split_windows",
    "submit_by_language",
    "turn_language",
    "windows_for_item",
    "with_language",
]
