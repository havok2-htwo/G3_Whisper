"""WXC processing path for v2 diarization: transcribe-first with word alignment.

Measured motivation (see .tmp/optimize benchmarks): the diarization's exclusive partition cuts
audio into sub-word slivers that Cohere fills with subtitle hallucinations, while
~25s speech chunks transcribe clean (0 hallucination markers).  This module keeps
ASR on large Silero-derived chunks and re-attaches speakers afterwards:

  Silero VAD (batched streams) -> speech regions -> ~25s superchunks (+-250ms pad)
  -> [caller runs ASR per chunk] -> MMS_FA word timestamps -> seam dedup by word
  midpoint ownership -> word->speaker against the PR1-gated diarization skeleton ->
  sentence regroup at ASR punctuation -> iterative ReDimNet 192D verification
  (purified per-speaker cores, conservative reassignment, flags for the rest).

Heavy steps are synchronous on purpose; the v2 layer schedules them on the GPU
phase worker.  ASR itself stays in the existing batch queue.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import unicodedata
from bisect import bisect_left, bisect_right
from itertools import accumulate
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import torch

from .genesis_whisper_server_debug import describe_error
from .genesis_whisper_server_gpu import shared_gpu_lease
from . import genesis_whisper_server_session as session_memory
from .genesis_whisper_server_turn_gate import clean_segment_text
from .genesis_whisper_server_vid import EmbeddedVoiceWindow, VoiceWindow, embed_voice_windows, resolve_local_device

SAMPLE_RATE = 16000

# --- Silero segmentation (values validated on real meeting audio) ---
SILERO_WINDOW = 512                # 32ms native v5 frame
SILERO_STREAM_FRAMES = 1024        # ~32.8s per parallel stream
SILERO_THRESHOLD = 0.5
SILERO_DENSITY_WIN = 5
SILERO_MIN_DENSITY = 0.5
SILERO_MIN_REGION_MS = 200
SILERO_BRIDGE_MS = 300

SUPERCHUNK_TARGET_S = 25.0
CHUNK_PAD_S = 0.25                 # never clip a word at chunk edges
# Audio up to this length stays one ASR item (no VAD pass, no seams); above it
# the recording is cut into superchunks so the scheduler can interleave other
# requests between them instead of holding the GPU for one monolithic call.
WHOLE_AUDIO_MAX_S = 60.0
# A language piece shorter than this joins its neighbour instead of becoming its
# own chunk: inside one Silero region (_absorb_language_slivers) and across
# regions (_absorb_short_language_runs).
WXC_LANGUAGE_MIN_PIECE_S = 0.5

# --- sentence-level 192D verification (validated: words <0.6s are noise,
# sentences >=2s reach ~0.82 median cosine to their own speaker core) ---
VERIFY_MIN_SENT_S = 1.5
VERIFY_CORE_KEEP = 0.6
VERIFY_MARGIN = 0.15
VERIFY_MAX_ROUNDS = 3
VERIFY_TRIM_S = 0.25
VERIFY_TRIM_MIN_S = 1.2
SENTENCE_GAP_S = 1.5

_silero_lock = threading.Lock()
# Two instances of the stateful model, each with the lock that guards its inference (see _silero_rows): a pass over a
# long file takes seconds, and a live section or a piece of voice input (60 s at most) must not wait for its end.
SILERO_SHORT_STREAMS = 2  # ~66 s
_silero_models: dict[str, Any] = {}
_silero_inference_locks = {"short": threading.Lock(), "long": threading.Lock()}
_mms_lock = threading.Lock()
_mms_components: dict[str, Any] = {"model": None, "tokenizer": None, "aligner": None, "device": None, "dtype": None}
# MMS_FA weights on CUDA. FP16 halves the resident model (1.2 GB -> 0.6 GB) and
# the per-chunk peak; on the 10-min reference meeting all 1297 words, their order,
# speaker assignment and sentences were identical to FP32, mean deviation 0.06 ms,
# max 20 ms (one emission frame, 5 words). Emissions are cast back to FP32 for
# the CTC aligner.
MMS_CUDA_DTYPE = torch.float16


def _default_user_hub() -> Path:
    return Path.home() / ".cache" / "torch" / "hub"


def _silero_local_dir() -> Path | None:
    candidates = [
        _default_user_hub() / "snakers4_silero-vad_master",
        Path(torch.hub.get_dir()) / "snakers4_silero-vad_master",
    ]
    return next((c for c in candidates if c.is_dir()), None)


def silero_available_locally() -> bool:
    """Silero is loaded or its hub copy is on disk (no download needed to use it)."""

    return bool(_silero_models) or _silero_local_dir() is not None


def _load_silero_model(instance: str):
    with _silero_lock:
        if instance in _silero_models:
            return _silero_models[instance]
        local = _silero_local_dir()
        if local is not None:
            model, _ = torch.hub.load(str(local), "silero_vad", source="local", trust_repo=True)
        else:
            model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        model.eval()
        _silero_models[instance] = model
        print("[INFO-WXC] Silero VAD geladen.", file=sys.stderr)
        return model


def silero_frame_probs(audio: np.ndarray) -> np.ndarray:
    """Per-32ms speech probabilities via parallel Silero streams.

    Sequential per-frame calls are ~2000 python/model calls per audio minute; a
    two-hour file would take tens of minutes.  Splitting the file into ~33s
    streams and stepping them as one batch keeps Silero's recurrent state per
    stream row and reduces the loop to SILERO_STREAM_FRAMES steps total.
    """

    samples = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    n_frames = len(samples) // SILERO_WINDOW
    if n_frames == 0:
        return np.empty(0, dtype=np.float32)

    memo = session_memory.current()
    if memo is not None:
        # A growing recording: complete rows stay, the row still being filled runs again from its start.
        complete = n_frames // SILERO_STREAM_FRAMES
        rows, new = memo.grid("silero", range(complete))
        first = complete - len(new)  # rows are only ever missing at the end
        fresh = _silero_streams(samples[first * SILERO_STREAM_FRAMES * SILERO_WINDOW :],
                                n_frames - first * SILERO_STREAM_FRAMES)
        whole = fresh[: (complete - first) * SILERO_STREAM_FRAMES].reshape(-1, SILERO_STREAM_FRAMES)
        rows.put(new, whole)
        return np.concatenate([*(part.reshape(-1) for part in rows.get(slice(0, complete))), fresh[whole.size :]])
    return _silero_streams(samples, n_frames)


def _silero_streams(samples: np.ndarray, n_frames: int) -> np.ndarray:
    """Probabilities of the first ``n_frames`` frames of ``samples``, cut into streams from its start."""

    if n_frames == 0:
        return np.empty(0, dtype=np.float32)
    n_streams = (n_frames + SILERO_STREAM_FRAMES - 1) // SILERO_STREAM_FRAMES
    padded = np.zeros(n_streams * SILERO_STREAM_FRAMES * SILERO_WINDOW, dtype=np.float32)
    padded[: n_frames * SILERO_WINDOW] = samples[: n_frames * SILERO_WINDOW]
    streams = torch.from_numpy(padded).reshape(n_streams, SILERO_STREAM_FRAMES * SILERO_WINDOW)
    return _silero_rows(streams, n_frames if n_streams == 1 else SILERO_STREAM_FRAMES).reshape(-1)[:n_frames]


def _silero_rows(streams: torch.Tensor, steps: int) -> np.ndarray:
    """Probabilities (rows x SILERO_STREAM_FRAMES) of independent streams, stepped as one batch.

    Silero is causal, so one stream (a live section, any clip up to ~33 s) stops at its last real frame
    (``steps``) instead of stepping through the zero padding; the returned values are the same.
    """

    probs = np.zeros((len(streams), SILERO_STREAM_FRAMES), dtype=np.float32)
    instance = "short" if len(streams) <= SILERO_SHORT_STREAMS else "long"
    model = _load_silero_model(instance)
    # A Silero instance carries recurrent state per stream row between calls.
    # Two requests run this on different asyncio.to_thread workers, so one
    # pass at a time: interleaved steps would corrupt each other's state (or
    # fail on a mismatched batch shape).
    with _silero_inference_locks[instance]:
        model.reset_states()
        try:
            with torch.no_grad():
                for frame_index in range(steps):
                    chunk = streams[:, frame_index * SILERO_WINDOW : (frame_index + 1) * SILERO_WINDOW]
                    out = model(chunk, SAMPLE_RATE)
                    probs[:, frame_index] = out.reshape(-1).cpu().numpy()
        finally:
            model.reset_states()
    return probs


def speech_regions_from_probs(probs: np.ndarray) -> list[tuple[float, float]]:
    """User-designed density segmentation: fine grid, speech where speech is
    detected often enough; bridge small gaps, drop sub-200ms blips."""

    if probs.size == 0:
        return []
    spf = SILERO_WINDOW / SAMPLE_RATE
    voiced = (probs >= SILERO_THRESHOLD).astype(np.float32)
    kernel = np.ones(SILERO_DENSITY_WIN, dtype=np.float32) / SILERO_DENSITY_WIN
    density = np.convolve(voiced, kernel, mode="same")
    active = density >= SILERO_MIN_DENSITY

    regions: list[list[float]] = []
    index = 0
    total = len(active)
    while index < total:
        if active[index]:
            end = index
            while end < total and active[end]:
                end += 1
            regions.append([index * spf, end * spf])
            index = end
        else:
            index += 1

    bridged: list[list[float]] = []
    for region in regions:
        if bridged and region[0] - bridged[-1][1] <= SILERO_BRIDGE_MS / 1000.0:
            bridged[-1][1] = region[1]
        else:
            bridged.append(region)
    return [(a, b) for a, b in bridged if (b - a) * 1000.0 >= SILERO_MIN_REGION_MS]


def build_superchunks(regions: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    chunks: list[list[float]] = []
    for a, b in regions:
        if chunks and b - chunks[-1][0] <= SUPERCHUNK_TARGET_S:
            chunks[-1][1] = b
        else:
            chunks.append([a, b])
    return [(a, b) for a, b in chunks]


def _span_finder(starts: Sequence[float], ends: Iterable[float]) -> Callable[[float], int]:
    """moment -> index of the first span (in order of their starts) it lies in, else of the nearest one.

    Runs with every piece of a growing recording, so it must not compare every moment with every span.
    """

    # The latest end up to each span: its first value from a moment on belongs to the first span that reaches it.
    reach = list(accumulate(ends, max))

    def find(moment: float) -> int:
        begun = bisect_right(starts, moment)
        index = bisect_left(reach, moment, 0, begun)
        if index == begun:  # in none: the nearest of the last one before and the next one after
            before = moment - reach[begun - 1] if begun else float("inf")
            after = starts[begun] - moment if begun < len(starts) else float("inf")
            index = bisect_left(reach, reach[begun - 1]) if begun and before <= after else begun
        return index

    return find


def _absorb_language_slivers(pieces: list[list[Any]]) -> list[list[Any]]:
    """Fold sub-WXC_LANGUAGE_MIN_PIECE_S pieces into a neighbour of the same region.

    A turn boundary a few hundred ms inside a Silero region is diarization jitter, not a
    language change; as its own chunk it would reach Cohere as a sliver it fills
    with hallucinated text.
    """

    out: list[list[Any]] = []
    for piece in pieces:
        if out and piece[1] - piece[0] < WXC_LANGUAGE_MIN_PIECE_S:
            out[-1][1] = piece[1]
        elif len(out) == 1 and out[0][1] - out[0][0] < WXC_LANGUAGE_MIN_PIECE_S:
            out[0] = [out[0][0], piece[1], piece[2]]
        else:
            out.append(list(piece))
        if len(out) >= 2 and out[-2][2] == out[-1][2]:
            out[-2][1] = out[-1][1]
            out.pop()
    return out


def _absorb_short_language_runs(pieces: list[list[Any]]) -> list[list[Any]]:
    """Relabel a language run with under WXC_LANGUAGE_MIN_PIECE_S of speech to its nearer neighbour's language.

    _absorb_language_slivers only sees one Silero region. A whole short region of another speaker's language
    (a 0.35 s "yes" between two German regions) would otherwise become its own sub-second chunk that Cohere
    fills with hallucinated text, and it would also split the surrounding same-language speech in two. Runs
    span regions; the shortest run goes first, the neighbour with the smaller pause wins.
    """

    while True:
        runs: list[list[int]] = []
        for index, piece in enumerate(pieces):
            if runs and pieces[runs[-1][0]][2] == piece[2]:
                runs[-1][1] = index + 1
            else:
                runs.append([index, index + 1])
        if len(runs) < 2:
            return pieces
        short = [
            (sum(pieces[k][1] - pieces[k][0] for k in range(first, stop)), first, stop)
            for first, stop in runs
        ]
        short = [run for run in short if run[0] < WXC_LANGUAGE_MIN_PIECE_S]
        if not short:
            return pieces
        _, first, stop = min(short)
        gap_before = pieces[first][0] - pieces[first - 1][1] if first > 0 else float("inf")
        gap_after = pieces[stop][0] - pieces[stop - 1][1] if stop < len(pieces) else float("inf")
        language = pieces[first - 1][2] if gap_before <= gap_after else pieces[stop][2]
        for k in range(first, stop):
            pieces[k][2] = language


def build_language_superchunks(
    regions: Sequence[tuple[float, float]],
    language_spans: Sequence[tuple[float, float, str]],
) -> tuple[list[tuple[float, float]], list[str]]:
    """Superchunks that never mix two languages, plus each chunk's language, in time order.

    ``language_spans`` are labeled spans (start s, end s, language): the gated
    turns with their turn language in diarization (the speaker's language unless
    the turn's own detection overrode it), the labeled speech pieces of a long
    transcript. Every Silero region is cut where the covering span's language
    changes (speech outside any span belongs to the nearest one), pieces under
    WXC_LANGUAGE_MIN_PIECE_S fold into a neighbour, then the pieces merge to
    ~SUPERCHUNK_TARGET_S exactly like build_superchunks, but a chunk only grows
    while the language stays the same. With a single language the result equals
    build_superchunks(regions).
    """

    spans = sorted(language_spans)
    if not spans:
        chunks = build_superchunks(regions)
        return chunks, []
    find = _span_finder([start for start, _, _ in spans], [end for _, end, _ in spans])
    points = sorted({point for start, end, _ in spans for point in (start, end)})
    pieces: list[list[Any]] = []
    for region_start, region_end in regions:
        inside = points[bisect_right(points, region_start) : bisect_left(points, region_end)]
        cuts = [region_start, *inside, region_end]
        region_pieces: list[list[Any]] = []
        for start, end in zip(cuts, cuts[1:]):
            if end <= start:
                continue
            language = spans[find((start + end) / 2.0)][2]
            if region_pieces and region_pieces[-1][2] == language:
                region_pieces[-1][1] = end
            else:
                region_pieces.append([start, end, language])
        pieces.extend(_absorb_language_slivers(region_pieces))
    pieces = _absorb_short_language_runs(pieces)

    chunks: list[list[float]] = []
    languages: list[str] = []
    for start, end, language in pieces:
        if chunks and languages[-1] == language and end - chunks[-1][0] <= SUPERCHUNK_TARGET_S:
            chunks[-1][1] = end
        else:
            chunks.append([start, end])
            languages.append(language)
    return [(a, b) for a, b in chunks], languages


def padded_chunk_audio(
    audio: np.ndarray,
    chunks: Sequence[tuple[float, float]],
    *,
    split_seams: bool = False,
) -> list[np.ndarray]:
    """Each chunk's audio, CHUNK_PAD_S wider on both sides.

    ``split_seams``: towards a neighbouring chunk closer than two pads, pad only half the gap, so touching
    chunks (a language change inside one Silero region) never share audio. For callers without a word-level
    dedupe at the seams (transcript mode); WXC keeps the full pad because its alignment dedupes.
    """

    total_s = len(audio) / SAMPLE_RATE
    out = []
    for index, (a, b) in enumerate(chunks):
        pad_before = pad_after = CHUNK_PAD_S
        if split_seams:
            if index > 0:
                pad_before = min(CHUNK_PAD_S, max(0.0, a - chunks[index - 1][1]) / 2.0)
            if index + 1 < len(chunks):
                pad_after = min(CHUNK_PAD_S, max(0.0, chunks[index + 1][0] - b) / 2.0)
        pa = max(0.0, a - pad_before)
        pb = min(total_s, b + pad_after)
        out.append(np.ascontiguousarray(audio[int(pa * SAMPLE_RATE) : int(pb * SAMPLE_RATE)]))
    return out


def split_audio_into_superchunks(
    audio: np.ndarray,
    *,
    whole_audio_max_seconds: float = WHOLE_AUDIO_MAX_S,
) -> list[np.ndarray]:
    """Scheduler-visible chunks for backends that accept a whole recording.

    Cohere chunks long audio internally, but the batch scheduler only sees the
    items it is handed: a two-hour file as one item is one GPU-lock hold for
    the entire transcription, during which no live request can be served.
    Long recordings therefore take the WXC superchunk path (Silero regions
    merged to ~25s, padded 250ms); short ones stay untouched.
    """

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    regions = superchunk_speech_regions(samples, whole_audio_max_seconds=whole_audio_max_seconds)
    if regions is None:
        return [samples]
    return padded_chunk_audio(samples, build_superchunks(regions))


def superchunk_speech_regions(
    audio: np.ndarray,
    *,
    whole_audio_max_seconds: float = WHOLE_AUDIO_MAX_S,
) -> list[tuple[float, float]] | None:
    """The Silero speech regions split_audio_into_superchunks merges, or None when the audio stays one item.

    None means: short enough to be one ASR item, or Silero found no speech (never drop audio silently: the
    model then decides what the file holds). Language detection reuses the regions to label speech pieces.
    """

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(samples) <= int(whole_audio_max_seconds * SAMPLE_RATE):
        return None
    regions = speech_regions_from_probs(silero_frame_probs(samples))
    return regions or None


# A long region is split near its even cut points, at the quietest 20 ms frame within this distance, so a
# language change there does not cut through a word.
REGION_CUT_SEARCH_S = 1.0
REGION_CUT_FRAME_S = 0.02


def _quietest_moment(audio: np.ndarray, lo: float, hi: float) -> float:
    """Centre (s) of the 20 ms frame with the least energy in [lo, hi]; on a tie the one nearest the middle."""

    frame = max(1, int(REGION_CUT_FRAME_S * SAMPLE_RATE))
    first = max(0, int(lo * SAMPLE_RATE))
    last = min(len(audio), int(hi * SAMPLE_RATE))
    count = (last - first) // frame
    if count < 1:
        return (lo + hi) / 2.0
    frames = np.asarray(audio[first : first + count * frame], dtype=np.float32).reshape(count, frame)
    centres = (first + np.arange(count) * frame + frame / 2.0) / SAMPLE_RATE
    energy = np.einsum("ij,ij->i", frames, frames)
    best = int(np.lexsort((np.abs(centres - (lo + hi) / 2.0), energy))[0])
    return float(centres[best])


def region_pieces(
    regions: Sequence[tuple[float, float]],
    max_seconds: float,
    audio: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Every region as one piece, a region longer than ``max_seconds`` as parts of at most that length.

    Without ``audio`` the parts are equal. With it each cut moves to the quietest moment within
    REGION_CUT_SEARCH_S of its even position (the parts are planned REGION_CUT_SEARCH_S shorter, so they stay
    within ``max_seconds``).
    """

    pieces: list[tuple[float, float]] = []
    search = REGION_CUT_SEARCH_S if audio is not None and max_seconds > 4 * REGION_CUT_SEARCH_S else 0.0
    for start, end in regions:
        if end - start <= max_seconds:
            pieces.append((start, end))
            continue
        count = max(1, int(np.ceil((end - start) / (max_seconds - 2 * search) - 1e-9)))
        size = (end - start) / count
        cuts = [start + index * size for index in range(1, count)]
        if search:
            cuts = [_quietest_moment(audio, cut - search, cut + search) for cut in cuts]
        bounds = [start, *cuts, end]
        pieces.extend(zip(bounds, bounds[1:]))
    return pieces


# ---------------------------------------------------------------------------
# MMS_FA forced alignment
# ---------------------------------------------------------------------------

def _mms_dtype(device: torch.device) -> torch.dtype:
    return MMS_CUDA_DTYPE if device.type == "cuda" else torch.float32


def _move_mms(target_device: torch.device) -> None:
    """Move the loaded MMS_FA model to ``target_device`` (caller holds ``_mms_lock``)."""

    previous = _mms_components["device"]
    dtype = _mms_dtype(target_device)
    _mms_components["model"].to(device=target_device, dtype=dtype)
    _mms_components.update({"device": target_device, "dtype": dtype})
    # The old card keeps the weights' blocks cached until the pool is released.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print(f"[INFO-WXC] MMS_FA Alignment-Modell von '{previous}' nach '{target_device}' verschoben.", file=sys.stderr)


def apply_mms_device_setting() -> bool:
    """Admin hook: move a loaded MMS_FA model to the current ``local_gpu_device``.

    Returns True when it moved. A not yet loaded model needs nothing; its first
    load resolves the device itself.
    """

    with _mms_lock:
        if _mms_components["model"] is None:
            return False
        target_device = resolve_local_device()
        if str(_mms_components["device"]) == str(target_device):
            return False
        _move_mms(target_device)
        return True


# torch.hub caches the MMS_FA weights as <hub>/checkpoints/<url basename>; torchaudio's MMS_FA URL is
# .../mms/torchaudio/ctc_alignment_mling_uroman/model.pt. A constant, so the capability check imports nothing.
MMS_CHECKPOINT_FILE = "model.pt"


def _mms_hub_choice() -> tuple[Path, bool]:
    """(hub dir to load MMS_FA from, whether its checkpoint is already there).

    ReDimNet's loader redirects the global torch.hub dir into the model cache;
    the MMS checkpoint usually lives in the user hub. Whichever hub has the file
    wins; without one the user hub is used when it has a checkpoints folder
    (as before), else the current hub dir.
    """

    name = MMS_CHECKPOINT_FILE
    user_hub = _default_user_hub()
    current_hub = Path(torch.hub.get_dir())
    for hub in (user_hub, current_hub):
        if (hub / "checkpoints" / name).is_file():
            return hub, True
    return (user_hub if (user_hub / "checkpoints").is_dir() else current_hub), False


def mms_available_locally() -> bool:
    """MMS_FA is loaded or its checkpoint is on disk: using it downloads nothing (cheap, no model load)."""

    return _mms_components["model"] is not None or _mms_hub_choice()[1]


def _load_mms(*, allow_download: bool = True):
    with _mms_lock:
        if _mms_components["model"] is not None:
            # Follow a changed local_gpu_device instead of staying on the old card.
            target_device = resolve_local_device()
            if str(_mms_components["device"]) != str(target_device):
                _move_mms(target_device)
            return _mms_components
        # Prefer whichever hub dir has the checkpoint instead of downloading
        # 1.2GB twice (see _mms_hub_choice).
        previous_hub = torch.hub.get_dir()
        hub, present = _mms_hub_choice()
        if not present and not allow_download:
            raise RuntimeError("MMS_FA-Checkpoint fehlt lokal; ohne Download keine Wortzeiten.")
        try:
            torch.hub.set_dir(str(hub))
            from torchaudio.pipelines import MMS_FA as bundle

            # Same card as the ASR engine (local_gpu_device). torch.device("cuda")
            # would be cuda:0, which on the 3090 + 2070S box can be the other card.
            device = resolve_local_device()
            dtype = _mms_dtype(device)
            model = bundle.get_model().to(device=device, dtype=dtype)
            model.eval()
            _mms_components.update(
                {
                    "model": model,
                    "tokenizer": bundle.get_tokenizer(),
                    "aligner": bundle.get_aligner(),
                    "device": device,
                    "dtype": dtype,
                }
            )
            print(f"[INFO-WXC] MMS_FA Alignment-Modell auf '{device}' ({dtype}) geladen.", file=sys.stderr)
        finally:
            torch.hub.set_dir(previous_hub)
        return _mms_components


# MMS_FA was trained on romanized text and only knows a-z. Cyrillic and Greek are spelled with these letters, so
# their words get measured times like any other.
_ROMAN = str.maketrans({
    "ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "ı": "i",
    "а": "a", "б": "b", "в": "v", "г": "g", "ґ": "g", "д": "d", "е": "e", "є": "ye", "ж": "zh", "з": "z", "и": "i",
    "і": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ы": "y", "э": "e", "ю": "yu", "я": "ya",
    "ђ": "dj", "ј": "j", "љ": "lj", "њ": "nj", "ћ": "c", "џ": "dz",
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i", "θ": "th", "ι": "i", "κ": "k", "λ": "l",
    "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "y", "φ": "f",
    "χ": "ch", "ψ": "ps", "ω": "o",
})


def _normalize_word(word: str) -> str:
    """The word in the letters MMS_FA knows, without accents ("für" -> "fur", "їжак" -> "izhak"); "" when none is left."""

    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFD", word).lower().translate(_ROMAN))


def _is_spoken(token: str) -> bool:
    """Someone says this token: a letter, a digit or a sign with a name ("%", "€", "+"), not a dash or an ellipsis."""

    return any(char.isalnum() or char in "%‰&§@#°№" or unicodedata.category(char) in ("Sc", "Sm") for char in token)


def _spoken_seconds(token: str) -> float:
    """Rough speaking time of a token MMS_FA cannot measure: a digit takes a word ("4.500"), a letter a sound."""

    return max(0.3, sum(0.3 if char.isdigit() else 0.08 for char in token if char.isalnum()))


_SENTENCE_END_RE = re.compile(r"[.!?]$")
# "am 21. November", "der 3. Punkt": a short number with a dot counts, it does not end the sentence.
_ORDINAL_RE = re.compile(r"^\W*\d{1,2}\.$")


def _ends_sentence(token: str) -> bool:
    return _SENTENCE_END_RE.search(token) is not None and _ORDINAL_RE.match(token) is None


def alignment_bounds(chunks: Sequence[tuple[float, float]]) -> list[float]:
    """Ownership boundaries at the midpoints of the inter-chunk gaps."""

    bounds = [float("-inf")]
    for i in range(len(chunks) - 1):
        bounds.append((chunks[i][1] + chunks[i + 1][0]) / 2.0)
    bounds.append(float("inf"))
    return bounds


def align_chunk_words(
    audio: np.ndarray,
    chunks: Sequence[tuple[float, float]],
    texts: Sequence[str],
) -> list[dict[str, Any]]:
    """Word timestamps for every chunk text, deduped at seams by ownership.

    Ownership boundaries sit at the midpoints of the inter-chunk gaps, so a word
    that the +-250ms padding made audible in two neighbouring chunks is emitted
    exactly once.
    """

    return align_chunk_slice(list(range(len(chunks))), audio, chunks, texts, alignment_bounds(chunks))


def _chunk_words(
    tokens: Sequence[str],
    times: Sequence[tuple[float, float] | None],
    chunk: tuple[float, float],
    bounds: tuple[float, float],
) -> list[dict[str, Any]]:
    """The tokens of one chunk with their times, without those a neighbouring chunk owns.

    ``times`` are the measured ones, None where MMS_FA has none: numbers, signs, other scripts, a failed alignment.
    Such tokens stay in the text with a time from their surroundings and carry ``estimated``: right after the word
    before them, right before the next word when a sentence ended in between, spread over the chunk without either.
    The spare time of a gap lies at a sentence end, because the speaker may change there.
    """

    def owned(span: tuple[float, float]) -> bool:
        return bounds[0] < (span[0] + span[1]) / 2.0 <= bounds[1]

    words: list[dict[str, Any]] = []
    first = 0
    while first < len(tokens):
        measured = times[first]
        if measured is not None:
            if owned(measured):
                words.append({"t0": measured[0], "t1": measured[1], "word": tokens[first]})
            first += 1
            continue

        last = first
        while last < len(tokens) and times[last] is None:
            last += 1
        run = tokens[first:last]
        before = times[first - 1] if first else None
        after = times[last] if last < len(tokens) else None
        left = before[1] if before else min(chunk[0], after[0] if after else chunk[0])
        right = max(left, after[0] if after else chunk[1])

        # The word the run belongs to; it also decides which chunk owns the run.
        neighbour = None
        if before and not _ends_sentence(tokens[first - 1]):
            neighbour = before
        elif after and not _SENTENCE_END_RE.search(run[-1]):
            neighbour = after

        seconds = [_spoken_seconds(token) for token in run]
        need, room = sum(seconds), right - left
        scale, spare = 1.0, 0.0
        if need > room or not (before or after):
            scale, start = room / need, left
        elif neighbour and neighbour is before:
            start, spare = left, room - need if after else 0.0
        elif neighbour:
            start = right - need
        elif before and after:
            start = left + (room - need) / 2.0
        else:  # a sentence of its own at the edge of the chunk, where the speech begins or ends
            start = left if after else right - need
        for token, length in zip(run, seconds):
            span = (start, start + length * scale)
            if owned(span) or (neighbour is not None and owned(neighbour)):
                words.append({"t0": span[0], "t1": span[1], "word": token, "estimated": True})
            start = span[1]
            if spare and _SENTENCE_END_RE.search(token):
                start += spare / 2.0 if _SENTENCE_END_RE.search(run[-1]) else spare
                spare, neighbour = 0.0, None
        first = last
    return words


class MeasuredWords(NamedTuple):
    """The GPU part of the alignment of one chunk, whoever owns its words."""

    tokens: list[str]
    times: list[tuple[float, float] | None]  # None where MMS_FA has none, see _chunk_words
    complete: bool  # False: the alignment failed, another try may have times


def align_chunk_slice(
    indices: Sequence[int],
    audio: np.ndarray,
    chunks: Sequence[tuple[float, float]],
    texts: Sequence[str],
    bounds: Sequence[float],
    allow_download: bool = True,
) -> list[dict[str, Any]]:
    """Align only the chunks in ``indices``; the GPU unit of the sliced driver. Every spoken token of the texts comes
    back as a word; the ones MMS_FA cannot measure are marked ``estimated`` (see ``_chunk_words``).

    Seam ownership only needs the neighbouring chunk boundaries, so any subset
    of chunks can be aligned independently and the per-slice word lists simply
    concatenate in chunk order.
    """

    return owned_words(indices, measure_word_times(indices, audio, chunks, texts, allow_download), chunks, bounds)


def owned_words(
    indices: Sequence[int],
    measured: Sequence[MeasuredWords],
    chunks: Sequence[tuple[float, float]],
    bounds: Sequence[float],
) -> list[dict[str, Any]]:
    """The words of the chunks in ``indices``, each only from the chunk that owns it (CPU part of the alignment)."""

    return [
        word
        for index, item in zip(indices, measured)
        for word in _chunk_words(item.tokens, item.times, chunks[index], (bounds[index], bounds[index + 1]))
    ]


def measure_word_times(
    indices: Sequence[int],
    audio: np.ndarray,
    chunks: Sequence[tuple[float, float]],
    texts: Sequence[str],
    allow_download: bool = True,
) -> list[MeasuredWords]:
    """The spoken tokens of the chunks in ``indices`` with the times MMS_FA measures for them.

    ``allow_download`` False (the live speaker_turns path) raises instead of
    fetching a missing MMS_FA checkpoint under the GPU lock. Holds the
    cross-container GPU lease like every other CUDA phase, so another
    colocated GPU process never runs next to MMS_FA.
    """

    total_s = len(audio) / SAMPLE_RATE
    measured: list[MeasuredWords] = []
    with shared_gpu_lease():
        components = _load_mms() if allow_download else _load_mms(allow_download=False)
        model, tokenizer, aligner = components["model"], components["tokenizer"], components["aligner"]
        device = components["device"]
        dtype = components.get("dtype") or torch.float32

        for index in indices:
            (a, b), text = chunks[index], texts[index]
            tokens = [token for token in clean_segment_text(text).split() if _is_spoken(token)]
            times: list[tuple[float, float] | None] = [None] * len(tokens)
            complete = True
            letters = {position: norm for position, norm in enumerate(map(_normalize_word, tokens)) if norm}
            if letters:
                pa = max(0.0, a - CHUNK_PAD_S)
                pb = min(total_s, b + CHUNK_PAD_S)
                clip = torch.from_numpy(
                    np.ascontiguousarray(audio[int(pa * SAMPLE_RATE) : int(pb * SAMPLE_RATE)])
                ).unsqueeze(0).to(device=device, dtype=dtype)
                with torch.inference_mode():
                    emission, _ = model(clip)
                    emission = emission.float()
                ratio = clip.size(1) / emission.size(1)
                try:
                    spans = aligner(emission[0], tokenizer(list(letters.values())))
                except Exception as exc:  # alignment must never kill the request
                    print(f"[WARNUNG-WXC] Alignment von Chunk {index} fehlgeschlagen: {describe_error(exc)}", file=sys.stderr)
                    spans, complete = [], False
                for position, span in zip(letters, spans):
                    times[position] = (
                        pa + span[0].start * ratio / SAMPLE_RATE,
                        pa + span[-1].end * ratio / SAMPLE_RATE,
                    )
            measured.append(MeasuredWords(tokens, times, complete))
    return measured


# ---------------------------------------------------------------------------
# Word -> speaker skeleton, sentence regrouping
# ---------------------------------------------------------------------------

def assign_words_to_turns(
    words: Sequence[Mapping[str, Any]],
    gated_turns: Sequence[Mapping[str, Any]],
) -> None:
    """Give every word the speaker of the first turn its middle lies in, else of the nearest turn."""

    turns = sorted(
        ((float(turn["start_ms"]) / 1000.0, float(turn["end_ms"]) / 1000.0, str(turn["speaker_id"])) for turn in gated_turns),
        key=itemgetter(0),
    )
    find = _span_finder([start for start, _, _ in turns], [end for _, end, _ in turns])
    for word in words:
        word["speaker"] = (turns[find((word["t0"] + word["t1"]) / 2.0)][2] if turns else "") or "UNKNOWN"


def words_to_sentences(
    words: Sequence[Mapping[str, Any]],
    overlaps: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    overlap_spans = sorted(
        (float(o.get("start_ms", 0)) / 1000.0, float(o.get("end_ms", 0)) / 1000.0)
        for o in overlaps
    )
    overlap_starts = [start for start, _ in overlap_spans]
    overlap_reach = list(accumulate((end for _, end in overlap_spans), max))

    def in_overlap(a: float, b: float) -> bool:
        begun = bisect_left(overlap_starts, b)  # the ones that start before b
        return begun > 0 and overlap_reach[begun - 1] > a

    sentences: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for word in words:
        if current is not None and (
            word["speaker"] != current["speaker"]
            or word["t0"] - current["t1"] > SENTENCE_GAP_S
        ):
            sentences.append(current)
            current = None
        if current is None:
            current = {
                "t0": word["t0"],
                "t1": word["t1"],
                "speaker": word["speaker"],
                "text": word["word"],
            }
        else:
            current["t1"] = word["t1"]
            current["text"] += " " + word["word"]
        if _ends_sentence(word["word"]):
            sentences.append(current)
            current = None
    if current is not None:
        sentences.append(current)

    for sentence in sentences:
        sentence["overlap"] = in_overlap(sentence["t0"], sentence["t1"])
    return sentences


# ---------------------------------------------------------------------------
# Iterative 192D verification (purified cores)
# ---------------------------------------------------------------------------

def _loo_cosines(vectors: np.ndarray) -> np.ndarray:
    total = vectors.sum(0)
    out = np.empty(len(vectors), dtype=np.float64)
    for index in range(len(vectors)):
        centroid = total - vectors[index]
        centroid /= np.linalg.norm(centroid) + 1e-12
        out[index] = float(vectors[index] @ centroid)
    return out


def _build_cores(
    items: Sequence[tuple[Mapping[str, Any], np.ndarray]],
    labels: Sequence[str],
) -> dict[str, np.ndarray]:
    cores: dict[str, np.ndarray] = {}
    for speaker in sorted(set(labels)):
        eligible = [
            index
            for index, (unit, _) in enumerate(items)
            if labels[index] == speaker
            and not unit["overlap"]
            and (unit["t1"] - unit["t0"]) >= VERIFY_MIN_SENT_S
        ]
        if len(eligible) < 4:
            eligible = [
                index
                for index, (unit, _) in enumerate(items)
                if labels[index] == speaker and (unit["t1"] - unit["t0"]) >= 1.0
            ]
        if len(eligible) < 3:
            continue
        vectors = np.stack([items[index][1] for index in eligible])
        scores = _loo_cosines(vectors)
        keep = max(3, int(len(eligible) * VERIFY_CORE_KEEP))
        top = np.argsort(scores)[::-1][:keep]
        centroid = np.stack([items[eligible[j]][1] for j in top]).sum(0)
        cores[speaker] = centroid / np.linalg.norm(centroid)
    return cores


def plan_verification_windows(
    audio: np.ndarray,
    sentences: Sequence[dict[str, Any]],
) -> tuple[list[VoiceWindow], list[dict[str, Any]]]:
    """CPU part of verification: one 250ms-core-trimmed window per usable sentence."""

    windows: list[VoiceWindow] = []
    kept: list[dict[str, Any]] = []
    for sentence in sentences:
        a, b = sentence["t0"], sentence["t1"]
        if (b - a) >= VERIFY_TRIM_MIN_S:
            a, b = a + VERIFY_TRIM_S, b - VERIFY_TRIM_S
        clip = audio[int(a * SAMPLE_RATE) : int(b * SAMPLE_RATE)]
        if len(clip) < int(0.15 * SAMPLE_RATE):
            continue
        windows.append(
            VoiceWindow(
                audio=np.ascontiguousarray(clip),
                start_ms=round(a * 1000),
                end_ms=round(b * 1000),
                clean_duration_seconds=len(clip) / SAMPLE_RATE,
            )
        )
        kept.append(sentence)
    return windows, kept


def verify_sentences(
    audio: np.ndarray,
    sentences: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Embed sentences (250ms core trim) and conservatively fix speaker labels.

    Only clear cases are changed: non-overlap sentences >= VERIFY_MIN_SENT_S
    whose embedding matches another purified speaker core by >= VERIFY_MARGIN.
    Everything else that looks suspicious is reported as a flag so downstream
    consumers can react without this stage guessing.

    The request path runs the same three steps with the embedding sliced under
    the GPU lock (see ``plan_verification_windows`` / ``finish_verification``).
    """

    windows, kept = plan_verification_windows(audio, sentences)
    if not windows:
        return finish_verification(windows, kept, [])
    return finish_verification(windows, kept, embed_voice_windows(windows))


def finish_verification(
    windows: Sequence[VoiceWindow],
    kept: Sequence[dict[str, Any]],
    embedded: Sequence[EmbeddedVoiceWindow],
) -> dict[str, Any]:
    """CPU part of verification: purified cores, relabel rounds and flags."""

    if not windows:
        return {"applied": [], "flags": [], "rounds": 0, "sentence_count": 0}

    by_start = {item.start_ms: item.vector for item in embedded}
    items: list[tuple[dict[str, Any], np.ndarray]] = []
    for window, sentence in zip(windows, kept):
        vector = by_start.get(window.start_ms)
        if vector is not None:
            items.append((sentence, vector))

    labels = [sentence["speaker"] for sentence, _ in items]
    applied: list[dict[str, Any]] = []
    rounds_run = 0
    for round_number in range(1, VERIFY_MAX_ROUNDS + 1):
        cores = _build_cores(items, labels)
        if len(cores) < 2:
            break
        rounds_run = round_number
        changes = 0
        speakers = sorted(cores)
        for index, (sentence, vector) in enumerate(items):
            if labels[index] not in cores:
                continue
            if (sentence["t1"] - sentence["t0"]) < VERIFY_MIN_SENT_S or sentence["overlap"]:
                continue
            own = float(vector @ cores[labels[index]])
            best_other, best_sim = None, -1.0
            for other in speakers:
                if other == labels[index]:
                    continue
                similarity = float(vector @ cores[other])
                if similarity > best_sim:
                    best_other, best_sim = other, similarity
            if best_other is not None and best_sim >= own + VERIFY_MARGIN:
                applied.append(
                    {
                        "round": round_number,
                        "start_ms": round(sentence["t0"] * 1000),
                        "end_ms": round(sentence["t1"] * 1000),
                        "from": labels[index],
                        "to": best_other,
                        "own_cosine": round(own, 3),
                        "other_cosine": round(best_sim, 3),
                    }
                )
                labels[index] = best_other
                changes += 1
        if changes == 0:
            break

    flags: list[dict[str, Any]] = []
    cores = _build_cores(items, labels)
    speakers = sorted(cores)
    if len(cores) >= 2:
        for index, (sentence, vector) in enumerate(items):
            if labels[index] not in cores:
                continue
            own = float(vector @ cores[labels[index]])
            for other in speakers:
                if other == labels[index]:
                    continue
                similarity = float(vector @ cores[other])
                if similarity >= own + VERIFY_MARGIN:
                    flags.append(
                        {
                            "start_ms": round(sentence["t0"] * 1000),
                            "end_ms": round(sentence["t1"] * 1000),
                            "speaker": labels[index],
                            "suggested": other,
                            "own_cosine": round(own, 3),
                            "other_cosine": round(similarity, 3),
                            "reason": "overlap" if sentence["overlap"] else "too_short",
                        }
                    )
                    break

    for (sentence, _), label in zip(items, labels):
        if label != sentence["speaker"]:
            sentence["verified_from"] = sentence["speaker"]
            sentence["speaker"] = label

    matrix = {
        a: {b: round(float(cores[a] @ cores[b]), 3) for b in speakers}
        for a in speakers
    }
    return {
        "applied": applied,
        "flags": flags,
        "rounds": rounds_run,
        "sentence_count": len(items),
        "core_matrix": matrix,
    }
