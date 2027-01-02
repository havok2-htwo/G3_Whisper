"""Versioned multimode audio-processing API."""

from __future__ import annotations

import asyncio
import datetime
import inspect
import json
import math
import re
import sys
import time
import uuid
from bisect import bisect_left
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Mapping, Sequence

import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.datastructures import FormData, UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException, MultiPartParser

from .genesis_whisper_server_audio import get_audio_duration_seconds, load_audio_file, samples_as_they_are
from .genesis_whisper_server_auth import authorize_api_key, get_auth_store
from .genesis_whisper_server_batching import served_model_id
from .genesis_whisper_server_chunking import combine_transcription_chunks, split_audio_for_whisper
from .genesis_whisper_server_debug import describe_error
from .genesis_whisper_server_diarization_engine import (
    LOCAL_WINDOW_FILTER,
    SPEAKER_TURNS_MAX_AUDIO_S,
    compute_section_turns,
    compute_voice_parts,
    diarization_capability,
    run_local_diarization,
    section_words,
    speaker_turns_available,
)
from .genesis_whisper_server_globals import (
    COHERE_FALLBACK_LANGUAGE,
    SUPPORTED_LANGUAGE_OPTIONS,
    SUPPORTED_LANGUAGE_VALUES,
    current_settings,
    get_effective_transcription_language,
    get_local_model_backend,
    get_local_model_label,
    is_local_model_loaded,
    language_detection_applies,
    settings_lock,
    uses_parakeet_backend,
    uses_whole_audio_backend,
)
from .genesis_whisper_server_history import append_history_entry, capture_history_audio, history_audio_wanted
from .genesis_whisper_server_lid import (
    LID_MAX_POOL_SECONDS,
    LID_MIN_SPEECH_SECONDS,
    LID_TURN_MIN_SECONDS,
    SOURCE_DETECTED,
    SOURCE_FALLBACK,
    LanguageDecision,
    configured_lid_model,
    decide_from_transcription,
    decide_item_languages,
    decide_transcript_items,
    detect_windows,
    dominant_language,
    lid_status,
    log_decision,
    pool_results,
    resolve_speaker_languages,
    split_windows,
    submit_by_language,
    turn_language,
    unavailable_warning,
)
from . import genesis_whisper_server_progress as progress
from .genesis_whisper_server_gpu import (
    BACKGROUND,
    INTERACTIVE,
    LIVE,
    reset_gpu_class,
    run_blocking_gpu_phase,
    run_sliced_gpu_phase,
    set_gpu_class,
)
from .genesis_whisper_server_models import (
    ModelNotLoadedError,
    UnsupportedLanguageError,
    bind_request_model,
    current_request_model,
    default_model_id,
    model_settings,
    processing_key_for,
    route_request,
    default_model_languages,
    served_models,
    settings_snapshot as served_settings_snapshot,
    unbind_request_model,
)
from .genesis_whisper_server_repetition import (
    REPETITION_FILTER_HEADER,
    filter_repeated_patterns,
    repetition_filter_enabled,
)
from .genesis_whisper_server_speaker_matching import (
    SpeakerProfileValidationError,
    build_speaker_clouds,
    match_known_speakers,
    plan_speaker_windows,
    validate_known_speakers,
)
from .genesis_whisper_server_speaker_audio import build_unknown_speaker_audio_assets
from .genesis_whisper_server_speaker_refinement import refine_speaker_turns
from .genesis_whisper_server_segmentation import SEGMENTATION_MODEL_NAME
from . import genesis_whisper_server_session as session_memory
from .genesis_whisper_server_speaker_turns import (
    SPEAKER_TURNS_MODES,
    assign_words_to_turns as assign_section_words,
    parse_speaker_turns_request,
    speaker_turns_capability,
    turns_to_wire,
)
from .genesis_whisper_server_storage import log_transcription, normalize_settings
from .genesis_whisper_server_turn_gate import finalize_segment_text, prefilter_turns
from .genesis_whisper_server_wxc import (
    CHUNK_PAD_S,
    SAMPLE_RATE,
    WHOLE_AUDIO_MAX_S,
    align_chunk_slice,
    alignment_bounds,
    assign_words_to_turns,
    build_language_superchunks,
    build_superchunks,
    finish_verification,
    measure_word_times,
    mms_available_locally,
    owned_words,
    padded_chunk_audio,
    plan_verification_windows,
    silero_frame_probs,
    speech_regions_from_probs,
    split_audio_into_superchunks,
    words_to_sentences,
)
from .genesis_whisper_server_vid import EmbeddedVoiceWindow, VoiceWindow, embed_voice_windows, embedding_model_metadata, generate_voice_vector


V2_SCHEMA_VERSION = "2.0"
V2_REQUEST_JSON_MAX_BYTES = 16 * 1024 * 1024
V2_UPLOAD_IN_MEMORY_BYTES = 64 * 1024 * 1024  # two hours of Opus at 64 kbit/s, half an hour of WAV
V2_MODES = ("embedding", "transcript", "transcript_embedding", "diarization")
SPEAKER_REFINEMENT_MODES = {"off", "shadow", "conservative"}
MAX_EXPECTED_SPEAKERS = 64
MAX_TURN_CHUNK_SECONDS = 30.0
TURN_MERGE_GAP_MS = 250
# segment "language_source" in diarization: the segment ran in its speaker's language, or in its own turn's.
LANGUAGE_SOURCE_SPEAKER = "speaker"
LANGUAGE_SOURCE_TURN = "turn"
# Every full sort of a running recording asks for the language of every voice again; less of it is enough on the way.
LID_RUNNING_POOL_SECONDS = 10.0
SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{32,64}")  # random: whoever knows it can add to the recording


@dataclass
class V2ApiError(RuntimeError):
    status_code: int
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return self.message


class _BoundedV2MultipartParser(MultiPartParser):
    """Apply the metadata limit to text *and* file-style request parts, and keep ordinary uploads off the disk.

    Starlette's ``max_part_size`` intentionally applies only to ordinary form
    fields.  A client may nevertheless send the JSON part with a filename, in
    which case the base parser would spool the complete value before our later
    length check.  Count ``request`` bytes in the streaming callback so at most
    16 MiB ever reaches either memory or the temporary-file spool.
    """

    spool_max_size = V2_UPLOAD_IN_MEMORY_BYTES  # Starlette writes more than 1 MiB to a temporary file

    def __init__(self, *args: Any, request_part_max_bytes: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._request_part_max_bytes = request_part_max_bytes
        self._request_part_bytes = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.field_name == "request":
            self._request_part_bytes += end - start
            if self._request_part_bytes > self._request_part_max_bytes:
                raise MultiPartException("Request part exceeded maximum size of 16384KB.")
        super().on_part_data(data, start, end)


def _processing_key() -> tuple[str, str, str, str, str]:
    """The key of the model this request was routed to (route_request; the default model outside a request)."""
    return processing_key_for(current_request_model())


def _validate_object_keys(value: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise V2ApiError(
            422,
            "INVALID_REQUEST",
            f"Unbekannte Felder in {path}: {', '.join(unknown)}",
            details={"field": path},
        )


def _parse_session(value: Any, mode: str) -> dict[str, Any] | None:
    """``request.session``: this upload is the next piece of a growing recording (genesis_whisper_server_session).

    ``offset_samples``: where the piece starts in the recording (16 kHz); ``final``: the recording is complete.
    """

    if value is None:
        return None
    field = {"field": "request.session"}
    if mode != "diarization":
        raise V2ApiError(422, "INVALID_REQUEST", "session ist nur im Modus 'diarization' erlaubt.", details=field)
    if not isinstance(value, dict):
        raise V2ApiError(422, "INVALID_REQUEST", "session muss ein Objekt sein.", details=field)
    _validate_object_keys(value, {"id", "offset_samples", "final"}, "request.session")
    session_id, offset, final = value.get("id"), value.get("offset_samples", 0), value.get("final", False)
    if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
        raise V2ApiError(422, "INVALID_REQUEST", "session.id: 32 bis 64 Zeichen aus A-Z a-z 0-9 _ -.", details=field)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise V2ApiError(422, "INVALID_REQUEST", "session.offset_samples muss eine Zahl ab 0 sein.", details=field)
    if not isinstance(final, bool):
        raise V2ApiError(422, "INVALID_REQUEST", "session.final muss ein boolescher Wert sein.", details=field)
    return {"id": session_id, "offset_samples": offset, "final": final}


def _parse_request_json(raw_value: str | None) -> dict[str, Any]:
    if raw_value is None:
        raise V2ApiError(400, "INVALID_MULTIPART", "Multipart-Feld 'request' fehlt.")
    if len(raw_value.encode("utf-8")) > V2_REQUEST_JSON_MAX_BYTES:
        raise V2ApiError(413, "REQUEST_METADATA_TOO_LARGE", "Request-JSON ist groesser als 16 MiB.")
    try:
        payload = json.loads(raw_value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise V2ApiError(400, "INVALID_JSON", "Multipart-Feld 'request' enthaelt kein gueltiges JSON.") from exc
    if not isinstance(payload, dict):
        raise V2ApiError(422, "INVALID_REQUEST", "Request-JSON muss ein Objekt sein.")
    _validate_object_keys(
        payload, {"schema_version", "mode", "diarization", "language", "speaker_turns", "model", "session"}, "request"
    )
    if payload.get("schema_version") != V2_SCHEMA_VERSION:
        raise V2ApiError(422, "INVALID_REQUEST", "schema_version muss '2.0' sein.")
    mode = str(payload.get("mode") or "").strip()
    if mode not in V2_MODES:
        raise V2ApiError(422, "INVALID_REQUEST", f"Unbekannter Modus '{mode}'.")

    # Optional: one of the models this server serves (GET /v2/capabilities models[].id); without it the default model
    # runs (route_request). Which models are served is never the client's choice.
    model_value = payload.get("model")
    if model_value is not None and (not isinstance(model_value, str) or not model_value.strip()):
        raise V2ApiError(422, "INVALID_REQUEST", "model muss ein nicht-leerer String sein.", details={"field": "request.model"})
    requested_model = model_value.strip() if isinstance(model_value, str) else None

    language_value = payload.get("language")
    normalized_language: str | None = None
    if language_value is not None:
        if not isinstance(language_value, str) or not language_value.strip():
            raise V2ApiError(422, "INVALID_REQUEST", "language muss ein nicht-leerer String sein.")
        if mode == "embedding":
            raise V2ApiError(422, "INVALID_REQUEST", "language ist im Modus 'embedding' nicht erlaubt.")
        normalized_language = language_value.strip().lower()
        if normalized_language not in SUPPORTED_LANGUAGE_VALUES:
            raise V2ApiError(
                422,
                "INVALID_REQUEST",
                f"language '{normalized_language}' wird nicht unterstuetzt.",
            )

    # speaker_turns (Genesis3 docs/243 8.8): who speaks where in one section of a meeting (transcript) or in one piece
    # of voice input (transcript_embedding). Whether the server offers it at all is checked by the endpoint
    # (capabilities), the shape here. Always INVALID_REQUEST:
    # the Genesis3 client retries exactly that code once without the field.
    speaker_turns_value = payload.get("speaker_turns")
    known_section_speakers: list[dict[str, Any]] | None = None
    if speaker_turns_value is not None:
        if mode not in SPEAKER_TURNS_MODES:
            raise V2ApiError(
                422,
                "INVALID_REQUEST",
                "speaker_turns ist nur in den Modi 'transcript' und 'transcript_embedding' erlaubt.",
                details={"field": "request.speaker_turns"},
            )
        try:
            known_section_speakers = parse_speaker_turns_request(speaker_turns_value)
        except ValueError as exc:
            raise V2ApiError(422, "INVALID_REQUEST", str(exc), details={"field": "request.speaker_turns"}) from exc

    session_value = _parse_session(payload.get("session"), mode)
    diarization = payload.get("diarization")
    if mode != "diarization":
        if diarization is not None:
            raise V2ApiError(422, "INVALID_REQUEST", "diarization ist nur im Modus 'diarization' erlaubt.")
        parsed_request: dict[str, Any] = {
            "schema_version": V2_SCHEMA_VERSION,
            "mode": mode,
            "language": normalized_language,
        }
        if requested_model is not None:
            parsed_request["model"] = requested_model
        if known_section_speakers is not None:
            parsed_request["speaker_turns"] = {"known_speakers": known_section_speakers}
        return parsed_request
    if diarization is None:
        diarization = {}
    if not isinstance(diarization, dict):
        raise V2ApiError(422, "INVALID_REQUEST", "diarization muss ein Objekt sein.")
    _validate_object_keys(
        diarization,
        {
            "expected_speakers",
            "known_speakers",
            "speaker_refinement",
            "unknown_speaker_audio",
        },
        "request.diarization",
    )

    expected = diarization.get("expected_speakers")
    if expected is not None:
        if isinstance(expected, bool) or not isinstance(expected, int) or not 1 <= expected <= MAX_EXPECTED_SPEAKERS:
            raise V2ApiError(
                422,
                "INVALID_REQUEST",
                f"expected_speakers muss zwischen 1 und {MAX_EXPECTED_SPEAKERS} liegen.",
            )
    known = diarization.get("known_speakers", [])
    if not isinstance(known, list) or len(known) > MAX_EXPECTED_SPEAKERS:
        raise V2ApiError(422, "INVALID_REQUEST", "known_speakers muss eine Liste mit maximal 64 Eintraegen sein.")
    for index, profile in enumerate(known):
        if not isinstance(profile, dict):
            raise V2ApiError(422, "INVALID_REQUEST", f"known_speakers[{index}] muss ein Objekt sein.")
        _validate_object_keys(profile, {"id", "embeddings"}, f"known_speakers[{index}]")
    try:
        validate_known_speakers(known)
    except SpeakerProfileValidationError as exc:
        raise V2ApiError(422, "INVALID_REQUEST", str(exc)) from exc
    if expected is not None and len(known) > expected:
        raise V2ApiError(
            422,
            "INVALID_REQUEST",
            "expected_speakers darf nicht kleiner als die Anzahl bekannter Sprecher sein.",
        )
    speaker_refinement = diarization.get("speaker_refinement", "off")
    if not isinstance(speaker_refinement, str) or speaker_refinement not in SPEAKER_REFINEMENT_MODES:
        raise V2ApiError(
            422,
            "INVALID_REQUEST",
            "speaker_refinement muss 'off', 'shadow' oder 'conservative' sein.",
        )
    unknown_speaker_audio = diarization.get("unknown_speaker_audio", False)
    if not isinstance(unknown_speaker_audio, bool):
        raise V2ApiError(
            422,
            "INVALID_REQUEST",
            "unknown_speaker_audio muss ein boolescher Wert sein.",
        )
    return {
        "schema_version": V2_SCHEMA_VERSION,
        "mode": mode,
        "language": normalized_language,
        **({"model": requested_model} if requested_model is not None else {}),
        **({"session": session_value} if session_value is not None else {}),
        "diarization": {
            "expected_speakers": expected,
            "known_speakers": known,
            "speaker_refinement": speaker_refinement,
            "unknown_speaker_audio": unknown_speaker_audio,
        },
    }


async def _parse_multipart_parts(http_request: Request) -> tuple[FormData, StarletteUploadFile, str]:
    content_type = http_request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise V2ApiError(400, "INVALID_MULTIPART", "Content-Type muss multipart/form-data sein.")
    parser_options: dict[str, Any] = {
        "headers": http_request.headers,
        "stream": http_request.stream(),
        "max_files": 2,
        "max_fields": 2,
        "request_part_max_bytes": V2_REQUEST_JSON_MAX_BYTES,
    }
    # Starlette added ``max_part_size`` after the minimum version supported by
    # this service.  Our streaming callback independently enforces the same
    # 16 MiB bound for the JSON part, so omitting the upstream convenience
    # option on older installations does not weaken the request limit.
    if "max_part_size" in inspect.signature(MultiPartParser.__init__).parameters:
        parser_options["max_part_size"] = V2_REQUEST_JSON_MAX_BYTES
    parser = _BoundedV2MultipartParser(**parser_options)
    try:
        form = await parser.parse()
    except (MultiPartException, StarletteHTTPException) as exc:
        message = str(getattr(exc, "detail", exc)).lower()
        if "maximum size" in message or "too large" in message:
            raise V2ApiError(
                413,
                "REQUEST_METADATA_TOO_LARGE",
                "Request-JSON ist groesser als 16 MiB.",
            ) from exc
        raise V2ApiError(400, "INVALID_MULTIPART", "Multipart-Daten sind ungueltig.") from exc
    except Exception as exc:
        for pending_file in getattr(parser, "_files_to_close_on_error", ()):
            pending_file.close()
        raise V2ApiError(400, "INVALID_MULTIPART", "Multipart-Daten konnten nicht gelesen werden.") from exc

    try:
        if set(form.keys()) - {"file", "request"}:
            raise V2ApiError(422, "INVALID_REQUEST", "Unbekannte Multipart-Felder sind nicht erlaubt.")
        if len(form.getlist("file")) != 1 or len(form.getlist("request")) != 1:
            raise V2ApiError(400, "INVALID_MULTIPART", "Multipart-Felder 'file' und 'request' werden genau einmal erwartet.")

        audio_part = form.get("file")
        request_part = form.get("request")
        if not isinstance(audio_part, StarletteUploadFile):
            raise V2ApiError(400, "INVALID_MULTIPART", "Multipart-Feld 'file' fehlt oder ist keine Datei.")

        if isinstance(request_part, str):
            raw_request = request_part
        elif isinstance(request_part, StarletteUploadFile):
            metadata = await request_part.read(V2_REQUEST_JSON_MAX_BYTES + 1)
            if len(metadata) > V2_REQUEST_JSON_MAX_BYTES:
                raise V2ApiError(413, "REQUEST_METADATA_TOO_LARGE", "Request-JSON ist groesser als 16 MiB.")
            try:
                raw_request = metadata.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise V2ApiError(400, "INVALID_JSON", "Multipart-Feld 'request' ist nicht UTF-8-kodiert.") from exc
        else:
            raise V2ApiError(400, "INVALID_MULTIPART", "Multipart-Feld 'request' fehlt.")

        if len(raw_request.encode("utf-8")) > V2_REQUEST_JSON_MAX_BYTES:
            raise V2ApiError(413, "REQUEST_METADATA_TOO_LARGE", "Request-JSON ist groesser als 16 MiB.")
        return form, audio_part, raw_request
    except Exception:
        await form.close()
        raise


def _error_response(
    request_id: str,
    error: V2ApiError,
    *,
    mode: str | None = None,
    request_started: float | None = None,
) -> JSONResponse:
    error_body: dict[str, Any] = {
        "code": error.code,
        "message": error.message,
        "retryable": error.retryable,
    }
    if error.details:
        error_body["details"] = error.details
    return JSONResponse(
        status_code=error.status_code,
        headers={"X-Request-ID": request_id},
        content={
            "schema_version": V2_SCHEMA_VERSION,
            "request_id": request_id,
            "status": "failed",
            "mode": mode,
            "models": {},
            "timings_ms": (
                {"total": round((time.monotonic() - request_started) * 1000)}
                if request_started is not None
                else {}
            ),
            "result": None,
            "warnings": [],
            "error": error_body,
        },
    )


def _success_response(request_id: str, payload: dict[str, Any]) -> JSONResponse:
    return JSONResponse(
        status_code=200,
        headers={"X-Request-ID": request_id},
        content={"schema_version": V2_SCHEMA_VERSION, "request_id": request_id, **payload},
    )


def _authorize_v2_request(request: Request) -> str | None:
    """Accept a client API key (Bearer or X-API-Key) or an authenticated admin UI session.

    The shared gate does both: the same-origin admin dashboard has a protected, HTTP-only session and must not
    need a client key for the Playground, while an explicitly supplied key stays authoritative (a wrong key is
    401 even with a session), so the Playground can still validate client credentials.
    """

    return authorize_api_key(request)


def _route_request_model(parsed: Mapping[str, Any]) -> str | None:
    """The served model of this request (route_request), or None for the embedding mode without a model.

    MODEL_NOT_LOADED for a model the server does not serve, INVALID_REQUEST for an explicit language the chosen model
    (named, else the default) cannot do. Nothing is loaded here.
    """

    if parsed.get("mode") == "embedding" and not parsed.get("model"):
        return None
    try:
        return route_request(parsed.get("model"), parsed.get("language"))
    except ModelNotLoadedError as exc:
        raise V2ApiError(
            422,
            "MODEL_NOT_LOADED",
            str(exc),
            details={"field": "request.model", "loaded_models": exc.loaded},
        ) from exc
    except UnsupportedLanguageError as exc:
        raise V2ApiError(422, "INVALID_REQUEST", str(exc), details={"field": "request.language"}) from exc


def _request_processing_key(language_override: str | None) -> tuple[str, str, str, str, str]:
    """Server settings key, with the per-request language override applied.

    The batch worker groups requests by this key, so an overridden language
    simply forms its own batch group and reaches the engine unchanged.
    """

    key = _processing_key()
    if language_override:
        return (key[0], key[1], key[2], language_override, key[4])
    return key


# One GPU-lock hold of a bulk job may not exceed roughly a live request's own
# GPU time. 64 ReDimNet windows are eight batches of 8 (~0.3 s); four MMS
# alignment chunks of ~25 s are ~0.8 s on an RTX 4090.
EMBED_SLICE_WINDOWS = 64
ALIGN_SLICE_CHUNKS = 4


async def _embed_windows_sliced(request: Request, windows: Sequence[VoiceWindow]) -> list[EmbeddedVoiceWindow]:
    """Embed many windows without holding the GPU lock for the whole list."""

    async def compute(positions: Sequence[int]) -> list[EmbeddedVoiceWindow]:
        parts = await run_sliced_gpu_phase(
            request.app.state.local_gpu_lock,
            [windows[index] for index in positions],
            embed_voice_windows,
            session_memory.slice_size(EMBED_SLICE_WINDOWS),
        )
        return [item for part in parts for item in part]

    memo = session_memory.current()
    if memo is None:
        return await compute(range(len(windows)))
    keys = await asyncio.to_thread(lambda: [memo.key(window.audio) for window in windows])  # hashes the stitched ones
    known = await memo.resolve("voice", keys, compute)
    # The vector belongs to the samples; everything else to the window that asks now.
    return [
        EmbeddedVoiceWindow(
            vector=item.vector,
            start_ms=window.start_ms,
            end_ms=window.end_ms,
            clean_duration_seconds=window.clean_duration_seconds,
            quality=window.quality,
            stitched=window.stitched,
            source_spans=window.source_spans,
        )
        for window, item in zip(windows, known)
    ]


async def _extract_speaker_clouds(
    request: Request,
    audio: np.ndarray,
    standard: Sequence[Mapping[str, Any]],
    overlaps: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Speaker clouds with the ReDimNet pass sliced under the GPU lock."""

    window_plan = await asyncio.to_thread(plan_speaker_windows, audio, standard, overlaps)
    embedded_windows = await _embed_windows_sliced(request, window_plan.windows)
    return await asyncio.to_thread(build_speaker_clouds, window_plan, embedded_windows)


async def _align_words_sliced(
    request: Request,
    audio: np.ndarray,
    chunks: Sequence[tuple[float, float]],
    texts: Sequence[str],
    *,
    allow_download: bool = True,
) -> list[dict[str, Any]]:
    """Forced alignment chunk-group by chunk-group, releasing the lock in between.

    ``allow_download`` False: a missing MMS_FA checkpoint raises instead of being fetched under the GPU lock."""

    bounds = alignment_bounds(chunks)
    memo = session_memory.current()
    if memo is not None:
        # The times of a chunk depend on its samples and its text, who owns a word at a seam on the neighbours: the
        # first is remembered, the second decided anew.
        keys = [
            (max(0.0, a - CHUNK_PAD_S), min(len(audio) / SAMPLE_RATE, b + CHUNK_PAD_S), text)
            for (a, b), text in zip(chunks, texts)
        ]

        async def measure(positions: Sequence[int]) -> list[Any]:
            parts = await run_sliced_gpu_phase(
                request.app.state.local_gpu_lock,
                list(positions),
                partial(measure_word_times, allow_download=allow_download),
                session_memory.slice_size(ALIGN_SLICE_CHUNKS),
                audio,
                chunks,
                texts,
            )
            return [item for part in parts for item in part]

        measured = await memo.resolve("align", keys, measure)
        memo.forget("align", [key for key, item in zip(keys, measured) if not item.complete])
        return await asyncio.to_thread(owned_words, range(len(chunks)), measured, chunks, bounds)
    parts = await run_sliced_gpu_phase(
        request.app.state.local_gpu_lock,
        list(range(len(chunks))),
        align_chunk_slice if allow_download else partial(align_chunk_slice, allow_download=False),
        ALIGN_SLICE_CHUNKS,
        audio,
        chunks,
        texts,
        bounds,
    )
    return [word for part in parts for word in part]


def request_gpu_class(mode: str, audio_seconds: float) -> str:
    """GPU class of a /v2/audio/process request (PriorityGpuLock): interactive requests go ahead of background ones.

    Background: every diarization, and a transcript longer than WHOLE_AUDIO_MAX_S. That is the length at which
    transcript mode already stops treating the audio as one live item (one language decision, one ASR item) and
    takes the long-file path (per-piece detection, superchunks), the same limit as speaker_turns. Everything else
    answers a live request directly and is interactive: embeddings, short transcripts with their language detection
    and speaker turns.
    """

    if mode == "diarization":
        return BACKGROUND
    if mode in ("transcript", "transcript_embedding") and audio_seconds > WHOLE_AUDIO_MAX_S:
        return BACKGROUND
    return INTERACTIVE


def _language_settings(language_override: str | None) -> tuple[str, str]:
    """(model id, requested language): the request's override, else the server setting.

    Reads with defaults instead of the strict processing key, so a diarization fixture or a settings file
    without these keys never fails here before the ASR path itself has run.
    """

    settings = served_settings_snapshot()
    model_id = current_request_model() or default_model_id(settings)
    configured = str(model_settings(settings, model_id).get("transcription_language", "auto") or "auto")
    return model_id, (language_override or configured).strip().lower()


def _static_language_decision(language_override: str | None) -> LanguageDecision:
    """The language of a request that runs no detection: explicit, or the model's own "auto"."""

    model_id, language = _language_settings(language_override)
    applied = get_effective_transcription_language(model_id, language)
    return LanguageDecision(
        languages=[],
        language=applied,
        source="request" if language_override else "setting",
    )


async def _transcribe_audio(
    request: Request,
    audio: np.ndarray,
    language_override: str | None = None,
) -> tuple[str, int, int, str, LanguageDecision]:
    """(text, transcription ms, ASR items, served model, language decision).

    With Cohere 2.0 and an effective "auto" one item (up to WHOLE_AUDIO_MAX_S) gets its language label from the
    transcription itself (decide_from_transcription; a separate pass only when that carries no logits); a long file is detected per Silero speech piece in one
    batched pass and cut into superchunks that never mix two languages (decide_transcript_items). The detected
    languages are the labels; the text is decoded with the model's own detection (submit_by_language).
    """

    processing_key = _request_processing_key(language_override)
    model_id = processing_key[0]
    batch_manager = request.app.state.whisper_batch_manager
    started = time.monotonic()
    detect = language_detection_applies(model_id, processing_key[3])
    decision: LanguageDecision | None = None
    deferred = False
    if detect and uses_whole_audio_backend(model_id):
        # The language pieces decide where the superchunks are cut, so detection builds them itself.
        # A single item (up to WHOLE_AUDIO_MAX_S) comes back without a decision: its label is read from the
        # transcription below instead of a separate detection pass.
        segments, decision = await decide_transcript_items(
            request.app.state.local_gpu_lock, audio, defer_single_item=True
        )
        deferred = decision is None
    elif uses_whole_audio_backend(model_id):
        # Cohere accepts whole recordings, but a long one must still reach the
        # scheduler as chunks so live requests can run between them.
        segments = await asyncio.to_thread(split_audio_into_superchunks, audio)
    else:
        segments = await asyncio.to_thread(split_audio_for_whisper, audio)
    if decision is None and not deferred:
        if detect and segments:
            decision = await decide_item_languages(request.app.state.local_gpu_lock, segments)
        else:
            decision = _static_language_decision(language_override)
    if not segments:
        if decision is None:
            decision = await decide_item_languages(request.app.state.local_gpu_lock, segments)
        return "", 0, 0, model_id, decision
    results = await submit_by_language(
        batch_manager, segments, processing_key, (decision.languages or None) if decision else None
    )
    if decision is None:
        decision = decide_from_transcription(segments, results)
        if decision is None:
            decision = await decide_item_languages(request.app.state.local_gpu_lock, segments)
    text = combine_transcription_chunks([result.text for result in results])
    model_id = served_model_id(results, model_id)
    transcription_ms = round((time.monotonic() - started) * 1000) - decision.duration_ms
    return text, max(0, transcription_ms), len(segments), model_id, decision


def _apply_language_to_models(models: dict[str, Any], decision: LanguageDecision) -> None:
    """models.asr.language (what really ran, the dominant one) plus the detection block when detection ran."""

    asr = models.get("asr")
    if not isinstance(asr, dict):
        return
    asr["language"] = decision.language
    block = decision.detection_block()
    if block is not None:
        asr["language_detection"] = block


def _normalize_diarization_segments(items: Sequence[Mapping[str, Any]], duration_ms: int) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in items:
        speaker_id = str(item.get("speaker_id") or "").strip()
        try:
            start_ms = max(0, int(item.get("start_ms", 0)))
            end_ms = min(duration_ms, int(item.get("end_ms", 0)))
        except (TypeError, ValueError):
            continue
        if speaker_id and end_ms > start_ms:
            normalized.append({"start_ms": start_ms, "end_ms": end_ms, "speaker_id": speaker_id})
    normalized.sort(key=lambda item: (item["start_ms"], item["end_ms"], item["speaker_id"]))
    return normalized


def _merge_exclusive_turns(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for item in items:
        current = dict(item)
        if (
            merged
            and merged[-1]["speaker_id"] == current["speaker_id"]
            and str(merged[-1].get("original_speaker_id", merged[-1]["speaker_id"]))
            == str(current.get("original_speaker_id", current["speaker_id"]))
            and current["start_ms"] <= merged[-1]["end_ms"] + TURN_MERGE_GAP_MS
        ):
            merged[-1]["end_ms"] = max(merged[-1]["end_ms"], current["end_ms"])
        else:
            merged.append(current)
    return merged


def _turn_key(turn: Mapping[str, Any]) -> tuple[int, int, str]:
    return (int(turn["start_ms"]), int(turn["end_ms"]), str(turn["speaker_id"]))


@dataclass
class SpeakerLanguages:
    """Detected language per diarization label; a label without one (no cloud, no turns) gets ``default``.

    ``by_turn`` holds only the turns whose own detection overrode their speaker's language (keyed by
    start_ms, end_ms, speaker_id of the gated turn); every other turn is decoded in its speaker's language.
    """

    by_speaker: dict[str, str]
    sources: dict[str, str]
    default: str
    by_turn: dict[tuple[int, int, str], str] = field(default_factory=dict)

    def for_speaker(self, label: Any) -> str:
        return self.by_speaker.get(str(label), self.default)

    def source_for(self, label: Any) -> str:
        return self.sources.get(str(label), "majority" if self.by_speaker else SOURCE_FALLBACK)

    def for_turn(self, turn: Mapping[str, Any]) -> str:
        return self.by_turn.get(_turn_key(turn)) or self.for_speaker(turn["speaker_id"])

    def turn_source(self, turn: Mapping[str, Any]) -> str:
        return LANGUAGE_SOURCE_TURN if _turn_key(turn) in self.by_turn else LANGUAGE_SOURCE_SPEAKER

    def segment_source(self, label: Any, language: str) -> str:
        """LANGUAGE_SOURCE_TURN when a segment ran in another language than its speaker's."""

        return LANGUAGE_SOURCE_SPEAKER if language == self.for_speaker(label) else LANGUAGE_SOURCE_TURN


def _merge_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start_ms, end_ms in sorted(spans):
        if merged and start_ms <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_ms))
        else:
            merged.append((start_ms, end_ms))
    return merged


def _span_seconds(spans: Sequence[tuple[int, int]]) -> float:
    return sum(end_ms - start_ms for start_ms, end_ms in spans) / 1000.0


def _speaker_lid_spans(
    cloud: Any,
    turns: Sequence[Mapping[str, Any]],
    max_seconds: float = LID_MAX_POOL_SECONDS,
) -> list[tuple[int, int]]:
    """Up to ``max_seconds`` of one speaker: the cloud's best inlier windows first, then its longest turns.

    Inliers are the overlap-free, margin-trimmed windows that also define the speaker's voice; a stitched window
    contributes its source spans. A speaker whose cloud is too small (short contributions) is topped up from
    its exclusive turns, so even a few seconds of speech still get a language of their own.
    """

    candidates: list[tuple[int, int]] = []
    inliers = sorted(getattr(cloud, "inliers", []) or [], key=lambda item: -float(item.quality))
    for window in inliers:
        if window.source_spans:
            candidates.extend((int(a), int(b)) for a, b in window.source_spans)
        elif window.start_ms is not None and window.end_ms is not None:
            candidates.append((int(window.start_ms), int(window.end_ms)))
    candidates.extend(
        (int(turn["start_ms"]), int(turn["end_ms"]))
        for turn in sorted(turns, key=lambda item: int(item["start_ms"]) - int(item["end_ms"]))
    )
    # The budget is spent in priority order: each candidate adds only its not yet chosen audio, clipped to what
    # is left. Trimming the merged list in time order instead could drop every inlier for an early raw turn.
    chosen: list[tuple[int, int]] = []
    remaining_ms = int(max_seconds * 1000)
    for start_ms, end_ms in candidates:
        if remaining_ms <= 0:
            break
        cursor = start_ms
        for chosen_start, chosen_end in [*chosen, (end_ms, end_ms)]:
            if remaining_ms <= 0 or cursor >= end_ms:
                break
            if chosen_end <= cursor:
                continue
            gap_end = min(chosen_start, end_ms)
            if gap_end > cursor:
                take = min(gap_end - cursor, remaining_ms)
                chosen = _merge_spans([*chosen, (cursor, cursor + take)])
                remaining_ms -= take
            cursor = max(cursor, chosen_end)
    return chosen


def _spans_audio(audio: np.ndarray, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    pieces = [
        audio[max(0, round(start_ms * 16000 / 1000)) : min(len(audio), round(end_ms * 16000 / 1000))]
        for start_ms, end_ms in spans
    ]
    pieces = [piece for piece in pieces if len(piece)]
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(pieces).astype(np.float32, copy=False))


async def _detect_speaker_languages(
    request: Request,
    audio: np.ndarray,
    speaker_clouds: Mapping[str, Any],
    exclusive_turns: Sequence[Mapping[str, Any]],
    asr_turns: Sequence[Mapping[str, Any]] = (),
) -> tuple[SpeakerLanguages, LanguageDecision]:
    """One language per diarization speaker as the prior, refined per ASR turn. Never raises.

    Every speaker's pooled speech is one LID window. Weak speakers take the majority of the confident ones,
    weighted by speech seconds. Every ``asr_turns`` turn (the gated/merged turns ASR will see) of at least
    LID_TURN_MIN_SECONDS is detected on its own as well (a turn over 30 s in parts, pooled); speakers and
    turns share one batched detection pass. A turn keeps its speaker's language unless its own result reaches
    LID_TURN_OVERRIDE_CONFIDENCE for another one (turn_language): a cluster that mixes an English speaker
    with German interjections of others, or a speaker switching for a sentence.

    A ``light`` request of a growing recording asks only for voices it knows too little of. The language of the others
    is what their turns gave when they were detected: kept by the audio, never by the label, which every sort gives
    anew. Their turns since the last full sort follow with the next one, in one batch.
    """

    started = time.monotonic()
    memo = session_memory.current()
    turns_by_speaker: dict[str, list[Mapping[str, Any]]] = {}
    for turn in exclusive_turns:
        turns_by_speaker.setdefault(str(turn["speaker_id"]), []).append(turn)
    labels = sorted(set(speaker_clouds) | set(turns_by_speaker))
    speech_seconds = {
        label: _span_seconds(
            _merge_spans([(int(turn["start_ms"]), int(turn["end_ms"])) for turn in turns_by_speaker.get(label, [])])
        )
        for label in labels
    }
    # Turn windows ride in the same pass as the speakers: (turn index, window seconds) per window.
    turn_windows: list[np.ndarray] = []
    turn_owners: list[tuple[int, float]] = []
    for index, turn in enumerate(asr_turns):
        if (int(turn["end_ms"]) - int(turn["start_ms"])) / 1000.0 < LID_TURN_MIN_SECONDS:
            continue
        # A view, not a copy: on a long meeting the turns cover most of the file.
        turn_audio = audio[max(0, round(int(turn["start_ms"]) * 16)) : min(len(audio), round(int(turn["end_ms"]) * 16))]
        for window in split_windows(turn_audio):
            if len(window):
                turn_windows.append(window)
                turn_owners.append((index, len(window) / 16000.0))

    turn_detected: list[Any] = [None] * len(turn_windows)
    asked = list(range(len(turn_windows)))
    kept: dict[str, Any] = {}
    if memo is not None and memo.light:
        turn_detected = memo.known("lid", [memo.key(window) for window in turn_windows])
        heard: dict[str, list[tuple[Any, float]]] = {}
        for (index, window_seconds), result in zip(turn_owners, turn_detected):
            if result is not None:
                heard.setdefault(str(asr_turns[index]["speaker_id"]), []).append((result, window_seconds))
        for label, items in heard.items():
            if 2 * sum(seconds for _, seconds in items) >= min(LID_RUNNING_POOL_SECONDS, speech_seconds.get(label, 0.0)):
                kept[label] = pool_results([result for result, _ in items], [seconds for _, seconds in items])
        asked = [position for position, (index, _) in enumerate(turn_owners)
                 if turn_detected[position] is None and str(asr_turns[index]["speaker_id"]) not in kept]
    pooled: dict[str, np.ndarray] = {}
    for label in labels:
        if label in kept:
            continue
        spans = _speaker_lid_spans(speaker_clouds.get(label), turns_by_speaker.get(label, []),
                                   LID_MAX_POOL_SECONDS if memo is None or memo.final else LID_RUNNING_POOL_SECONDS)
        if _span_seconds(spans) >= LID_MIN_SPEECH_SECONDS:
            pooled[label] = _spans_audio(audio, spans)

    warnings: list[dict[str, Any]] = []
    results: dict[str, Any] = {label: kept.get(label) for label in labels}
    turn_results: dict[int, Any] = {}
    if pooled or turn_windows:
        try:
            windows = [*pooled.values(), *(turn_windows[position] for position in asked)]
            detected = await detect_windows(request.app.state.local_gpu_lock, windows) if windows else []
            results.update(dict(zip(pooled, detected)))
            for position, result in zip(asked, detected[len(pooled) :]):
                turn_detected[position] = result
            per_turn: dict[int, list[tuple[Any, float]]] = {}
            for (index, window_seconds), result in zip(turn_owners, turn_detected):
                per_turn.setdefault(index, []).append((result, window_seconds))
            turn_results = {
                index: pool_results([result for result, _ in items], [weight for _, weight in items])
                for index, items in per_turn.items()
            }
        except Exception as exc:
            print(
                f"[WARNUNG-LID] Sprecher-Spracherkennung fehlgeschlagen, Sprach-Labels fallen auf "
                f"'{COHERE_FALLBACK_LANGUAGE}' zurueck: {describe_error(exc)}",
                file=sys.stderr,
            )
            warnings.append(unavailable_warning(str(exc)))
            results = {label: kept.get(label) for label in labels}
            turn_results = {}

    resolved = resolve_speaker_languages(results, speech_seconds)
    by_speaker = {label: language for label, (language, _source) in resolved.items()}
    sources = {label: source for label, (_language, source) in resolved.items()}
    dominant = dominant_language(
        [(language, speech_seconds.get(label, 0.0)) for label, language in by_speaker.items()],
        COHERE_FALLBACK_LANGUAGE,
    )
    seconds: dict[str, float] = {}
    for label, language in by_speaker.items():
        seconds[language] = seconds.get(language, 0.0) + speech_seconds.get(label, 0.0)
    by_turn: dict[tuple[int, int, str], str] = {}
    overridden_log: list[str] = []
    for index, result in turn_results.items():
        turn = asr_turns[index]
        prior = by_speaker.get(str(turn["speaker_id"]), dominant)
        turn_seconds = (int(turn["end_ms"]) - int(turn["start_ms"])) / 1000.0
        language, overridden = turn_language(result, turn_seconds, prior)
        if overridden:
            by_turn[_turn_key(turn)] = language
            # The reported seconds follow what really runs: the turn's speech moves to its own language.
            seconds[prior] = max(0.0, seconds.get(prior, 0.0) - turn_seconds)
            seconds[language] = seconds.get(language, 0.0) + turn_seconds
            overridden_log.append(
                f"{turn['speaker_id']}@{int(turn['start_ms']) / 1000:.1f}s={language}:{result.probability:.2f}"
            )
    seconds = {code: value for code, value in seconds.items() if value > 0.0} or seconds
    decision = LanguageDecision(
        languages=[by_speaker[label] for label in labels],
        language=dominant_language(list(seconds.items()), dominant) if by_turn else dominant,
        source=SOURCE_DETECTED if any(result is not None for result in results.values()) else SOURCE_FALLBACK,
        model=configured_lid_model(),
        seconds=seconds,
        warnings=warnings,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    log_decision(
        decision,
        [
            f"{label}={result.language}:{result.probability:.2f}" if result is not None else f"{label}=-"
            for label, result in results.items()
        ]
        + ([f"Turns {len(turn_results)}, umgestellt {len(overridden_log)}"] if turn_results else [])
        + overridden_log,
    )
    return SpeakerLanguages(by_speaker=by_speaker, sources=sources, default=dominant, by_turn=by_turn), decision


def _turn_audio_chunks(audio: np.ndarray, start_ms: int, end_ms: int) -> list[np.ndarray]:
    sample_rate = 16000
    start_sample = max(0, round(start_ms * sample_rate / 1000))
    end_sample = min(len(audio), round(end_ms * sample_rate / 1000))
    turn_audio = np.asarray(audio[start_sample:end_sample], dtype=np.float32)
    max_samples = round(MAX_TURN_CHUNK_SECONDS * sample_rate)
    return [turn_audio[offset : offset + max_samples] for offset in range(0, len(turn_audio), max_samples) if len(turn_audio[offset : offset + max_samples])]


def _segment_has_overlap(segment: Mapping[str, Any], overlaps: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        int(overlap.get("end_ms", 0)) > int(segment["start_ms"])
        and int(overlap.get("start_ms", 0)) < int(segment["end_ms"])
        for overlap in overlaps
    )


async def _transcribe_turns(
    request: Request,
    audio: np.ndarray,
    turns: Sequence[Mapping[str, Any]],
    overlaps: Sequence[Mapping[str, Any]],
    apply_repetition_filter: bool,
    gate_enabled: bool = True,
    language_override: str | None = None,
    speaker_languages: SpeakerLanguages | None = None,
) -> tuple[list[dict[str, Any]], int, str]:
    processing_key = _request_processing_key(language_override)
    model_id = processing_key[0]
    turn_chunk_counts: list[int] = []
    prepared_chunks: list[np.ndarray] = []
    chunk_languages: list[str] | None = [] if speaker_languages is not None else None
    for turn in turns:
        chunks = _turn_audio_chunks(audio, int(turn["start_ms"]), int(turn["end_ms"]))
        turn_chunk_counts.append(len(chunks))
        prepared_chunks.extend(chunks)
        if chunk_languages is not None:
            chunk_languages.extend([speaker_languages.for_turn(turn)] * len(chunks))
    started = time.monotonic()
    batch_manager = request.app.state.whisper_batch_manager
    # Every chunk carries its language (the speaker's, or the turn's own where it overrode it); submit_by_language
    # decides whether that splits the job. Results come back in turn order.
    progress_name = _enter_asr_phase(request, len(prepared_chunks))
    batch_results = await submit_by_language(
        batch_manager, prepared_chunks, processing_key, chunk_languages, progress_name
    )
    result_index = 0
    transcript_segments: list[dict[str, Any]] = []
    for turn_index, (turn, chunk_count) in enumerate(zip(turns, turn_chunk_counts)):
        chunk_texts = [batch_results[result_index + offset].text for offset in range(chunk_count)]
        result_index += chunk_count
        text = combine_transcription_chunks(chunk_texts)
        if apply_repetition_filter:
            text = filter_repeated_patterns(text)
        disposition = None
        if gate_enabled:
            duration_ms = int(turn["end_ms"]) - int(turn["start_ms"])
            text, disposition = finalize_segment_text(text, duration_ms)
            if disposition == "drop":
                continue
        if not text:
            continue
        segment = {
            "index": turn_index,
            "start_ms": int(turn["start_ms"]),
            "end_ms": int(turn["end_ms"]),
            "diarization_speaker_id": str(
                turn.get("original_speaker_id", turn["speaker_id"])
            ),
            **(
                {"refined_diarization_speaker_id": str(turn["speaker_id"])}
                if "original_speaker_id" in turn
                else {}
            ),
            "text": text,
            "overlap": _segment_has_overlap(turn, overlaps),
        }
        if disposition == "asr_failure":
            segment["asr_failure"] = True
        if speaker_languages is not None:
            # Exactly the language this turn was decoded with.
            segment["language"] = speaker_languages.for_turn(turn)
            segment["language_source"] = speaker_languages.turn_source(turn)
        transcript_segments.append(segment)
    return transcript_segments, round((time.monotonic() - started) * 1000), served_model_id(batch_results, model_id)


async def _wxc_transcribe_segments(
    request: Request,
    audio: np.ndarray,
    gated_turns: Sequence[Mapping[str, Any]],
    overlaps: Sequence[Mapping[str, Any]],
    apply_repetition_filter: bool,
    language_override: str | None = None,
    speaker_languages: SpeakerLanguages | None = None,
    speech_probs: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any], str]:
    """Transcribe-first WXC path: large Silero chunks -> ASR -> word alignment ->
    gated speaker skeleton -> sentence-level 192D verification.

    With detected languages and more than one of them among the gated turns
    (each turn in its speaker's language unless its own detection overrode
    it), the superchunks are cut at every language change so no chunk mixes
    two languages; the languages are labels, the request stays one ASR job
    (submit_by_language). The chunk list stays
    in time order, so alignment, seams and speaker assignment see what they
    saw before. One language keeps exactly the chunking of before. A sentence
    reports the language of the chunk that owns its midpoint.

    Raises WxcNoSpeechError when Silero finds no usable speech so the caller can
    fall back to the legacy per-turn path instead of returning silence.
    """

    processing_key = _request_processing_key(language_override)
    timings: dict[str, int] = {}

    vad_started = time.monotonic()
    # The local diarization engine already ran Silero on the same audio for its window filter.
    probs = speech_probs if speech_probs is not None else await asyncio.to_thread(silero_frame_probs, audio)
    regions = await asyncio.to_thread(speech_regions_from_probs, probs)
    timings["vad"] = round((time.monotonic() - vad_started) * 1000)
    if not regions:
        raise WxcNoSpeechError("Silero fand keine Sprachregionen.")

    chunk_languages: list[str] | None = None
    language_spans = (
        [
            (
                float(turn["start_ms"]) / 1000.0,
                float(turn["end_ms"]) / 1000.0,
                speaker_languages.for_turn(turn),
            )
            for turn in gated_turns
        ]
        if speaker_languages is not None
        else []
    )
    if len({language for _, _, language in language_spans}) > 1:
        chunks, chunk_languages = await asyncio.to_thread(build_language_superchunks, regions, language_spans)
    else:
        chunks = build_superchunks(regions)
        if speaker_languages is not None:
            single = language_spans[0][2] if language_spans else speaker_languages.default
            chunk_languages = [single] * len(chunks)
    chunk_audio = padded_chunk_audio(audio, chunks)

    asr_started = time.monotonic()
    batch_manager = request.app.state.whisper_batch_manager
    progress_name = _enter_asr_phase(request, len(chunk_audio))
    results = await submit_by_language(batch_manager, chunk_audio, processing_key, chunk_languages, progress_name)
    texts = [result.text for result in results]
    # Collapse ASR repetition loops on the full chunk text, BEFORE alignment
    # splits it into words. Word-level alignment plus sentence splitting at "."
    # would otherwise scatter a loop like "So. So. So." into single-word
    # sentences, where the per-sentence filter can never see the repetition.
    if apply_repetition_filter:
        texts = await asyncio.to_thread(lambda: [filter_repeated_patterns(text) for text in texts])
    timings["transcription"] = round((time.monotonic() - asr_started) * 1000)

    align_started = time.monotonic()
    progress.enter_phase("alignment")
    words = await _align_words_sliced(request, audio, chunks, texts)
    timings["alignment"] = round((time.monotonic() - align_started) * 1000)

    def spoken_sentences() -> list[dict[str, Any]]:
        assign_words_to_turns(words, gated_turns)
        return words_to_sentences(words, overlaps)

    sentences = await asyncio.to_thread(spoken_sentences)
    bounds = alignment_bounds(chunks)

    verify_started = time.monotonic()
    progress.enter_phase("verification")
    verify_windows, verify_kept = await asyncio.to_thread(plan_verification_windows, audio, sentences)
    verify_embedded = await _embed_windows_sliced(request, verify_windows) if verify_windows else []
    verification = await asyncio.to_thread(finish_verification, verify_windows, verify_kept, verify_embedded)
    timings["verification"] = round((time.monotonic() - verify_started) * 1000)

    def to_segments() -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        for index, sentence in enumerate(sentences):
            text = sentence["text"].strip()
            if apply_repetition_filter:
                text = filter_repeated_patterns(text)
            if not text:
                continue
            segment = {
                "index": index,
                "start_ms": round(sentence["t0"] * 1000),
                "end_ms": round(sentence["t1"] * 1000),
                "diarization_speaker_id": str(sentence["speaker"]),
                "text": text,
                "overlap": bool(sentence["overlap"]),
            }
            if "verified_from" in sentence:
                segment["verified_from"] = str(sentence["verified_from"])
            if chunk_languages and speaker_languages is not None:
                language = _chunk_language_at((sentence["t0"] + sentence["t1"]) / 2.0, bounds, chunk_languages)
                segment["language"] = language
                segment["language_source"] = speaker_languages.segment_source(sentence["speaker"], language)
            segments.append(segment)
        return segments

    transcript_segments = await asyncio.to_thread(to_segments)

    speech_seconds = sum(b - a for a, b in regions)
    diagnostics = {
        "speech_regions": len(regions),
        "speech_seconds": round(speech_seconds, 1),
        "superchunks": len(chunks),
        **(
            {"superchunk_languages": {code: chunk_languages.count(code) for code in sorted(set(chunk_languages))}}
            if chunk_languages
            else {}
        ),
        "words_aligned": sum(1 for word in words if not word.get("estimated")),
        "words_estimated": sum(1 for word in words if word.get("estimated")),
        "verification": verification,
    }
    return transcript_segments, timings, diagnostics, served_model_id(results, processing_key[0])


def _chunk_language_at(moment: float, bounds: Sequence[float], chunk_languages: Sequence[str]) -> str:
    """Language of the chunk that owns ``moment`` (the seam ownership of the word alignment)."""

    return chunk_languages[bisect_left(bounds, moment, 1, len(chunk_languages)) - 1]


def _enter_asr_phase(request: Request, total_chunks: int) -> str | None:
    """Enter the tracked request's "transcription" phase (docs/254) and return the name its ASR jobs get.

    The progress comes from the batch jobs themselves: a probe counts their outstanding chunks when someone asks
    (a finished job is gone, so once seen, no job means done; before the first job registered, nothing ran yet).
    The phase waits in the ASR queue until the batch worker starts the first of its jobs (the job reports that,
    see TranscriptionJob), so queue time never counts as transcription time.
    None outside a tracked request, and the jobs keep their fresh tokens as before."""

    entry = progress.current_entry()
    if entry is None:
        return None
    batch_manager = request.app.state.whisper_batch_manager
    progress_id = entry.progress_id
    seen = False

    def probe() -> tuple[int, int]:
        nonlocal seen
        outstanding, jobs, _started = batch_manager.job_progress(progress_id)
        if jobs:
            seen = True
        elif not seen:
            return 0, total_chunks
        return max(0, total_chunks - outstanding), total_chunks

    progress.enter_phase("transcription", probe=probe)
    progress.registry.begin_queue(entry)
    return progress_id


class WxcNoSpeechError(RuntimeError):
    """Raised when the WXC path cannot find speech and the caller should fall back."""


async def _generate_embedding(request: Request, audio: np.ndarray) -> tuple[list[float], int]:
    started = time.monotonic()
    async with request.app.state.local_gpu_lock:
        vector = await run_blocking_gpu_phase(generate_voice_vector, audio)
    return vector.astype(float).tolist(), round((time.monotonic() - started) * 1000)


async def _transcribe_with_speaker_turns(
    request: Request,
    audio: np.ndarray,
    language_override: str | None,
    known_speakers: Sequence[Mapping[str, Any]],
    apply_repetition_filter: bool,
) -> tuple[str, int, str, LanguageDecision, list[dict[str, Any]] | None, dict[str, int], list[dict[str, Any]]]:
    """Transcript mode with ``speaker_turns``: (text, transcription ms, served model, language decision,
    wire turns or None, extra timings, warnings).

    The ASR job and the speaker part (seg-3.0 on the section, 1.5 s / 3 s ReDimNet windows, the turn logic) run
    concurrently; both queue on the same GPU lock, so neither holds the GPU for the other. The words get their
    times from one MMS_FA forced alignment of the transcript over the whole section (the WXC aligner), then go to
    the turn that holds their midpoint. Any failure of the speaker part keeps the transcript: turns None plus a
    warning, never an error status (the Genesis3 client then keeps the section text as one line).
    """

    timings: dict[str, int] = {}
    warnings: list[dict[str, Any]] = []
    duration_s = get_audio_duration_seconds(audio)
    if duration_s > SPEAKER_TURNS_MAX_AUDIO_S:
        text, transcription_ms, _, model_id, decision = await _transcribe_audio(request, audio, language_override)
        if apply_repetition_filter:
            text = filter_repeated_patterns(text)
        warnings.append({"code": "SPEAKER_TURNS_AUDIO_TOO_LONG", "max_seconds": SPEAKER_TURNS_MAX_AUDIO_S})
        return text, transcription_ms, model_id, decision, None, timings, warnings

    lock = request.app.state.local_gpu_lock

    async def _turns() -> tuple[list[dict[str, Any]] | None, Exception | None, int]:
        started = time.monotonic()
        try:
            found = await compute_section_turns(lock, audio, known_speakers)
            return found, None, round((time.monotonic() - started) * 1000)
        except Exception as exc:
            print(f"[WARNUNG-TURNS] speaker_turns fehlgeschlagen, Transkript bleibt: {describe_error(exc)}", file=sys.stderr)
            return None, exc, round((time.monotonic() - started) * 1000)

    (text, transcription_ms, _, model_id, decision), (turns, turns_error, turns_ms) = await asyncio.gather(
        _transcribe_audio(request, audio, language_override), _turns()
    )
    if apply_repetition_filter:
        text = filter_repeated_patterns(text)
    timings["speaker_turns"] = turns_ms
    if turns is None:
        warnings.append({"code": "SPEAKER_TURNS_UNAVAILABLE", "message": str(turns_error)[:300]})
        return text, transcription_ms, model_id, decision, None, timings, warnings

    words = await _timed_words(request, audio, text, timings, warnings)
    wire = turns_to_wire(assign_section_words(turns, words))
    return text, transcription_ms, model_id, decision, wire, timings, warnings


async def _timed_words(
    request: Request,
    audio: np.ndarray,
    text: str,
    timings: dict[str, int],
    warnings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The words of ``text`` with their times in ``audio`` (one forced alignment); [] plus a warning without them."""

    words: list[dict[str, Any]] = []
    if text.strip() and not mms_available_locally():
        # The capability is only offered with MMS_FA on disk; a request that still arrives (cached capabilities,
        # checkpoint removed since) gets turns without text instead of a 1.2 GB download under the GPU lock.
        warnings.append({"code": "SPEAKER_TURNS_WORDS_UNALIGNED", "message": "MMS_FA-Checkpoint fehlt lokal."})
    elif text.strip():
        align_started = time.monotonic()
        try:
            whole = [(0.0, get_audio_duration_seconds(audio))]
            aligned = await _align_words_sliced(request, audio, whole, [text], allow_download=False)
            words = section_words(text, aligned)
            if not words:
                warnings.append({"code": "SPEAKER_TURNS_WORDS_UNALIGNED"})
        except Exception as exc:
            print(f"[WARNUNG-TURNS] Wortzeiten fehlgeschlagen: {describe_error(exc)}", file=sys.stderr)
            warnings.append({"code": "SPEAKER_TURNS_WORDS_UNALIGNED", "message": str(exc)[:300]})
        timings["alignment"] = round((time.monotonic() - align_started) * 1000)
    return words


async def _transcribe_with_voice_parts(
    request: Request,
    audio: np.ndarray,
    language_override: str | None,
    known_speakers: Sequence[Mapping[str, Any]],
    apply_repetition_filter: bool,
) -> tuple[str, int, str, LanguageDecision, list[float] | None, list[dict[str, Any]] | None, dict[str, int],
           list[dict[str, Any]]]:
    """``transcript_embedding`` with ``speaker_turns``: (text, transcription ms, served model, language decision, print
    of the whole piece or None, wire turns or None, extra timings, warnings).

    Text and print are those of the mode without the field and never depend on the turns: whatever fails there
    leaves ``turns`` None plus a warning. The ASR job runs next to the speaker part; the words get times only when
    more than one voice was found, a piece with one voice carries its text as it is.
    """

    timings: dict[str, int] = {}
    warnings: list[dict[str, Any]] = []
    vector: list[float] | None = None

    async def whole_print() -> np.ndarray:
        nonlocal vector
        vector, timings["embedding"] = await _generate_embedding(request, audio)
        return np.asarray(vector, np.float32)

    async def _turns() -> tuple[list[dict[str, Any]] | None, Exception | None]:
        started = time.monotonic()
        try:
            if get_audio_duration_seconds(audio) > SPEAKER_TURNS_MAX_AUDIO_S:
                await whole_print()
                warnings.append({"code": "SPEAKER_TURNS_AUDIO_TOO_LONG", "max_seconds": SPEAKER_TURNS_MAX_AUDIO_S})
                return None, None
            found = await compute_voice_parts(request.app.state.local_gpu_lock, audio, known_speakers, whole_print)
            timings["speaker_turns"] = round((time.monotonic() - started) * 1000)
            return found, None
        except Exception as exc:
            if vector is not None:
                print(f"[WARNUNG-TURNS] Stimmteile fehlgeschlagen, Text und Abdruck bleiben: {describe_error(exc)}", file=sys.stderr)
                warnings.append({"code": "SPEAKER_TURNS_UNAVAILABLE", "message": str(exc)[:300]})
                return None, None
            if isinstance(exc, ValueError):  # too little speech for a print: the text is still good
                timings["embedding"] = round((time.monotonic() - started) * 1000)
                warnings.append({"code": "VOICE_EMBEDDING_UNAVAILABLE", "message": str(exc)})
                return None, None
            return None, exc

    (text, transcription_ms, _, model_id, decision), (turns, error) = await asyncio.gather(
        _transcribe_audio(request, audio, language_override), _turns()
    )
    if error is not None:
        raise error
    if apply_repetition_filter:
        text = filter_repeated_patterns(text)
    if turns is not None and len(turns) > 1:
        turns = assign_section_words(turns, await _timed_words(request, audio, text, timings, warnings))
    elif turns:
        turns = [{**turns[0], "text": text}]
    wire = None if turns is None else turns_to_wire(turns)
    return text, transcription_ms, model_id, decision, vector, wire, timings, warnings


def _record_log(
    request: Request,
    history_id: str,
    mode: str,
    model_id: str | None,
    total_duration_ms: int,
    transcription_duration_ms: int | None,
    embedding_duration_ms: int | None,
    transcript: str,
    *,
    retry_of: str | None = None,
    existing_blob_id: str | None = None,
) -> None:
    entry = {
        "history_id": history_id,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_ip": request.client.host if request.client else "unknown",
        "engine": "v2",
        "mode": mode,
        "model_id": model_id,
        "total_duration_ms": total_duration_ms,
        "transcription_duration_ms": transcription_duration_ms,
        "voice_vector_duration_ms": embedding_duration_ms,
        "transcript": transcript,
        "retry_of": retry_of,
        "retry_mode": mode if mode in {"transcript", "transcript_embedding"} else None,
    }
    append_history_entry(entry, existing_blob_id=existing_blob_id)
    log_transcription(entry)


async def _process_diarization(
    http_request: Request,
    file: UploadFile,  # unused since the diarization runs in-process (the decoded ``audio`` is used); kept for callers
    audio: np.ndarray,
    configuration: Mapping[str, Any],
    apply_repetition_filter: bool,
    gate_enabled: bool = True,
    pipeline_mode: str = "wxc",
    language_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, int], dict[str, Any], list[dict[str, Any]], str]:
    memo = session_memory.current()
    on_the_way = memo is not None and not memo.final
    # How many speakers there are (expected_speakers, every known voice at least) is a statement about the complete
    # recording: while it runs, some of them have not spoken yet and would split the voices of the others.
    expected_speakers = None if on_the_way else configuration.get("expected_speakers")
    known_speakers = list(configuration.get("known_speakers") or [])
    speaker_refinement_mode = str(configuration.get("speaker_refinement") or "off")
    include_unknown_speaker_audio = bool(configuration.get("unknown_speaker_audio", False))
    diarization_started = time.monotonic()
    min_speakers = len(known_speakers) if known_speakers and expected_speakers is None and not on_the_way else None
    speech_probs: np.ndarray | None = None
    # The diarization runs in this process; a missing seg-3.0 checkpoint is reported like an unreachable model
    # (503 MODEL_UNAVAILABLE, not retryable).
    try:
        if LOCAL_WINDOW_FILTER == "silero":
            progress.enter_phase("vad")
            speech_probs = await asyncio.to_thread(silero_frame_probs, audio)
        diarization_payload = await run_local_diarization(
            http_request.app.state.local_gpu_lock,
            audio,
            num_speakers=expected_speakers,
            min_speakers=min_speakers,
            speech_probs=speech_probs,
        )
    except RuntimeError as exc:
        raise V2ApiError(
            503,
            "MODEL_UNAVAILABLE",
            f"Lokale Diarisierung nicht verfuegbar: {exc}",
            False,
        ) from exc
    diarization_ms = round((time.monotonic() - diarization_started) * 1000)
    duration_ms = round(get_audio_duration_seconds(audio) * 1000)
    standard = _normalize_diarization_segments(diarization_payload.get("diarization", []), duration_ms)
    exclusive = _normalize_diarization_segments(diarization_payload.get("exclusive_diarization", []), duration_ms)
    overlaps = [
        {
            "start_ms": max(0, int(item.get("start_ms", 0))),
            "end_ms": min(duration_ms, int(item.get("end_ms", 0))),
            "speaker_ids": [str(value) for value in item.get("speaker_ids", [])],
        }
        for item in diarization_payload.get("overlaps", [])
        if int(item.get("end_ms", 0)) > int(item.get("start_ms", 0))
    ]

    embedding_started = time.monotonic()
    # Standard diarization preserves all speaker activity and therefore
    # defines the safe, overlap-free enrollment regions. Exclusive turns
    # remain reserved for ASR so overlapping speech is transcribed once.
    progress.enter_phase("embedding")
    speaker_clouds = await _extract_speaker_clouds(http_request, audio, standard, overlaps)
    embedding_ms = round((time.monotonic() - embedding_started) * 1000)

    refinement_diagnostics: dict[str, Any] | None = None
    effective_exclusive = exclusive
    if speaker_refinement_mode != "off":
        refinement = await asyncio.to_thread(
            refine_speaker_turns,
            speaker_refinement_mode,
            exclusive,
            standard,
            overlaps,
            speaker_clouds,
        )
        effective_exclusive = refinement.turns
        speaker_clouds = refinement.speaker_clouds
        refinement_diagnostics = refinement.diagnostics

    # Per-speaker language, decided once the speaker clouds are final and before
    # any ASR: Cohere 2.0 + an effective "auto" only. Everything else keeps its one
    # explicit (or Whisper-detected) language for the whole file.
    # The gated/merged turns ASR will see are refined per turn in the same
    # detection pass (the speaker's language stays the prior).
    if gate_enabled:
        turns, gate_diagnostics = prefilter_turns(effective_exclusive)
    else:
        turns = _merge_exclusive_turns(effective_exclusive)
        gate_diagnostics = {"enabled": False}

    speaker_languages: SpeakerLanguages | None = None
    lid_ms: int | None = None
    if language_detection_applies(*_language_settings(language_override)):
        progress.enter_phase("language_detection")
        speaker_languages, language_decision = await _detect_speaker_languages(
            http_request, audio, speaker_clouds, effective_exclusive, turns
        )
        lid_ms = language_decision.duration_ms
    else:
        language_decision = _static_language_decision(language_override)

    wxc_diagnostics: dict[str, Any] | None = None
    wxc_fallback_warning: dict[str, Any] | None = None
    extra_timings: dict[str, int] = {}
    if pipeline_mode == "wxc":
        try:
            transcript_segments, extra_timings, wxc_diagnostics, asr_model_id = (
                await _wxc_transcribe_segments(
                    http_request,
                    audio,
                    turns,
                    overlaps,
                    apply_repetition_filter,
                    language_override,
                    speaker_languages,
                    speech_probs,
                )
            )
            transcription_ms = extra_timings.get("transcription", 0)
        except WxcNoSpeechError:
            wxc_fallback_warning = {"code": "WXC_NO_SPEECH_FALLBACK"}
        except Exception as exc:
            # The legacy per-turn path is the safety net: a WXC failure must
            # degrade the result quality, never the request.
            print(f"[WARNUNG-WXC] Pipeline fehlgeschlagen, Fallback auf Turn-Pfad: {describe_error(exc)}", file=sys.stderr)
            wxc_fallback_warning = {"code": "WXC_FALLBACK", "message": str(exc)[:300]}
    if pipeline_mode != "wxc" or wxc_fallback_warning is not None:
        transcript_segments, transcription_ms, asr_model_id = await _transcribe_turns(
            http_request,
            audio,
            turns,
            overlaps,
            apply_repetition_filter,
            gate_enabled,
            language_override,
            speaker_languages,
        )

    progress.enter_phase("finishing")
    try:
        assignments, unresolved_profile_ids, unresolved_clusters = match_known_speakers(
            known_speakers,
            speaker_clouds,
        )
    except SpeakerProfileValidationError as exc:
        raise V2ApiError(422, "INVALID_REQUEST", str(exc)) from exc

    detected_speakers = sorted(speaker_clouds)
    known_ids = {str(profile["id"]) for profile in known_speakers}
    reserved_public_ids = set(known_ids)
    unmatched_public_ids: dict[str, str] = {}
    all_unmatched_labels = sorted(
        set(detected_speakers)
        | {
            str(
                segment.get(
                    "refined_diarization_speaker_id",
                    segment["diarization_speaker_id"],
                )
            )
            for segment in transcript_segments
        }
    )
    for diarization_label in all_unmatched_labels:
        if diarization_label in assignments:
            continue
        candidate = diarization_label
        if candidate in reserved_public_ids:
            base = f"unknown-{diarization_label}"
            candidate = base
            suffix = 1
            while candidate in reserved_public_ids:
                candidate = f"{base}-{suffix}"
                suffix += 1
        unmatched_public_ids[diarization_label] = candidate
        reserved_public_ids.add(candidate)

    for segment in transcript_segments:
        diarization_label = str(
            segment.get(
                "refined_diarization_speaker_id",
                segment["diarization_speaker_id"],
            )
        )
        assignment = assignments.get(diarization_label)
        if assignment:
            segment["speaker_id"] = assignment["speaker_id"]
            segment["speaker_kind"] = "known"
        elif diarization_label in unresolved_clusters:
            segment["speaker_id"] = unmatched_public_ids[diarization_label]
            segment["speaker_kind"] = "unresolved"
        else:
            segment["speaker_id"] = unmatched_public_ids[diarization_label]
            segment["speaker_kind"] = "unknown"
        # The ASR paths set the language each segment was decoded with; anything else (no detection, a WXC
        # chunk list without languages) runs in the speaker's or the request's one language.
        if speaker_languages is None:
            segment["language"] = language_decision.language
            segment["language_source"] = language_decision.source
        elif "language" not in segment:
            segment["language"] = speaker_languages.for_speaker(diarization_label)
            segment["language_source"] = LANGUAGE_SOURCE_SPEAKER

    def _speaker_language_fields(diarization_label: str) -> dict[str, str]:
        if speaker_languages is None:
            return {"language": language_decision.language, "language_source": language_decision.source}
        return {
            "language": speaker_languages.for_speaker(diarization_label),
            "language_source": speaker_languages.source_for(diarization_label),
        }

    transcript_text = " ".join(segment["text"] for segment in transcript_segments).strip()
    speaker_assignments: list[dict[str, Any]] = []
    unknown_speakers: list[dict[str, Any]] = []
    unresolved_speakers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if wxc_fallback_warning is not None:
        warnings.append(wxc_fallback_warning)
    warnings.extend(language_decision.warnings)
    unknown_audio_assets: dict[str, dict[str, Any]] = {}
    unknown_audio_ms: int | None = None
    unidentified_labels = sorted(
        speaker_id for speaker_id in detected_speakers if speaker_id not in assignments
    )
    if include_unknown_speaker_audio and unidentified_labels:
        unknown_audio_started = time.monotonic()
        try:
            unknown_audio_assets = await asyncio.to_thread(
                build_unknown_speaker_audio_assets,
                audio,
                speaker_clouds,
                unidentified_labels,
                effective_exclusive,
            )
        except (RuntimeError, ValueError):
            warnings.append({"code": "UNKNOWN_SPEAKER_AUDIO_ENCODING_FAILED"})
        unknown_audio_ms = round((time.monotonic() - unknown_audio_started) * 1000)

    for diarization_label in detected_speakers:
        cloud = speaker_clouds[diarization_label]
        assignment = assignments.get(diarization_label)
        if assignment:
            speaker_assignments.append(
                {
                    "diarization_speaker_id": diarization_label,
                    "speaker_id": assignment["speaker_id"],
                    "kind": "known",
                    "embedding_status": cloud.status,
                    **{key: value for key, value in assignment.items() if key != "speaker_id"},
                    **_speaker_language_fields(diarization_label),
                }
            )
            if cloud.status != "ready":
                # The identity was accepted under the stricter imperfect-cluster bar;
                # keep the audio-quality caveat visible instead of hiding it behind a
                # confident "known" label.
                warnings.append(
                    {
                        "code": "KNOWN_SPEAKER_IMPERFECT_CLUSTER",
                        "speaker_id": assignment["speaker_id"],
                        "diarization_speaker_id": diarization_label,
                        "status": cloud.status,
                    }
                )
            continue
        unresolved_match = unresolved_clusters.get(diarization_label)
        speaker_kind = "unresolved" if unresolved_match else "unknown"
        speaker_assignments.append(
            {
                "diarization_speaker_id": diarization_label,
                "speaker_id": unmatched_public_ids[diarization_label],
                "kind": speaker_kind,
                "embedding_status": cloud.status,
                "cosine_similarity": None,
                **(unresolved_match or {}),
                **_speaker_language_fields(diarization_label),
            }
        )
        # A running recording sends all of this again with every piece: one vector per voice is enough until the end.
        public_embeddings = await asyncio.to_thread(cloud.public_embeddings, *((0,) if on_the_way else ()))
        public_speaker = {
            "speaker_id": unmatched_public_ids[diarization_label],
            "diarization_speaker_id": diarization_label,
            "speaker_kind": speaker_kind,
            "embedding_status": cloud.status,
            "embeddings": public_embeddings,
            "embeddings_truncated": len(cloud.inliers) > max(0, len(public_embeddings) - 1),
            "candidate_count": cloud.candidate_count,
            "retained_count": len(cloud.inlier_indices),
            "discarded_outliers": cloud.discarded_outliers,
            "purity": round(cloud.purity, 6) if cloud.purity is not None else None,
            **(unresolved_match or {}),
        }
        if diarization_label in unknown_audio_assets:
            public_speaker["audio"] = unknown_audio_assets[diarization_label]
        if unresolved_match:
            unresolved_speakers.append(public_speaker)
        else:
            unknown_speakers.append(public_speaker)
        if cloud.status != "ready":
            warnings.append(
                {
                    "code": "SPEAKER_EMBEDDING_QUALITY",
                    "speaker_id": diarization_label,
                    "status": cloud.status,
                }
            )

    if include_unknown_speaker_audio and unidentified_labels and not any(
        warning.get("code") == "UNKNOWN_SPEAKER_AUDIO_ENCODING_FAILED" for warning in warnings
    ):
        unavailable_audio_ids = [
            unmatched_public_ids[speaker_id]
            for speaker_id in unidentified_labels
            if speaker_id not in unknown_audio_assets
        ]
        if unavailable_audio_ids:
            warnings.append(
                {
                    "code": "UNKNOWN_SPEAKER_AUDIO_UNAVAILABLE",
                    "speaker_ids": unavailable_audio_ids,
                }
            )

    if unresolved_profile_ids:
        warnings.append(
            {
                "code": "KNOWN_SPEAKERS_UNRESOLVED",
                "speaker_ids": unresolved_profile_ids,
            }
        )
    if expected_speakers is not None and len(detected_speakers) != expected_speakers:
        warnings.append(
            {
                "code": "EXPECTED_SPEAKER_COUNT_MISMATCH",
                "expected": expected_speakers,
                "detected": len(detected_speakers),
            }
        )

    result = {
        "transcript": {"text": transcript_text, "language": language_decision.language, "segments": transcript_segments},
        "speaker_counts": {
            "expected": expected_speakers,
            "detected": len(detected_speakers),
            "known_provided": len(known_speakers),
            "known_assigned": len(assignments),
            "unknown": len(unknown_speakers),
            "unresolved": len(unresolved_speakers),
        },
        "speaker_assignments": speaker_assignments,
        "unknown_speakers": unknown_speakers,
        "unresolved_speakers": unresolved_speakers,
        "unresolved_known_speakers": unresolved_profile_ids,
    }
    if refinement_diagnostics is not None:
        result["speaker_refinement"] = refinement_diagnostics
    result["turn_gate"] = gate_diagnostics
    if wxc_diagnostics is not None:
        result["speaker_verification"] = wxc_diagnostics.pop("verification", None)
        result["chunking"] = wxc_diagnostics
    timings = {
        "diarization": diarization_ms,
        "transcription": transcription_ms,
        "embedding": embedding_ms,
        **extra_timings,
    }
    if refinement_diagnostics is not None:
        timings["speaker_refinement"] = int(refinement_diagnostics["processing_ms"])
    if unknown_audio_ms is not None:
        timings["unknown_speaker_audio"] = unknown_audio_ms
    if lid_ms is not None:
        timings["language_detection"] = lid_ms
    models = {
        "asr": {"id": asr_model_id},
        "diarization": diarization_payload.get("model") or {},
        "embedding": embedding_model_metadata(),
    }
    _apply_language_to_models(models, language_decision)
    return result, timings, models, warnings, transcript_text


async def _enter_session(wanted: Mapping[str, Any], owner: str | None, audio: np.ndarray) -> session_memory.Session:
    """The locked session of ``request.session`` with the uploaded piece appended."""

    if wanted["offset_samples"] + len(audio) > session_memory.MAX_SESSION_SECONDS * SAMPLE_RATE:
        raise V2ApiError(413, "SESSION_TOO_LONG", "Die Aufnahme ist fuer eine Sitzung zu lang.")
    try:
        return await session_memory.registry.enter(wanted["id"], owner, wanted["offset_samples"], audio, wanted["final"])
    except session_memory.SessionGap as exc:
        # Not retryable as it is: the client goes on at ``samples``, 0 = from the start.
        raise V2ApiError(409, "SESSION_GAP", str(exc), details={"samples": exc.samples}) from exc
    except session_memory.SessionLimit as exc:
        raise V2ApiError(503, "SESSION_LIMIT", "Zu viele Aufnahmen laufen gleichzeitig.", True) from exc


def _session_answer(session: session_memory.Session, final: bool) -> dict[str, Any]:
    """The ``session`` block of a complete answer: where the client goes on, and what the answer cost."""

    memo = session.memo
    memo.end_step()
    block = {"id": session.id, "samples": memo.samples, "final": final, "new_ms": round(session.new_seconds * 1000),
             "light": memo.light, "computed": dict(memo.fresh), "remembered": dict(memo.reused),
             "bytes": memo.size_bytes()}
    session.computed, session.finished = memo.samples, final
    return block


def create_v2_capabilities_api(app: FastAPI) -> FastAPI:
    @app.get("/v2/capabilities")
    async def capabilities_v2():
        with settings_lock:
            settings_snapshot = current_settings.copy()
        settings_snapshot = normalize_settings(settings_snapshot)
        model_id = settings_snapshot["local_model"]
        configured_language = settings_snapshot["transcription_language"]
        detection = lid_status()
        return {
            "schema_version": V2_SCHEMA_VERSION,
            "service": "asr",
            # The default model (every request without request.model), as before.
            "model": {
                "id": model_id,
                "label": get_local_model_label(model_id),
                "backend": get_local_model_backend(model_id),
                "loaded": is_local_model_loaded(model_id),
            },
            # Every model this server serves, default first (default: true). A request may name one in request.model;
            # languages = the explicit languages that model can transcribe.
            "models": served_models(settings_snapshot),
            "language": {
                "configured": configured_language,
                "effective": get_effective_transcription_language(model_id, configured_language),
                "applied": not uses_parakeet_backend(model_id),
                # model is null while the configured ASR model is not Cohere 2.0: nothing detects languages then.
                "detection": {
                    "enabled": settings_snapshot["cohere_language_detection"] is True,
                    "model": detection["model"],
                    "loaded": detection["loaded"],
                },
                # The languages a request without request.model may send: "auto" plus the default model's languages
                # (Cohere Transcribe has no uk). Per-model lists are in models[].languages.
                "options": ["auto", *default_model_languages(settings_snapshot)],
            },
            "modes": list(V2_MODES),
            "embedding": {"id": embedding_model_metadata()["id"]},
            # engine is always "local" (kept for clients that read it); configured = seg-3.0 checkpoint usable.
            "diarization": diarization_capability(),
            # Genesis3 docs/243 8.8: offered only while the switch is on and the seg-3.0 checkpoint is usable.
            "speaker_turns": speaker_turns_capability(speaker_turns_available()),
            # Genesis3 docs/254: X-Progress-ID on the POST, then GET /v2/progress/{id} while it runs.
            "progress": progress.capability(),
            # A diarization request may carry one piece of a growing recording (request.session).
            "session": session_memory.capability(),
        }

    return app


def create_v2_api(app: FastAPI) -> FastAPI:
    @app.post(
        "/v2/audio/process",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file", "request"],
                            "properties": {
                                "file": {"type": "string", "format": "binary"},
                                "request": {
                                    "type": "string",
                                    "description": "UTF-8 JSON object with schema_version 2.0 and mode (max. 16 MiB).",
                                },
                            },
                        },
                        "encoding": {"request": {"contentType": "application/json"}},
                    }
                },
            }
        },
    )
    async def process_audio_v2(http_request: Request):
        request_id = uuid.uuid4().hex
        request_started = time.monotonic()
        form_data: FormData | None = None
        mode: str | None = None
        progress_entry: progress.ProgressEntry | None = None
        progress_token = None
        gpu_class_token = None
        progress_status = "failed"
        request_model_token = None
        session: session_memory.Session | None = None
        session_token = None
        try:
            try:
                api_key_id = _authorize_v2_request(http_request)
            except HTTPException as exc:
                raise V2ApiError(exc.status_code, "INVALID_API_KEY", str(exc.detail), False) from exc
            # docs/254: a client-chosen X-Progress-ID makes this request pollable under GET /v2/progress/{id}
            # (same key only). A missing, malformed or busy id just means no progress, never an error.
            progress_entry = progress.registry.start(
                http_request.headers.get(progress.PROGRESS_HEADER, "").strip(), api_key_id
            )
            progress_token = progress.bind(progress_entry)
            form_data, file, request_json = await _parse_multipart_parts(http_request)
            parsed = _parse_request_json(request_json)
            mode = parsed["mode"]
            # Every ASR job of this request (also in its tasks and threads) runs on this served model.
            request_model_token = bind_request_model(_route_request_model(parsed))
            if progress_entry is not None:
                progress.registry.set_mode(progress_entry, mode)
                progress.enter_phase("decode")
            if parsed.get("speaker_turns") is not None and not speaker_turns_available():
                raise V2ApiError(
                    422,
                    "INVALID_REQUEST",
                    "speaker_turns wird von diesem Server nicht angeboten (siehe GET /v2/capabilities).",
                    details={"field": "request.speaker_turns", "reason": "not_supported"},
                )
            filename = file.filename or "upload"
            session_request = parsed.get("session")
            piece_samples = None
            if session_request is not None:
                piece_samples = await asyncio.to_thread(samples_as_they_are, file.file, SAMPLE_RATE)
                if piece_samples is None:
                    raise V2ApiError(
                        422,
                        "INVALID_REQUEST",
                        "Ein Stueck einer laufenden Aufnahme muss WAV, FLAC oder Ogg Opus mit 16000 Hz sein.",
                        details={"field": "file", "sample_rate": SAMPLE_RATE},
                    )
            decode_started = time.monotonic()
            try:
                if piece_samples == 0 and session_request["offset_samples"] > 0:
                    audio = np.zeros(0, np.float32)  # nothing new since the last piece: the recording just ends here
                else:
                    audio = await asyncio.to_thread(load_audio_file, file.file, filename)
            except HTTPException as exc:
                raise V2ApiError(400, "AUDIO_DECODE_FAILED", str(exc.detail), False) from exc
            except Exception as exc:
                raise V2ApiError(400, "AUDIO_DECODE_FAILED", f"Audiodatei konnte nicht dekodiert werden: {exc}") from exc
            decode_ms = round((time.monotonic() - decode_started) * 1000)
            if session_request is not None:
                session = await _enter_session(session_request, api_key_id, audio)
                session.memo.begin_step(session_request["final"])
                session_token = session_memory.bind(session.memo)
                audio = session.memo.audio()
            audio_duration_ms = round(get_audio_duration_seconds(audio) * 1000)
            if progress_entry is not None:
                progress.registry.set_audio_seconds(progress_entry, audio_duration_ms / 1000.0,
                                                    None if session is None else session.new_seconds)
                progress.enter_phase("processing")
            # Every GPU phase and ASR job of this request (also in its tasks and threads) waits in this class.
            if session is None:
                gpu_class = request_gpu_class(mode, audio_duration_ms / 1000.0)
            else:
                gpu_class = LIVE if session.is_live() else BACKGROUND
            gpu_class_token = set_gpu_class(gpu_class)
            filter_enabled = repetition_filter_enabled(http_request.headers.get(REPETITION_FILTER_HEADER))
            gate_enabled = http_request.headers.get("x-g3-turn-gate", "").strip().lower() not in ("off", "0", "false", "no")
            pipeline_mode = (
                "turns"
                if http_request.headers.get("x-g3-pipeline", "").strip().lower() in ("turns", "legacy", "off")
                else "wxc"
            )
            timings: dict[str, int] = {"decode": decode_ms}
            warnings: list[dict[str, Any]] = []
            language_decision: LanguageDecision | None = None
            result: dict[str, Any]
            models: dict[str, Any] = {}
            transcript_text = ""
            asr_model_id: str | None = None
            embedding_ms: int | None = None
            transcription_ms: int | None = None

            if mode == "embedding":
                vector, embedding_ms = await _generate_embedding(http_request, audio)
                timings["embedding"] = embedding_ms
                models["embedding"] = embedding_model_metadata()
                result = {"embedding": {"vector": vector}}
            elif mode == "transcript" and parsed.get("speaker_turns") is not None:
                (
                    transcript_text,
                    transcription_ms,
                    asr_model_id,
                    language_decision,
                    wire_turns,
                    turn_timings,
                    turn_warnings,
                ) = await _transcribe_with_speaker_turns(
                    http_request,
                    audio,
                    parsed.get("language"),
                    parsed["speaker_turns"]["known_speakers"],
                    filter_enabled,
                )
                timings["transcription"] = transcription_ms
                timings.update(turn_timings)
                warnings.extend(turn_warnings)
                models["asr"] = {"id": asr_model_id}
                models["embedding"] = embedding_model_metadata()
                models["segmentation"] = {"id": SEGMENTATION_MODEL_NAME}
                result = {
                    "transcript": {"text": transcript_text, "language": language_decision.language},
                    "speaker_turns": wire_turns,
                }
            elif mode == "transcript":
                transcript_text, transcription_ms, _, asr_model_id, language_decision = await _transcribe_audio(
                    http_request, audio, parsed.get("language")
                )
                if filter_enabled:
                    transcript_text = filter_repeated_patterns(transcript_text)
                timings["transcription"] = transcription_ms
                models["asr"] = {"id": asr_model_id}
                result = {"transcript": {"text": transcript_text, "language": language_decision.language}}
            elif mode == "transcript_embedding" and parsed.get("speaker_turns") is not None:
                (
                    transcript_text,
                    transcription_ms,
                    asr_model_id,
                    language_decision,
                    vector,
                    wire_turns,
                    turn_timings,
                    turn_warnings,
                ) = await _transcribe_with_voice_parts(
                    http_request,
                    audio,
                    parsed.get("language"),
                    parsed["speaker_turns"]["known_speakers"],
                    filter_enabled,
                )
                embedding_ms = turn_timings.get("embedding")
                timings["transcription"] = transcription_ms
                timings.update(turn_timings)
                warnings.extend(turn_warnings)
                models.update({"asr": {"id": asr_model_id}, "embedding": embedding_model_metadata()})
                result = {
                    "transcript": {"text": transcript_text, "language": language_decision.language},
                    "embedding": None if vector is None else {"vector": vector},
                    "speaker_turns": wire_turns,
                }
            elif mode == "transcript_embedding":
                transcript_text, transcription_ms, _, asr_model_id, language_decision = await _transcribe_audio(
                    http_request, audio, parsed.get("language")
                )
                if filter_enabled:
                    transcript_text = filter_repeated_patterns(transcript_text)
                embedding_started = time.monotonic()
                try:
                    vector, embedding_ms = await _generate_embedding(http_request, audio)
                    embedding_result: dict[str, Any] | None = {"vector": vector}
                except ValueError as exc:
                    # A transcript remains useful even when a short/quiet live
                    # microphone window cannot support reliable speaker
                    # identity.  Keep the combined mode successful-but-partial
                    # instead of discarding the ASR result with HTTP 422.
                    embedding_ms = round((time.monotonic() - embedding_started) * 1000)
                    embedding_result = None
                    warnings.append(
                        {
                            "code": "VOICE_EMBEDDING_UNAVAILABLE",
                            "message": str(exc),
                        }
                    )
                timings.update({"transcription": transcription_ms, "embedding": embedding_ms})
                models.update({"asr": {"id": asr_model_id}, "embedding": embedding_model_metadata()})
                result = {
                    "transcript": {"text": transcript_text, "language": language_decision.language},
                    "embedding": embedding_result,
                }
            else:
                result, mode_timings, models, warnings, transcript_text = await _process_diarization(
                    http_request,
                    file,
                    audio,
                    parsed["diarization"],
                    filter_enabled,
                    gate_enabled,
                    pipeline_mode,
                    parsed.get("language"),
                )
                timings.update(mode_timings)
                transcription_ms = mode_timings.get("transcription")
                embedding_ms = mode_timings.get("embedding")
                asr_model_id = (models.get("asr") or {}).get("id")

            if language_decision is not None:
                # What the request really ran with (detected or explicit), not a recomputation from settings.
                _apply_language_to_models(models, language_decision)
                warnings.extend(language_decision.warnings)
                if language_decision.detection_ran:
                    timings["language_detection"] = language_decision.duration_ms
            elif asr_model_id and isinstance(models.get("asr"), dict) and "language" not in models["asr"]:
                models["asr"]["language"] = _static_language_decision(parsed.get("language")).language
            total_ms = round((time.monotonic() - request_started) * 1000)
            timings["total"] = total_ms
            billed_seconds = get_audio_duration_seconds(audio) if session is None else session.new_seconds
            if api_key_id:
                get_auth_store().record_api_key_usage(api_key_id, billed_seconds)
            # The steps of a growing recording repeat its text so far: the history gets the recording once, at its end,
            # with what all its steps took. Its debug audio would only be the last piece, so there is none.
            spent_ms = (total_ms, transcription_ms, embedding_ms)
            if session is not None:
                spent_ms = session.spent_ms = tuple(a + (b or 0) for a, b in zip(session.spent_ms, spent_ms))
            if session is None or (session_request["final"] and session.logged != len(audio)):
                if session is not None:
                    session.logged = len(audio)
                _record_log(http_request, request_id, mode, asr_model_id, *spent_ms, transcript_text)
            if session is None and history_audio_wanted():
                try:
                    await asyncio.to_thread(
                        capture_history_audio,
                        request_id,
                        file.file,
                        filename,
                        file.content_type,
                    )
                except Exception as exc:
                    # Retention is diagnostic-only and must never invalidate a
                    # successful production request.
                    print(f"[V2-WARNUNG] Debug-Audio konnte nicht gespeichert werden: {describe_error(exc)}", file=sys.stderr)
            progress_status = "completed"
            return _success_response(
                request_id,
                {
                    "status": "partial" if warnings else "completed",
                    "mode": mode,
                    "audio": {"duration_ms": audio_duration_ms},
                    "models": models,
                    "timings_ms": timings,
                    "result": result,
                    "warnings": warnings,
                    **({"session": _session_answer(session, session_request["final"])} if session is not None else {}),
                },
            )
        except V2ApiError as exc:
            return _error_response(request_id, exc, mode=mode, request_started=request_started)
        except SpeakerProfileValidationError as exc:
            return _error_response(
                request_id,
                V2ApiError(422, "INVALID_REQUEST", str(exc)),
                mode=mode,
                request_started=request_started,
            )
        except ValueError as exc:
            return _error_response(
                request_id,
                V2ApiError(422, "INSUFFICIENT_SPEECH", str(exc)),
                mode=mode,
                request_started=request_started,
            )
        except RuntimeError as exc:
            return _error_response(
                request_id,
                V2ApiError(503, "MODEL_UNAVAILABLE", str(exc), True),
                mode=mode,
                request_started=request_started,
            )
        except Exception as exc:
            return _error_response(
                request_id,
                V2ApiError(500, "INTERNAL_ERROR", f"Audio-Verarbeitung fehlgeschlagen: {exc}", False),
                mode=mode,
                request_started=request_started,
            )
        finally:
            if session_token is not None:
                session_memory.unbind(session_token)
            if session is not None:
                session_memory.registry.leave(session)
            if request_model_token is not None:
                unbind_request_model(request_model_token)
            if progress_entry is not None:
                progress.registry.finish(progress_entry, progress_status)
            if gpu_class_token is not None:
                reset_gpu_class(gpu_class_token)
            if progress_token is not None:
                progress.unbind(progress_token)
            if form_data is not None:
                await form_data.close()

    @app.get("/v2/progress/{progress_id}")
    async def progress_v2(progress_id: str, http_request: Request):
        """Progress of one running (or just finished) POST /v2/audio/process of the same API key (docs/254).

        Phase, units, fraction, elapsed time and ETA only; never request contents. Unknown, expired and other
        keys' ids are the same 404."""

        try:
            api_key_id = _authorize_v2_request(http_request)
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "schema_version": V2_SCHEMA_VERSION,
                    "error": {"code": "INVALID_API_KEY", "message": str(exc.detail)},
                },
            )
        entry = progress.registry.get(progress_id, api_key_id)
        if entry is None:
            return JSONResponse(
                status_code=404,
                content={
                    "schema_version": V2_SCHEMA_VERSION,
                    "error": {"code": "PROGRESS_NOT_FOUND", "message": "Kein laufender Auftrag mit dieser ID."},
                },
            )
        return JSONResponse(
            status_code=200,
            headers={"Cache-Control": "no-store"},
            content={"schema_version": V2_SCHEMA_VERSION, **progress.registry.snapshot(entry)},
        )

    return app


__all__ = ["create_v2_api", "create_v2_capabilities_api"]
