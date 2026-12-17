import asyncio
import datetime
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .genesis_whisper_server_audio import get_audio_duration_seconds, load_audio_file
from .genesis_whisper_server_auth import authorize_api_key, get_auth_store
from .genesis_whisper_server_batching import ModelFailoverError, served_model_id
from .genesis_whisper_server_chunking import combine_transcription_chunks, split_audio_for_whisper
from .genesis_whisper_server_globals import (
    current_settings,
    get_effective_transcription_language,
    language_detection_applies,
    settings_lock,
    uses_whole_audio_backend,
)
from .genesis_whisper_server_history import append_history_entry, capture_history_audio
from .genesis_whisper_server_local_asr_engine import (
    get_last_local_asr_load_error,
    load_local_asr_model,
    transcribe_local_asr_batch,
)
from .genesis_whisper_server_models import (
    ModelNotLoadedError,
    model_settings,
    processing_key_for,
    resolve_model_name,
    served_models,
    settings_snapshot,
)
from .genesis_whisper_server_lid import (
    decide_from_transcription,
    decide_item_languages,
    decide_transcript_items,
    submit_by_language,
)
from .genesis_whisper_server_storage import log_transcription
from .genesis_whisper_server_vid import generate_voice_vector
from .genesis_whisper_server_wxc import split_audio_into_superchunks
from .genesis_whisper_server_gpu import run_blocking_gpu_phase, shared_gpu_lease
from .genesis_whisper_server_repetition import (
    REPETITION_FILTER_HEADER,
    filter_repeated_patterns,
    repetition_filter_enabled,
)


def _normalize_engine(engine: str) -> str:
    normalized = (engine or "local").strip().lower()
    if normalized in ("local", "lokal"):
        return "local"
    raise HTTPException(status_code=400, detail="Es wird nur noch die lokale ASR-Engine unterstuetzt.")


def _get_local_processing_key(model_id: Optional[str] = None) -> Tuple[str, str, str, str, str]:
    """The processing key of a served model (default: the default model), with its own settings."""
    return processing_key_for(model_id)


def process_local_asr_batch(audio_batch: List[np.ndarray], processing_key: Tuple[str, str, str, str, str]) -> List[str]:
    model_id, device, cache_path, language, precision = processing_key
    effective = model_settings(settings_snapshot(), model_id)
    with shared_gpu_lease():
        # A served model that is not resident (failed or interrupted admin load) loads here, as before; a model that
        # is not in loaded_models never does (load_local_asr_model refuses it, the routing never sends one).
        if not load_local_asr_model(
            model_id, device, cache_path, precision, cohere_cuda_graphs=effective.get("cohere_cuda_graphs")
        ):
            load_error = get_last_local_asr_load_error(model_id) or get_last_local_asr_load_error()
            detail = "The local ASR model could not be loaded."
            if load_error:
                detail = f"{detail} Cause: {load_error}"
            raise RuntimeError(detail)
        batch_size = max(1, int(effective.get("batch_max_segments") or len(audio_batch) or 1))
        return transcribe_local_asr_batch(audio_batch, language=language, batch_size=batch_size, model_id=model_id)


def model_not_loaded_response(exc: ModelNotLoadedError) -> JSONResponse:
    """The OpenAI-style 404 of a model this server does not serve (shared G3 contract)."""
    return JSONResponse(
        status_code=404,
        content={
            "error": {
                "code": "model_not_loaded",
                "message": str(exc),
                "type": "invalid_request_error",
                "param": "model",
                "loaded_models": exc.loaded,
            }
        },
    )


def _should_use_batch(voice_ident: bool) -> bool:
    # Voice embeddings are a separate serial phase. ASR must always retain the
    # normal chunk/batch path so long recordings are never truncated to a
    # model's single ~30-second processor window.
    _ = voice_ident
    return True


def create_api(app: FastAPI) -> FastAPI:
    @app.post("/transcribe/")
    async def transcribe_endpoint(
        request: Request,
        file: UploadFile = File(..., description="The audio file to transcribe (for example WAV, MP3, FLAC)."),
        engine: str = Form("local", description="Only the local ASR engine is supported."),
        voice_ident: bool = Form(False, description="When true, a voice vector (embedding) is generated as well."),
    ):
        return await _transcribe_upload(request, file, engine, voice_ident, None)

    async def _transcribe_upload(
        request: Request,
        file: UploadFile,
        engine: str,
        voice_ident: bool,
        model_id: Optional[str],
    ):
        """/transcribe/ (always the default model) and /v1/audio/transcriptions (the model its ``model`` names)."""
        api_key_id = authorize_api_key(request)
        request_start_time = time.monotonic()
        source_ip = request.client.host if request.client else "unknown"
        engine = _normalize_engine(engine)
        filename = file.filename or "upload"

        try:
            audio_data = await asyncio.to_thread(load_audio_file, file.file, filename)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Konnte Audiodatei nicht verarbeiten: {exc}") from exc

        transcription_text = ""
        voice_vector: Optional[List[float]] = None
        transcription_duration_ms: Optional[int] = None
        voice_vector_duration_ms: Optional[int] = None
        batch_ids: List[str] = []
        segment_count = 1
        used_batching = False

        local_processing_key = _get_local_processing_key(model_id)
        model_id = local_processing_key[0]
        effective_language = get_effective_transcription_language(model_id, local_processing_key[3])

        # ASR always uses the ordinary chunk/batch path.  Voice embeddings are
        # generated afterwards in their own serialized GPU phase, so enabling
        # ``voice_ident`` can never truncate a long recording to one model
        # processor window.
        used_batching = _should_use_batch(voice_ident)
        batch_manager = request.app.state.whisper_batch_manager
        request_id = uuid.uuid4().hex
        batch_start = time.monotonic()
        detect = language_detection_applies(model_id, local_processing_key[3])
        decision = None
        deferred = False
        if detect and uses_whole_audio_backend(model_id):
            # Cohere 2.0 + "auto": the detected speech pieces decide where a long file is cut, exactly like
            # /v2/audio/process.
            segmented_audio, decision = await decide_transcript_items(
                request.app.state.local_gpu_lock, audio_data, defer_single_item=True
            )
            deferred = decision is None
        elif uses_whole_audio_backend(model_id):
            # Cohere accepts whole recordings, but a long one must still reach the
            # scheduler as chunks so live requests can run between them.
            segmented_audio = await asyncio.to_thread(split_audio_into_superchunks, audio_data)
        else:
            segmented_audio = await asyncio.to_thread(split_audio_for_whisper, audio_data)
        segment_count = len(segmented_audio)
        item_languages = None
        detection_ms = 0
        if decision is None and segment_count and detect and not deferred:
            decision = await decide_item_languages(request.app.state.local_gpu_lock, segmented_audio)
        if decision is not None:
            item_languages = decision.languages
            effective_language = decision.language
            # Reported apart, like v2's timings_ms.language_detection, so the history's transcription
            # times stay comparable across both APIs. A detection warning is logged only: v1 has no warnings.
            detection_ms = decision.duration_ms

        if segment_count == 0:
            transcription_text = ""
            transcription_duration_ms = 0
        else:
            try:
                batch_results = await submit_by_language(
                    batch_manager, segmented_audio, local_processing_key, item_languages, request_id
                )
            except ModelFailoverError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            if deferred:
                # One item: the label comes from the transcription itself, a separate pass only without logits.
                decision = decide_from_transcription(segmented_audio, batch_results)
                if decision is None:
                    decision = await decide_item_languages(request.app.state.local_gpu_lock, segmented_audio)
                effective_language = decision.language
                detection_ms = decision.duration_ms
            model_id = served_model_id(batch_results, model_id)
            transcription_text = combine_transcription_chunks([result.text for result in batch_results])
            batch_ids = sorted({result.batch_id for result in batch_results})
            transcription_duration_ms = max(0, round((time.monotonic() - batch_start) * 1000) - detection_ms)

        if voice_ident and used_batching:
            local_gpu_lock = request.app.state.local_gpu_lock
            v_start = time.monotonic()
            try:
                async with local_gpu_lock:
                    print("[API-INFO] Generiere ReDimNet2-Stimm-Vektor...", file=sys.stderr)
                    vector_np = await run_blocking_gpu_phase(generate_voice_vector, audio_data)
                voice_vector = vector_np.tolist()
                voice_vector_duration_ms = round((time.monotonic() - v_start) * 1000)
                print(
                    f"[API-INFO] Stimm-Vektor erfolgreich generiert in {voice_vector_duration_ms}ms.",
                    file=sys.stderr,
                )
            except Exception as exc:
                print(f"[API-FEHLER] Stimm-Vektor-Generierung fehlgeschlagen: {exc}", file=sys.stderr)
                voice_vector = None
                voice_vector_duration_ms = round((time.monotonic() - v_start) * 1000)

        if repetition_filter_enabled(request.headers.get(REPETITION_FILTER_HEADER)):
            transcription_text = filter_repeated_patterns(transcription_text)

        total_duration_ms = round((time.monotonic() - request_start_time) * 1000)
        history_mode = "transcript_embedding" if voice_ident else "transcript"
        log_entry: Dict[str, Any] = {
            "history_id": request_id,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_ip": source_ip,
            "engine": engine,
            "mode": history_mode,
            "model_id": model_id,
            "transcription_language": effective_language,
            "total_duration_ms": total_duration_ms,
            "transcription_duration_ms": transcription_duration_ms,
            "voice_vector_duration_ms": voice_vector_duration_ms,
            "transcript": transcription_text,
            "voice_ident_requested": voice_ident,
            "batched": used_batching,
            "segment_count": segment_count,
            "batch_ids": batch_ids,
            "retry_of": None,
            "retry_mode": history_mode,
        }

        append_history_entry(log_entry)
        log_transcription(log_entry)

        with settings_lock:
            retain_history_audio = current_settings.get("debug_retain_history_audio", False) is True
        if retain_history_audio:
            try:
                await asyncio.to_thread(
                    capture_history_audio,
                    request_id,
                    file.file,
                    filename,
                    file.content_type,
                )
            except Exception as exc:
                # Debug retention must never turn an otherwise valid
                # transcription into an API error.
                print(f"[API-WARNUNG] Debug-Audio konnte nicht gespeichert werden: {exc}", file=sys.stderr)

        if api_key_id:
            get_auth_store().record_api_key_usage(api_key_id, get_audio_duration_seconds(audio_data))

        response_data = {
            "transcription": transcription_text,
            # The language the ASR model ran with (the detected one for Cohere + "auto").
            "language": effective_language,
            "total_duration_ms": total_duration_ms,
            "transcription_duration_ms": transcription_duration_ms,
        }
        if voice_ident:
            response_data["voice_vector"] = voice_vector
            response_data["voice_vector_duration_ms"] = voice_vector_duration_ms

        if await request.is_disconnected():
            print("[API WARNUNG] Client hat die Verbindung getrennt, bevor die Antwort gesendet werden konnte.", file=sys.stderr)
            return

        return response_data

    @app.get("/v1/models")
    async def list_models_openai(request: Request):
        # Same gate as the transcription routes: open while no API key exists.
        authorize_api_key(request)
        # Only the served models (loaded_models), the default first; "loaded" says whether it is resident right now
        # (false while it loads or after a failed load). whisper-1 last: the generic alias of the default model.
        created = int(time.time())
        rows = served_models()
        data: List[Dict[str, Any]] = [
            {
                "id": row["id"],
                "object": "model",
                "created": created,
                "owned_by": "genesis",
                "default": row["default"],
                "loaded": row["loaded"],
            }
            for row in rows
        ]
        data.append(
            {
                "id": "whisper-1",
                "object": "model",
                "created": created,
                "owned_by": "genesis",
                "default": False,
                "loaded": rows[0]["loaded"],
                "alias_of": rows[0]["id"],
            }
        )
        return {"object": "list", "data": data}

    @app.post("/v1/audio/transcriptions")
    async def transcribe_openai_endpoint(
        request: Request,
        file: UploadFile = File(...),
        model: str = Form("whisper-1"),
        language: Optional[str] = Form(None),
        prompt: Optional[str] = Form(None),
        response_format: Optional[str] = Form("json"),
        temperature: Optional[float] = Form(0.0),
    ):
        # Which served model: empty or whisper-1 = the default, else a served model's id or alias. Anything else is a
        # 404 and never a load (unknown_model_fallback maps names that are no catalog model to the default).
        authorize_api_key(request)
        settings = settings_snapshot()
        try:
            model_id = resolve_model_name(model, settings, unknown_fallback=settings.get("unknown_model_fallback") is True)
        except ModelNotLoadedError as exc:
            return model_not_loaded_response(exc)
        response = await _transcribe_upload(request, file, "local", False, model_id)
        transcription_text = response.get("transcription", "")
        
        if response_format == "text":
            from fastapi.responses import PlainTextResponse
            return PlainTextResponse(transcription_text)
        elif response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": response.get("language") or current_settings.get("transcription_language", "auto"),
                "duration": response.get("transcription_duration_ms", 0) / 1000.0,
                "text": transcription_text,
                "segments": []
            }
            
        return {"text": transcription_text}

    return app
