from __future__ import annotations

import asyncio
import re
import sys
import time
import uuid
from contextlib import nullcontext
from statistics import mean
from typing import Any, Dict, List

import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, StrictBool

from .genesis_whisper_server_audio import get_audio_duration_seconds, load_audio_file
from .genesis_whisper_server_auth import (
    SESSION_COOKIE_NAME,
    clear_session_cookie,
    client_key,
    get_auth_store,
    login_rate_limiter,
    require_admin,
    require_same_origin,
    require_session,
    run_password_work,
    set_session_cookie,
)
from .g3_gpu import gpu_for_cuda_index
from .g3_load import client_id_for_request, get_load_tracker
from .genesis_whisper_server_perf import perf_snapshot
from .genesis_whisper_server_batching import ModelFailoverError
from .genesis_whisper_server_chunking import (
    TARGET_SAMPLE_RATE,
    WHISPER_MAX_CHUNK_SECONDS,
    combine_transcription_chunks,
    split_audio_for_whisper,
)
from .genesis_whisper_server_globals import (
    AVAILABLE_DEVICES,
    DEVICE_MAP_UI_TO_INTERNAL,
    current_settings,
    get_effective_transcription_language,
    get_local_model_backend,
    history_lock,
    configured_model_ids,
    is_local_model_loaded,
    loaded_asr_models,
    LOCAL_ASR_MODEL_MAP,
    migrate_legacy_model_id,
    model_supported_languages,
    SUPPORTED_LANGUAGE_OPTIONS,
    SUPPORTED_MODEL_PRECISION_OPTIONS,
    settings_lock,
    transcription_history,
    uses_cohere_v2_backend,
    uses_parakeet_backend,
    uses_whole_audio_backend,
)
from .genesis_whisper_server_history import (
    HistoryAudioLease,
    acquire_history_audio,
    begin_history_retry,
    end_history_retry,
    get_history_entry,
    get_history_snapshot,
    set_history_audio_enabled,
)
from .genesis_whisper_server_local_asr_engine import (
    device_supports_bf16,
    get_last_local_asr_load_error,
    is_local_model_loading,
    load_local_asr_model,
    loaded_model_identifier,
    unload_local_asr_model,
)
from .genesis_whisper_server_models import (
    load_signature,
    model_settings,
    processing_key_for,
    resolve_model_name,
    served_model_ids,
    ModelNotLoadedError,
)
from .genesis_whisper_server_gpu import run_blocking_gpu_phase, shared_gpu_lease
from .genesis_whisper_server_model_manager import (
    delete_model_cache,
    list_model_statuses,
    queue_model_download,
)
from .genesis_whisper_server_repetition import (
    REPETITION_FILTER_HEADER,
    filter_repeated_patterns,
    repetition_filter_enabled,
)
from .genesis_whisper_server_presets import (
    delete_user_preset,
    model_selection_values,
    resolve_presets,
    save_user_preset,
)
from .genesis_whisper_server_storage import (
    MODEL_SETTINGS_FIELDS,
    MODEL_TUNED_KEYS,
    SERVICE_SETTINGS_FIELDS,
    LOADED_MODEL_OVERRIDE_KEYS,
    normalize_settings,
    save_settings,
    with_default_model,
    with_model_profiles,
)
from .genesis_whisper_server_segmentation import apply_segmentation_settings
from .genesis_whisper_server_vid import apply_vid_settings
from .genesis_whisper_server_wxc import apply_mms_device_setting


ACTIVE_MODEL_CHANGED = "active_model_changed"


def _failed_batch_count() -> int:
    from .genesis_whisper_server_globals import batch_runtime_state, batch_state_lock

    with batch_state_lock:
        return int(batch_runtime_state.get("total_batches_failed", 0) or 0)


class AdminSettingsPayload(BaseModel):
    # Not a setting: the model the sent form was loaded for. Callers that omit it are not checked.
    expected_local_model: str | None = None
    local_model: str | None = None
    local_gpu_device: str | None = None
    local_model_precision: str | None = None
    local_model_cache_path: str | None = None
    transcription_language: str | None = None
    batch_max_segments: int | None = None
    batch_max_audio_seconds: float | None = None
    scheduler_long_job_min_chunks: int | None = None
    scheduler_max_parallel_long_jobs: int | None = None
    scheduler_first_chunk_fast_path: bool | None = None
    cuda_memory_trim_after_batch: bool | None = None
    cohere_cuda_graphs: bool | None = None
    cohere_language_detection: StrictBool | None = None
    redimnet_max_batch_size: int | None = None
    debug_retain_history_audio: StrictBool | None = None
    # Empty or the masked value from GET keeps the saved token; huggingface_token_clear=true removes it.
    huggingface_token: str | None = None
    huggingface_token_clear: StrictBool | None = None
    # No extra="forbid": keys of older clients (e.g. the removed diarization_engine / dia_server_base_url /
    # dia_api_key / language_detection_model / batch_wait_time_ms) are accepted and ignored.
    segmentation_model_path: str | None = None
    speaker_turns_enabled: StrictBool | None = None
    unknown_model_fallback: StrictBool | None = None


class PresetPayload(BaseModel):
    # Settings values; anything outside presets.PRESET_KEYS is dropped, the rest normalised like a saved setting.
    values: Dict[str, Any]


class _HistoryAudioFileResponse(FileResponse):
    """Release the pin even when Starlette exits before background tasks run."""

    def __init__(self, *args, lease: HistoryAudioLease, **kwargs) -> None:
        self._history_audio_lease = lease
        super().__init__(*args, **kwargs)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._history_audio_lease.release()


class AdminModelActionPayload(BaseModel):
    model_id: str
    storage_path: str | None = None
    huggingface_token: str | None = None


class AdminModelSelectPayload(BaseModel):
    model_id: str


class AdminServedModelsPayload(BaseModel):
    # [{"id": <catalog id>, <per-model overrides>...}, ...]; checked by normalize_settings.
    loaded_models: List[Dict[str, Any]]
    # One of loaded_models; without it the current default stays if it is still served, else the first entry.
    default_model: str | None = None


class LoginPayload(BaseModel):
    username: str
    password: str


class ChangePasswordPayload(BaseModel):
    current_password: str
    new_password: str


class CreateApiKeyPayload(BaseModel):
    alias: str = ""


TOKEN_MASK_CHAR = "\u2026"


def mask_secret(value: Any) -> str:
    """'hf_…abcd' for a saved token, '' for none. The clear text never leaves the server."""

    text = str(value or "").strip()
    if not text:
        return ""
    prefix = text[:3] if text.startswith("hf_") else ""
    tail = text[-4:] if len(text) >= 12 else ""
    return f"{prefix}{TOKEN_MASK_CHAR}{tail}"


def _settings_snapshot() -> Dict[str, Any]:
    with settings_lock:
        settings_copy = current_settings.copy()
    return normalize_settings(settings_copy)


def _serialize_settings() -> Dict[str, Any]:
    """The admin representation of the saved settings (normalised), secrets masked."""

    snapshot = _settings_snapshot()
    token = snapshot.get("huggingface_token") or ""
    snapshot["huggingface_token"] = mask_secret(token)
    snapshot["huggingface_token_set"] = bool(token)
    return snapshot


def _apply_token_update(payload_data: Dict[str, Any]) -> None:
    """Keep the saved token unless a new one was typed or an explicit clear was sent (in place)."""

    clear = payload_data.pop("huggingface_token_clear", None) is True
    token = str(payload_data.get("huggingface_token") or "").strip()
    if clear:
        payload_data["huggingface_token"] = ""
    elif not token or TOKEN_MASK_CHAR in token:
        payload_data.pop("huggingface_token", None)
    else:
        payload_data["huggingface_token"] = token


_device_label_cache: Dict[str, str] = {}


def _device_label(label: str, value: str) -> str:
    """UI label of a device option. cuda:N is named like nvidia-smi ("GPU 1 · GeForce RTX 3090 · 24 GB"): inside
    this process cuda:0 may be nvidia-smi GPU 1 (CUDA_VISIBLE_DEVICES), so the card is looked up by UUID. Card
    identity does not change while the process runs, so the (blocking) lookup happens once per device."""

    if value == "auto":
        return "Auto (recommended)"
    if value == "cpu":
        return "CPU"
    if value in _device_label_cache:
        return _device_label_cache[value]
    resolved = label
    try:
        gpu = gpu_for_cuda_index(int(value.split(":", 1)[1]))
    except Exception:
        gpu = None
    if gpu:
        name = re.sub(r"^NVIDIA\s+", "", str(gpu.get("name") or "GPU"), flags=re.IGNORECASE)
        total = gpu.get("mem_total_mib")
        size = f" · {total / 1024:.0f} GB" if isinstance(total, (int, float)) and total else ""
        prefix = f"GPU {gpu['nvml_index']} · " if gpu.get("nvml_index") is not None else ""
        resolved = f"{prefix}{name}{size}"
    _device_label_cache[value] = resolved
    return resolved


def _settings_options() -> Dict[str, List[Dict[str, Any]]]:
    snapshot = _settings_snapshot()
    active_model = snapshot["local_model"]
    served = set(configured_model_ids(snapshot))
    models = [
        {
            "label": label,
            "value": model_id,
            "backend": get_local_model_backend(model_id),
            "active": model_id == active_model,
            "served": model_id in served,
            "loaded": is_local_model_loaded(model_id),
        }
        for label, model_id in LOCAL_ASR_MODEL_MAP.items()
    ]
    devices = []
    for label in AVAILABLE_DEVICES:
        value = DEVICE_MAP_UI_TO_INTERNAL[label]
        option: Dict[str, Any] = {"label": _device_label(label, value), "value": value}
        # A pre-Ampere card (RTX 2070 SUPER) has no bf16: the editor does not offer it there, a load falls back to fp16.
        bf16 = device_supports_bf16(value)
        if bf16 is not None:
            option["bf16"] = bf16
        devices.append(option)
    languages = [{"label": label, "value": value} for label, value in SUPPORTED_LANGUAGE_OPTIONS.items()]
    precisions = [{"label": label, "value": value} for label, value in SUPPORTED_MODEL_PRECISION_OPTIONS.items()]
    return {
        "models": models,
        "devices": devices,
        "languages": languages,
        "precisions": precisions,
    }


def _resident_info(model_id: str) -> Dict[str, Any]:
    """Device, weight size and precision of a resident model (None when it is not resident or unknown).

    ``precision`` is the dtype the weights really have (first floating-point parameter, e.g. "float16" for a bf16
    setting on a card without bf16); ``requested_precision`` the precision setting it was loaded with ("bf16").
    ONNX models (Parakeet) have neither.
    """

    slot = loaded_asr_models.get(model_id) or {}
    model = slot.get("model")
    identifier = slot.get("model_identifier") or ()
    info: Dict[str, Any] = {"device": None, "weights_mb": None, "precision": None, "requested_precision": None}
    if model is None:
        return info
    info["device"] = identifier[1] if len(identifier) > 1 else None
    if isinstance(model, torch.nn.Module):
        info["requested_precision"] = identifier[3] if len(identifier) > 3 else None
        try:
            parameter = next(model.parameters())
            info["device"] = str(parameter.device)
            total = sum(p.numel() * p.element_size() for p in model.parameters())
            total += sum(b.numel() * b.element_size() for b in model.buffers())
            info["weights_mb"] = round(total / (1024 * 1024), 1)
        except StopIteration:
            pass
        dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), None)
        if dtype is not None:
            info["precision"] = str(dtype).replace("torch.", "")
    return info


def _serving_state(model_id: str, served: bool) -> str | None:
    """resident / loading / failed / not_loaded for a served model (None for a model that is not served)."""

    if not served:
        return None
    if is_local_model_loading(model_id):
        return "loading"
    if is_local_model_loaded(model_id):
        return "resident"
    if get_last_local_asr_load_error(model_id):
        return "failed"
    return "not_loaded"


def _model_rows(storage_path: str) -> List[Dict[str, Any]]:
    """Cache status of every catalog model plus what the service does with it right now (the admin needs the full
    catalog to download and choose; public listings show only the served models)."""

    snapshot = _settings_snapshot()
    active_model = snapshot["local_model"]
    served = configured_model_ids(snapshot)
    rows = []
    for row in list_model_statuses(storage_path):
        model_id = row["id"]
        is_served = model_id in served
        rows.append(
            {
                **row,
                "active": model_id == active_model,
                "served": is_served,
                "loaded": is_local_model_loaded(model_id),
                "serving_state": _serving_state(model_id, is_served),
                "load_error": get_last_local_asr_load_error(model_id) if is_served else None,
                **_resident_info(model_id),
            }
        )
    return rows


def _settings_response() -> Dict[str, Any]:
    settings_snapshot = _serialize_settings()
    return {
        "settings": settings_snapshot,
        "options": _settings_options(),
        "models": _model_rows(settings_snapshot.get("local_model_cache_path", "")),
        # The default model's (as before); every resident model's identifier is in loaded_model_identifiers.
        "loaded_model_identifier": list(loaded_model_identifier(settings_snapshot["local_model"]) or []) or None,
        "loaded_model_identifiers": {
            model_id: list(loaded_model_identifier(model_id) or [])
            for model_id in configured_model_ids(settings_snapshot)
            if loaded_model_identifier(model_id)
        },
        "model_fields": {backend: list(fields) for backend, fields in MODEL_SETTINGS_FIELDS.items()},
        "service_fields": list(SERVICE_SETTINGS_FIELDS),
        "model_override_fields": list(LOADED_MODEL_OVERRIDE_KEYS),
    }


def _store_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Save and publish settings. The caller holds settings_lock."""

    saved_settings = save_settings(settings)
    current_settings.clear()
    current_settings.update(saved_settings)
    return saved_settings


def _restore_selection(previous_settings: Dict[str, Any]) -> Dict[str, Any]:
    """Undo a model selection. Only its own keys, a token saved meanwhile must survive."""

    restored = {
        key: previous_settings[key]
        for key in ("local_model", "loaded_models", "model_profiles", *MODEL_TUNED_KEYS)
        if key in previous_settings
    }
    with settings_lock:
        return _store_settings({**current_settings, **restored})


def _fail_over_queued_jobs(request: Request, failed_settings: Dict[str, Any], *, removed: bool = False) -> None:
    """Hand jobs of a failed selection (or of a model that is no longer served, ``removed``) to the default model
    now. Synchronous, see fail_over_model."""

    failed_model = failed_settings["local_model"]
    failed_language = failed_settings["transcription_language"]

    def retarget(processing_key: tuple[str, str, str, str, str], segments) -> tuple[str, str, str, str, str]:
        model_id, device, cache_path, selected_language, precision = _get_local_processing_key()
        # Selected again in the meantime: this key is good.
        if processing_key[0] == model_id:
            return processing_key
        # Whisper would silently cut a chunk made for a whole-audio backend, an error is better than a lost tail.
        if not uses_whole_audio_backend(model_id):
            max_samples = int(WHISPER_MAX_CHUNK_SECONDS * TARGET_SAMPLE_RATE)
            if any(len(segment) > max_samples for segment in segments):
                reason = "is no longer served" if removed else "could not be loaded"
                raise ModelFailoverError(
                    f"Model '{failed_model}' {reason} and this audio does not fit '{model_id}' as chunked. "
                    "Send the request again."
                )
        # The failed model's own language goes back with it, a per-request language stays.
        language = selected_language if processing_key[3] == failed_language else processing_key[3]
        # A per-request language the default cannot do (uk on Cohere) fails like that request sent directly would,
        # instead of a transcript in the wrong language.
        if language and language != "auto" and language not in model_supported_languages(model_id):
            reason = "is no longer served" if removed else "could not be loaded"
            raise ModelFailoverError(
                f"Model '{failed_model}' {reason} and '{model_id}' cannot transcribe language '{language}'. "
                "Send the request again with a model that can."
            )
        return model_id, device, cache_path, language, precision

    request.app.state.whisper_batch_manager.fail_over_model(failed_model, retarget)


def _without_shadowing_default_overrides(
    merged: Dict[str, Any], previous_settings: Dict[str, Any], payload_data: Dict[str, Any]
) -> Dict[str, Any]:
    """The settings form edits the default model: a value it changes replaces the default entry's own override of
    that key, which would otherwise keep winning (the change would be saved but have no effect). Values the form
    sends unchanged leave the override alone."""

    changed = {
        key
        for key in LOADED_MODEL_OVERRIDE_KEYS
        if key in payload_data and payload_data[key] != previous_settings.get(key)
    }
    default = migrate_legacy_model_id(str(previous_settings.get("local_model") or ""))
    entries = merged.get("loaded_models")
    if not changed or not isinstance(entries, list):
        return merged
    updated = []
    for entry in entries:
        if isinstance(entry, dict) and migrate_legacy_model_id(str(entry.get("id") or "")) == default:
            entry = {key: value for key, value in entry.items() if key not in changed}
        updated.append(entry)
    return {**merged, "loaded_models": updated}


def _load_model_for_settings(settings_snapshot: Dict[str, Any]) -> bool:
    """Load settings_snapshot["local_model"] with these (one model's, see model_settings) values. Admin only."""
    model_id = settings_snapshot["local_model"]
    device = settings_snapshot["local_gpu_device"]
    precision = settings_snapshot["local_model_precision"]
    cache_path = settings_snapshot["local_model_cache_path"]
    with shared_gpu_lease():
        return load_local_asr_model(
            model_id,
            device,
            cache_path,
            precision,
            cohere_cuda_graphs=settings_snapshot.get("cohere_cuda_graphs"),
            admin=True,
        )


def _unload_model(model_id: str) -> bool:
    with shared_gpu_lease():
        return unload_local_asr_model(model_id)


async def _reload_model(request: Request, settings_snapshot: Dict[str, Any]) -> bool:
    async with request.app.state.local_gpu_lock:
        loaded = await run_blocking_gpu_phase(_load_model_for_settings, settings_snapshot)
    if loaded:
        request.app.state.whisper_batch_manager.clear_failover(settings_snapshot["local_model"])
    return loaded


async def _load_model_or_error(request: Request, settings_snapshot: Dict[str, Any]) -> str | None:
    """Load the model and return None, or the real reason it failed."""

    try:
        if await _reload_model(request, settings_snapshot):
            return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return (
        get_last_local_asr_load_error(settings_snapshot["local_model"])
        or get_last_local_asr_load_error()
        or "The model could not be loaded."
    )


async def _apply_served_models(
    request: Request,
    previous_settings: Dict[str, Any],
    saved_settings: Dict[str, Any],
    *,
    load_missing: bool = False,
) -> Dict[str, str | None]:
    """Make the resident models match loaded_models: unload removed ones, then load added ones and reload those whose
    load values changed (device, precision, cache path, own Cohere CUDA graph switch), and only those.

    Unloading first keeps the old single-model switch within the old VRAM. Queued jobs of a removed model go to
    the default model. ``load_missing`` also loads served models that are not resident (the admin's explicit
    apply). Returns {model id: None (loaded) or the load error} for every model it tried to load.
    """

    previous_ids = configured_model_ids(normalize_settings(previous_settings))
    new_ids = served_model_ids(saved_settings)
    # Removed served models plus any resident leftover that is not served (each once).
    for model_id in dict.fromkeys([*previous_ids, *list(loaded_asr_models)]):
        if model_id in new_ids:
            continue
        if model_id in previous_ids:
            # Its queued jobs must not reload it (it is no longer served): they move to the default model.
            _fail_over_queued_jobs(request, model_settings(previous_settings, model_id), removed=True)
        if model_id in loaded_asr_models or model_id in previous_ids:
            async with request.app.state.local_gpu_lock:
                await run_blocking_gpu_phase(_unload_model, model_id)

    results: Dict[str, str | None] = {}
    for model_id in new_ids:
        changed = model_id not in previous_ids or load_signature(previous_settings, model_id) != load_signature(
            saved_settings, model_id
        )
        if changed or (load_missing and not is_local_model_loaded(model_id)):
            results[model_id] = await _load_model_or_error(request, model_settings(saved_settings, model_id))
    return results


def _apply_voice_model_settings() -> Dict[str, bool]:
    """Move/re-warm the loaded ReDimNet, MMS_FA and segmentation models for the saved settings (GPU thread).

    Language detection has nothing to follow: it runs on the weights of the ASR model.
    """

    return {
        "redimnet": apply_vid_settings(),
        "mms_fa": apply_mms_device_setting(),
        "segmentation": apply_segmentation_settings(),
    }


async def _reprepare_voice_models(
    request: Request,
    previous_settings: Dict[str, Any],
    saved_settings: Dict[str, Any],
) -> None:
    """ReDimNet, MMS_FA and the segmentation model follow local_gpu_device, ReDimNet also its max batch, the
    segmentation its checkpoint path and switch. Re-prepare loaded models now, so the old card / the larger bucket
    pool is released and the next request is warm. None of these reloads the ASR model."""

    voice_settings_changed = any(
        previous_settings.get(key) != saved_settings.get(key)
        for key in (
            "local_gpu_device",
            "redimnet_max_batch_size",
            "segmentation_model_path",
            "speaker_turns_enabled",
        )
    )
    if not voice_settings_changed:
        return
    try:
        async with request.app.state.local_gpu_lock:
            await run_blocking_gpu_phase(_apply_voice_model_settings)
    except Exception as exc:
        # Not fatal: the next ReDimNet/MMS_FA use re-prepares lazily from the same settings.
        print(f"[WARNUNG] ReDimNet/MMS_FA konnten nicht neu vorbereitet werden: {exc}", file=sys.stderr)


def _get_local_processing_key(model_id: str | None = None) -> tuple[str, str, str, str, str]:
    """The processing key of a served model (default: the default model)."""
    return processing_key_for(model_id)


def _effective_model_storage_path(storage_path: str | None = None) -> str:
    if storage_path is not None:
        return str(storage_path)
    return str(_settings_snapshot().get("local_model_cache_path", ""))


def _get_loaded_model_cuda_index(model_id: str | None = None) -> int | None:
    model = (loaded_asr_models.get(model_id or _settings_snapshot()["local_model"]) or {}).get("model")
    if model is None:
        return None
    if not isinstance(model, torch.nn.Module):
        # onnx-asr sessions (Parakeet) keep their memory in onnxruntime, not in torch parameters.
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    try:
        device = next(model.parameters()).device
    except StopIteration:
        return None
    if device.type != "cuda":
        return None
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _reset_peak_vram_tracking(cuda_index: int | None) -> None:
    if cuda_index is None:
        return
    torch.cuda.synchronize(cuda_index)
    torch.cuda.reset_peak_memory_stats(cuda_index)


def _read_peak_vram_metrics(cuda_index: int | None) -> Dict[str, float | None]:
    if cuda_index is None:
        return {
            "peak_vram_reserved_mb": None,
            "peak_vram_allocated_mb": None,
        }

    torch.cuda.synchronize(cuda_index)
    peak_reserved_bytes = torch.cuda.max_memory_reserved(cuda_index)
    peak_allocated_bytes = torch.cuda.max_memory_allocated(cuda_index)
    return {
        "peak_vram_reserved_mb": round(peak_reserved_bytes / (1024 * 1024), 2),
        "peak_vram_allocated_mb": round(peak_allocated_bytes / (1024 * 1024), 2),
    }


def _benchmark_workflow(model_id: str) -> str:
    if uses_parakeet_backend(model_id):
        return "parakeet_audio_batch"
    if uses_cohere_v2_backend(model_id):
        return "cohere_v2_audio_batch"
    return "whisper_chunk_queue"


async def _run_admin_benchmark(
    request: Request, audio_data, repeat_count: int, model_id: str | None = None
) -> Dict[str, Any]:
    """Benchmark one served model (default: the default model). Only served models: the benchmark never changes
    loaded_models and never loads a model the server does not serve."""
    processing_key = _get_local_processing_key(model_id)
    model_id, _, _, configured_language, _ = processing_key
    effective_language = get_effective_transcription_language(model_id, configured_language)

    async with request.app.state.local_gpu_lock:
        model_loaded = await run_blocking_gpu_phase(
            _load_model_for_settings, model_settings(_settings_snapshot(), model_id)
        )
    if not model_loaded:
        load_error = get_last_local_asr_load_error()
        detail = "The local ASR model could not be loaded for the benchmark."
        if load_error:
            detail = f"{detail} Cause: {load_error}"
        raise HTTPException(status_code=500, detail=detail)

    cuda_index = _get_loaded_model_cuda_index(model_id)
    _reset_peak_vram_tracking(cuda_index)
    batch_started_at = time.perf_counter()

    audio_seconds = round(get_audio_duration_seconds(audio_data), 3)
    if uses_whole_audio_backend(model_id):
        segments_per_run = [audio_data]
    else:
        segments_per_run = await asyncio.to_thread(split_audio_for_whisper, audio_data)

    chunks_per_run = len(segments_per_run)
    total_chunks = chunks_per_run * repeat_count
    total_audio_seconds = round(audio_seconds * repeat_count, 3)
    batch_ids: List[str] = []

    if chunks_per_run == 0:
        peak_metrics = _read_peak_vram_metrics(cuda_index)
        return {
            "ok": True,
            "workflow": _benchmark_workflow(model_id),
            "model_id": model_id,
            "transcription_language": effective_language,
            "repeat_count": repeat_count,
            "audio_seconds": audio_seconds,
            "total_audio_seconds": total_audio_seconds,
            "chunks_per_run": 0,
            "total_chunks": 0,
            "batches_used": 0,
            "total_wall_time_ms": 0,
            "avg_wall_time_per_run_ms": 0,
            "rtf": None,
            "transcripts_match": True,
            "transcript": "",
            **peak_metrics,
        }

    batch_manager = request.app.state.whisper_batch_manager
    benchmark_id = uuid.uuid4().hex[:10]

    # Every repeat is its own job, exactly like concurrent callers: the run
    # therefore measures the scheduler's real batching and fairness rules.
    run_tasks = [
        asyncio.create_task(
            batch_manager.submit_job(
                segments_per_run,
                f"benchmark-{benchmark_id}-{repeat_index}",
                processing_key,
            )
        )
        for repeat_index in range(repeat_count)
    ]
    try:
        per_run_results = await asyncio.gather(*run_tasks)
    except RuntimeError as exc:
        for task in run_tasks:
            task.cancel()
        await asyncio.gather(*run_tasks, return_exceptions=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    batch_results = [result for run_results in per_run_results for result in run_results]

    total_wall_time_ms = round((time.perf_counter() - batch_started_at) * 1000)
    transcripts: List[str] = []
    result_index = 0
    for _ in range(repeat_count):
        segment_texts: List[str] = []
        for _ in range(chunks_per_run):
            segment_result = batch_results[result_index]
            result_index += 1
            segment_texts.append(segment_result.text)
            batch_ids.append(segment_result.batch_id)
        transcript = combine_transcription_chunks(segment_texts)
        if repetition_filter_enabled(request.headers.get(REPETITION_FILTER_HEADER)):
            transcript = filter_repeated_patterns(transcript)
        transcripts.append(transcript)

    normalized_transcripts = {transcript.strip() for transcript in transcripts}
    wall_seconds = total_wall_time_ms / 1000 if total_wall_time_ms > 0 else 0.0
    peak_metrics = _read_peak_vram_metrics(cuda_index)

    return {
        "ok": True,
        "workflow": _benchmark_workflow(model_id),
        "model_id": model_id,
        "transcription_language": effective_language,
        "repeat_count": repeat_count,
        "audio_seconds": audio_seconds,
        "total_audio_seconds": total_audio_seconds,
        "chunks_per_run": chunks_per_run,
        "total_chunks": total_chunks,
        "batches_used": len(set(batch_ids)),
        "total_wall_time_ms": total_wall_time_ms,
        "avg_wall_time_per_run_ms": round(total_wall_time_ms / repeat_count, 2),
        "rtf": round(total_audio_seconds / wall_seconds, 3) if wall_seconds > 0 else None,
        "transcripts_match": len(normalized_transcripts) <= 1,
        "transcript": transcripts[0] if transcripts else "",
        **peak_metrics,
    }


def create_admin_api(app: FastAPI) -> FastAPI:
    # A failed selection rolls the settings back, so nothing else may change them while one runs.
    model_select_lock = asyncio.Lock()

    # --- Auth: username/password login backed by an httpOnly session cookie ---
    @app.get("/api/admin/auth/setup")
    async def admin_auth_setup():
        """Public: whether the first-login flow (default credentials) is still pending. Login page hint only."""
        store = get_auth_store()
        return {"setup_required": store.load_error is None and store.setup_required()}

    @app.post("/api/admin/auth/login")
    async def admin_login(payload: LoginPayload, request: Request, response: Response):
        require_same_origin(request)
        client = client_key(request)
        retry_after = login_rate_limiter.begin(client)
        if retry_after:
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed logins. Try again in {retry_after} s.",
                headers={"Retry-After": str(retry_after)},
            )
        store = get_auth_store()
        if store.load_error:
            raise HTTPException(status_code=503, detail="The account store could not be read. Check the server log.")
        user = await run_password_work(store.verify_user, payload.username, payload.password)
        if not user:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        login_rate_limiter.succeeded(client)
        token = store.create_session(user["username"])
        store.touch_login(user["username"])
        set_session_cookie(response, request, token)
        return {"username": user["username"], "must_change_password": bool(user.get("must_change_password"))}

    @app.post("/api/admin/auth/logout")
    async def admin_logout(request: Request, response: Response, _: dict = Depends(require_session)):
        get_auth_store().delete_session(request.cookies.get(SESSION_COOKIE_NAME))
        clear_session_cookie(response)
        return {"ok": True}

    @app.get("/api/admin/auth/whoami")
    async def admin_whoami(ctx: dict = Depends(require_session)):
        return {
            "username": ctx["username"],
            "must_change_password": ctx["must_change_password"],
            "expires_at": ctx.get("expires_at"),
        }

    @app.post("/api/admin/auth/change-password")
    async def admin_change_password(
        payload: ChangePasswordPayload,
        request: Request,
        response: Response,
        ctx: dict = Depends(require_session),
    ):
        store = get_auth_store()
        if not await run_password_work(store.verify_user, ctx["username"], payload.current_password):
            raise HTTPException(status_code=400, detail="Current password is incorrect.")
        await run_password_work(store.set_password, ctx["username"], payload.new_password)
        # set_password invalidated the caller's old session; issue a fresh one so they stay in.
        token = store.create_session(ctx["username"])
        set_session_cookie(response, request, token)
        return {"ok": True, "must_change_password": False}

    # --- Client API keys (admin-managed; gate /transcribe/, /v1/audio/transcriptions, /v1/models, /v2/audio/process) ---
    @app.get("/api/admin/api-keys")
    async def admin_list_api_keys(_: dict = Depends(require_admin)):
        return {"keys": get_auth_store().list_api_keys()}

    @app.post("/api/admin/api-keys")
    async def admin_create_api_key(payload: CreateApiKeyPayload, _: dict = Depends(require_admin)):
        return get_auth_store().create_api_key(payload.alias)

    @app.delete("/api/admin/api-keys/{key_id}")
    async def admin_delete_api_key(key_id: str, _: dict = Depends(require_admin)):
        if not get_auth_store().delete_api_key(key_id):
            raise HTTPException(status_code=404, detail="API key not found.")
        return Response(status_code=204)

    # --- Performance graph (shared G3 contract, schema 1) ---
    @app.get("/api/admin/perf")
    async def admin_perf(request: Request, _: dict = Depends(require_admin)):
        batch_manager = getattr(request.app.state, "whisper_batch_manager", None)
        return await asyncio.to_thread(perf_snapshot, batch_manager)

    @app.get("/api/admin/settings")
    async def admin_get_settings(_: dict[str, str] = Depends(require_admin)):
        return _settings_response()

    @app.put("/api/admin/settings")
    async def admin_update_settings(
        payload: AdminSettingsPayload,
        request: Request,
        _: dict[str, str] = Depends(require_admin),
    ):
        if model_select_lock.locked():
            raise HTTPException(status_code=409, detail="A model selection or another save is running, save again when it has finished.")

        # Held for the whole save: a served-models apply or a model selection must not run its own apply alongside
        # this one from an outdated snapshot.
        async with model_select_lock:
            if hasattr(payload, "model_dump"):
                payload_data = payload.model_dump(exclude_unset=True, exclude_none=True)
            else:
                payload_data = payload.dict(exclude_unset=True, exclude_none=True)

            # A form loaded before the predecessor model was removed still names it; it means the model that replaced it.
            expected_local_model = payload_data.pop("expected_local_model", None)
            if expected_local_model is not None:
                expected_local_model = migrate_legacy_model_id(expected_local_model)
            _apply_token_update(payload_data)

            with settings_lock:
                previous_settings = current_settings.copy()
                # A form of another model holds that model's tuned values, its language included. /transcribe/ and
                # /v1/audio/transcriptions cannot send a language, so saving it would silently move those clients.
                if expected_local_model is not None and expected_local_model != previous_settings["local_model"]:
                    raise HTTPException(status_code=409, detail=ACTIVE_MODEL_CHANGED)
                merged = {**previous_settings, **payload_data}
                if "local_model" not in payload_data:
                    merged = _without_shadowing_default_overrides(merged, previous_settings, payload_data)
                if "local_model" in payload_data:
                    # A new default that is not served yet takes the old default's place in loaded_models.
                    merged = with_default_model(
                        {**merged, "local_model": previous_settings["local_model"]},
                        migrate_legacy_model_id(str(payload_data["local_model"])),
                    )
                merged_settings = normalize_settings(merged)
                # The previous settings too: when this PUT changes local_model they are what the old model ran with.
                saved_settings = _store_settings(with_model_profiles(merged_settings, previous_settings, merged_settings))

            set_history_audio_enabled(saved_settings.get("debug_retain_history_audio", False) is True)

            # Only the models whose load values changed are (re)loaded; the others keep serving.
            load_results = await _apply_served_models(request, previous_settings, saved_settings)
            model_settings_changed = bool(load_results) or set(configured_model_ids(previous_settings)) != set(
                configured_model_ids(saved_settings)
            )
            default_model = saved_settings["local_model"]
            model_loaded = None
            load_error = None
            if default_model in load_results:
                load_error = load_results[default_model]
                model_loaded = load_error is None
            elif load_results:
                model_loaded = all(error is None for error in load_results.values())
                load_error = next((error for error in load_results.values() if error), None)

            await _reprepare_voice_models(request, previous_settings, saved_settings)

            return {
                "ok": True,
                "model_reloaded": model_settings_changed,
                "model_loaded": model_loaded,
                "load_error": load_error,
                "load_errors": {model_id: error for model_id, error in load_results.items() if error},
                **_settings_response(),
            }

    # --- Settings presets (built-in GPU tiers + saved ones; loading fills the form, Save applies) ---
    @app.get("/api/admin/settings/presets")
    async def admin_list_presets(model_id: str | None = None, _: dict[str, str] = Depends(require_admin)):
        return {"presets": await asyncio.to_thread(resolve_presets, model_id)}

    @app.put("/api/admin/settings/presets/{name}")
    async def admin_save_preset(name: str, payload: PresetPayload, _: dict[str, str] = Depends(require_admin)):
        try:
            preset = await asyncio.to_thread(save_user_preset, name, payload.values)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "preset": preset}

    @app.delete("/api/admin/settings/presets/{name}")
    async def admin_delete_preset(name: str, _: dict[str, str] = Depends(require_admin)):
        try:
            deleted = await asyncio.to_thread(delete_user_preset, name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"No saved preset '{name[:100]}'.")
        return {"ok": True}

    @app.get("/api/admin/models")
    async def admin_get_models(storage_path: str | None = None, _: dict[str, str] = Depends(require_admin)):
        return {"models": _model_rows(_effective_model_storage_path(storage_path))}

    @app.post("/api/admin/models/select")
    async def admin_select_model(
        payload: AdminModelSelectPayload,
        request: Request,
        _: dict[str, str] = Depends(require_admin),
    ):
        model_id = migrate_legacy_model_id(payload.model_id)
        if model_id not in LOCAL_ASR_MODEL_MAP.values():
            raise HTTPException(status_code=400, detail=f"Unsupported model id '{model_id}'.")
        if model_select_lock.locked():
            raise HTTPException(status_code=409, detail="Another model selection is still running.")

        async with model_select_lock:
            previous_settings = _settings_snapshot()
            already_active = model_id == previous_settings["local_model"]
            if already_active and is_local_model_loaded(model_id):
                return {
                    "ok": True,
                    "model_reloaded": False,
                    "model_loaded": True,
                    "load_error": None,
                    "load_errors": {},
                    **_settings_response(),
                }

            # A load would fetch a missing model while holding the GPU lock and stall every request behind it.
            rows = list_model_statuses(previous_settings["local_model_cache_path"])
            status = next((row["status"] for row in rows if row["id"] == model_id), "missing")
            if status != "ready":
                raise HTTPException(
                    status_code=409,
                    detail=f"Model '{model_id}' is not downloaded (status: {status}). Download it first.",
                )

            # The way to retry a failed load. The selection stays, so there is nothing to restore.
            if already_active:
                load_error = await _load_model_or_error(request, model_settings(previous_settings, model_id))
                if load_error:
                    raise HTTPException(status_code=500, detail=f"Model '{model_id}' could not be loaded. Cause: {load_error}")
                return {
                    "ok": True,
                    "model_reloaded": True,
                    "model_loaded": True,
                    "load_error": None,
                    "load_errors": {},
                    **_settings_response(),
                }

            selected_settings = with_default_model(
                {**previous_settings, **model_selection_values(previous_settings, model_id)}, model_id
            )
            with settings_lock:
                saved_settings = _store_settings(
                    with_model_profiles(selected_settings, previous_settings, selected_settings)
                )

            try:
                load_results = await _apply_served_models(request, previous_settings, saved_settings)
                load_error = load_results.get(model_id)
                if model_id not in load_results and not is_local_model_loaded(model_id):
                    load_error = await _load_model_or_error(request, model_settings(saved_settings, model_id))
            except asyncio.CancelledError:
                # Nobody is left to report a failure to, so the broken selection must not stay saved.
                if not is_local_model_loaded(model_id):
                    _restore_selection(previous_settings)
                    _fail_over_queued_jobs(request, saved_settings)
                raise

            if load_error:
                restored_settings = _restore_selection(previous_settings)
                _fail_over_queued_jobs(request, saved_settings)
                restore_results = await _apply_served_models(request, saved_settings, restored_settings)
                restore_error = restore_results.get(restored_settings["local_model"])
                if restored_settings["local_model"] not in restore_results and not is_local_model_loaded(
                    restored_settings["local_model"]
                ):
                    restore_error = await _load_model_or_error(
                        request, model_settings(restored_settings, restored_settings["local_model"])
                    )
                detail = f"Model '{model_id}' could not be loaded, the previous selection was restored. Cause: {load_error}"
                if restore_error:
                    detail = f"{detail} Reloading '{restored_settings['local_model']}' failed too: {restore_error}"
                raise HTTPException(status_code=500, detail=detail)

            await _reprepare_voice_models(request, previous_settings, saved_settings)
            return {
                "ok": True,
                "model_reloaded": True,
                "model_loaded": True,
                "load_error": None,
                "load_errors": {},
                **_settings_response(),
            }

    @app.put("/api/admin/models/served")
    async def admin_set_served_models(
        payload: AdminServedModelsPayload,
        request: Request,
        _: dict[str, str] = Depends(require_admin),
    ):
        """Set loaded_models (+ the default) and apply it: unload removed models, load added ones, reload an entry
        whose load values changed, retry served models that are not resident. Other models keep serving.

        Only downloaded models can be added (a load would otherwise download while holding the GPU lock). A model
        that fails to load stays served and is reported (serving_state "failed"); the admin unticks or retries it.
        """

        entries = [dict(entry) for entry in payload.loaded_models]
        if not entries:
            raise HTTPException(status_code=400, detail="At least one model must be loaded.")
        valid = set(LOCAL_ASR_MODEL_MAP.values())
        ids: List[str] = []
        for entry in entries:
            model_id = migrate_legacy_model_id(str(entry.get("id") or "").strip())
            if model_id not in valid:
                raise HTTPException(status_code=400, detail=f"Unsupported model id '{model_id}'.")
            if model_id in ids:
                raise HTTPException(status_code=400, detail=f"Model '{model_id}' is listed twice.")
            unknown = sorted(set(entry) - {"id", *LOADED_MODEL_OVERRIDE_KEYS})
            if unknown:
                raise HTTPException(
                    status_code=400, detail=f"Unknown per-model settings for '{model_id}': {', '.join(unknown)}."
                )
            entry["id"] = model_id
            ids.append(model_id)
        default_model = migrate_legacy_model_id(str(payload.default_model or "").strip()) or None
        if default_model is not None and default_model not in ids:
            raise HTTPException(status_code=400, detail=f"The default model '{default_model}' is not loaded.")
        if model_select_lock.locked():
            raise HTTPException(status_code=409, detail="A model selection is still running.")

        async with model_select_lock:
            previous_settings = _settings_snapshot()
            previous_ids = configured_model_ids(previous_settings)
            rows = {row["id"]: row["status"] for row in list_model_statuses(previous_settings["local_model_cache_path"])}
            for model_id in ids:
                if model_id not in previous_ids and rows.get(model_id, "missing") != "ready":
                    raise HTTPException(
                        status_code=409,
                        detail=f"Model '{model_id}' is not downloaded (status: {rows.get(model_id, 'missing')}). "
                        "Download it first.",
                    )
            if default_model is None:
                default_model = previous_settings["local_model"] if previous_settings["local_model"] in ids else ids[0]

            updated = {**previous_settings, "loaded_models": entries}
            if default_model != previous_settings["local_model"]:
                # A new default is a model selection: its tuned values move to the top level, the old ones to the
                # old default's profile (the settings form edits the default model).
                updated = {**updated, **model_selection_values(previous_settings, default_model)}
            updated["local_model"] = default_model
            normalized = normalize_settings(updated)
            with settings_lock:
                saved_settings = _store_settings(with_model_profiles(normalized, previous_settings, normalized))

            load_results = await _apply_served_models(request, previous_settings, saved_settings, load_missing=True)
            await _reprepare_voice_models(request, previous_settings, saved_settings)
            return {
                "ok": True,
                "model_reloaded": bool(load_results) or set(previous_ids) != set(ids),
                "model_loaded": all(error is None for error in load_results.values()) if load_results else None,
                "load_error": next((error for error in load_results.values() if error), None),
                "load_errors": {model_id: error for model_id, error in load_results.items() if error},
                **_settings_response(),
            }

    @app.post("/api/admin/models/download")
    async def admin_download_model(payload: AdminModelActionPayload, _: dict[str, str] = Depends(require_admin)):
        try:
            job = queue_model_download(
                migrate_legacy_model_id(payload.model_id),
                _effective_model_storage_path(payload.storage_path),
                payload.huggingface_token,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "job": job,
            "models": _model_rows(_effective_model_storage_path(payload.storage_path)),
        }

    @app.post("/api/admin/models/delete")
    async def admin_delete_model(payload: AdminModelActionPayload, _: dict[str, str] = Depends(require_admin)):
        # The selection may be loading this model, or need it to roll back to.
        if model_select_lock.locked():
            raise HTTPException(status_code=409, detail="A model selection is running, delete again when it has finished.")
        settings_snapshot = _settings_snapshot()
        if payload.model_id == settings_snapshot["local_model"]:
            raise HTTPException(
                status_code=409,
                detail=f"Model '{payload.model_id}' is the active model. Select another model before deleting it.",
            )
        if payload.model_id in configured_model_ids(settings_snapshot):
            raise HTTPException(
                status_code=409,
                detail=f"Model '{payload.model_id}' is served (Loaded). Untick it before deleting it.",
            )
        # No migrate_legacy_model_id here: a request to delete the removed model must not delete its successor.
        try:
            result = delete_model_cache(payload.model_id, _effective_model_storage_path(payload.storage_path))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            **result,
            "models": _model_rows(_effective_model_storage_path(payload.storage_path)),
        }

    @app.get("/api/admin/stats")
    async def admin_stats(_: dict[str, str] = Depends(require_admin)):
        with history_lock:
            history_items = list(transcription_history)
        recent_history = get_history_snapshot(limit=25)
        total_requests = len(history_items)
        total_duration_values = [entry.get("total_duration_ms", 0) for entry in history_items if entry.get("total_duration_ms") is not None]
        transcription_values = [entry.get("transcription_duration_ms", 0) for entry in history_items if entry.get("transcription_duration_ms") is not None]

        return {
            "summary": {
                "total_requests": total_requests,
                "failed_batches": int(_failed_batch_count()),
                "avg_total_duration_ms": round(mean(total_duration_values), 2) if total_duration_values else None,
                "avg_transcription_duration_ms": round(mean(transcription_values), 2) if transcription_values else None,
            },
            "history": recent_history,
        }

    @app.get("/api/admin/history/{history_id}/audio")
    async def admin_history_audio(
        history_id: str,
        _: dict[str, str] = Depends(require_admin),
    ):
        lease = acquire_history_audio(history_id)
        if lease is None:
            raise HTTPException(status_code=404, detail="Debug audio is unavailable or has expired.")
        try:
            return _HistoryAudioFileResponse(
                lease.path,
                lease=lease,
                media_type=lease.content_type,
                filename=lease.filename,
                headers={
                    "Cache-Control": "private, no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        except Exception:
            lease.release()
            raise

    @app.post("/api/admin/history/{history_id}/retry")
    async def admin_retry_history_audio(
        history_id: str,
        request: Request,
        _: dict[str, str] = Depends(require_admin),
    ):
        source_entry = get_history_entry(history_id)
        retry_mode = str((source_entry or {}).get("retry_mode") or "")
        if retry_mode not in {"transcript", "transcript_embedding"}:
            if source_entry is None:
                raise HTTPException(status_code=404, detail="History item was not found.")
            raise HTTPException(status_code=422, detail="This history mode cannot be retried directly.")

        lease = acquire_history_audio(history_id)
        if lease is None:
            raise HTTPException(status_code=404, detail="Debug audio is unavailable or has expired.")
        if not begin_history_retry(history_id):
            lease.release()
            raise HTTPException(status_code=409, detail="A retry for this history item is already running.")

        retry_id = uuid.uuid4().hex
        request_started = time.monotonic()
        # GET /v1/load: the retry runs a full transcript on the card; the middleware does not see this path.
        load_tracker = get_load_tracker()
        load_scope = load_tracker.track(client_id_for_request(request)) if load_tracker is not None else nullcontext()
        load_scope.__enter__()  # fail-open: track() swallows its own errors
        try:
            from .genesis_whisper_server_v2 import _generate_embedding, _record_log, _transcribe_audio

            try:
                with open(lease.path, "rb") as retained_file:
                    decode_started = time.monotonic()
                    audio = await asyncio.to_thread(load_audio_file, retained_file, lease.filename)
                    decode_ms = round((time.monotonic() - decode_started) * 1000)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Retained audio could not be decoded: {exc}") from exc

            transcript, transcription_ms, _, model_id, language = await _transcribe_audio(request, audio)
            transcript = filter_repeated_patterns(transcript)
            embedding_ms: int | None = None
            warnings: list[dict[str, str]] = list(language.warnings)
            if retry_mode == "transcript_embedding":
                embedding_started = time.monotonic()
                try:
                    await _generate_embedding(request, audio)
                except ValueError as exc:
                    embedding_ms = round((time.monotonic() - embedding_started) * 1000)
                    warnings.append({"code": "VOICE_EMBEDDING_UNAVAILABLE", "message": str(exc)})
                else:
                    embedding_ms = round((time.monotonic() - embedding_started) * 1000)

            total_ms = round((time.monotonic() - request_started) * 1000)
            _record_log(
                request,
                retry_id,
                retry_mode,
                model_id,
                total_ms,
                transcription_ms,
                embedding_ms,
                transcript,
                retry_of=history_id,
                existing_blob_id=lease.blob_id,
            )
            timings: dict[str, int] = {
                "decode": decode_ms,
                "transcription": transcription_ms,
                "total": total_ms,
            }
            if embedding_ms is not None:
                timings["embedding"] = embedding_ms
            return {
                "ok": True,
                "history_id": retry_id,
                "retry_of": history_id,
                "mode": retry_mode,
                "status": "partial" if warnings else "completed",
                "timings_ms": timings,
                "transcript": transcript,
                "warnings": warnings,
            }
        except HTTPException:
            raise
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            load_scope.__exit__(None, None, None)
            end_history_retry(history_id)
            lease.release()

    @app.get("/api/admin/queue")
    async def admin_queue(request: Request, _: dict[str, str] = Depends(require_admin)):
        batch_manager = request.app.state.whisper_batch_manager
        return batch_manager.snapshot()

    @app.post("/api/admin/benchmark")
    async def admin_benchmark(
        request: Request,
        file: UploadFile = File(..., description="Audio or video file for the benchmark."),
        repeat_count: int = Form(1),
        model_id: str | None = Form(None),
        _: dict[str, str] = Depends(require_admin),
    ):
        if repeat_count < 1 or repeat_count > 64:
            raise HTTPException(status_code=400, detail="Repeats must be between 1 and 64.")
        try:
            benchmark_model = resolve_model_name(model_id, _settings_snapshot()) if model_id else None
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=409, detail=f"{exc}. Benchmarks run on served models only.") from exc

        filename = file.filename or "benchmark-audio"
        try:
            audio_data = await asyncio.to_thread(load_audio_file, file.file, filename)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not process the audio file: {exc}") from exc

        benchmark_result = await _run_admin_benchmark(request, audio_data, repeat_count, benchmark_model)
        benchmark_result["file_name"] = filename
        return benchmark_result

    return app
