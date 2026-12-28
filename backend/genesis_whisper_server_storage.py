import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from .genesis_whisper_server_globals import (
    COHERE_V2_MODEL_ID,
    LOCAL_ASR_MODEL_MAP,
    LOG_FILE,
    LOGS_DIR,
    PROJECT_ROOT,
    SETTINGS_FILE,
    SETTINGS_SEED_FILE,
    SUPPORTED_LANGUAGE_VALUES,
    SUPPORTED_MODEL_PRECISION_VALUES,
    migrate_legacy_model_id,
    uses_cohere_v2_backend,
)


load_dotenv(os.path.join(PROJECT_ROOT, ".env"), override=False)

# Allowed values of redimnet_max_batch_size: the power-of-two CUDA batch buckets ReDimNet is warmed for.
REDIMNET_MAX_BATCH_SIZE_VALUES = (1, 2, 4, 8)


DEFAULT_SETTINGS: Dict[str, Any] = {
    "local_model": COHERE_V2_MODEL_ID,
    "local_gpu_device": "auto",
    # bf16 measured faster than fp16 on Cohere 2.0 with the same text. It is the default of the default model only,
    # see default_model_precision.
    "local_model_precision": "bf16",
    "local_model_cache_path": ".\\models",
    "transcription_language": "auto",
    "batch_max_segments": 16,
    "batch_max_audio_seconds": 100.0,
    "scheduler_long_job_min_chunks": 5,
    "scheduler_max_parallel_long_jobs": 2,
    "scheduler_first_chunk_fast_path": True,
    "cuda_memory_trim_after_batch": True,
    "cohere_cuda_graphs": True,
    "cohere_language_detection": True,
    "redimnet_max_batch_size": 8,
    "debug_retain_history_audio": False,
    "huggingface_token": "",
    # Explicit seg-3.0 checkpoint for the diarization; empty = find it in the local HF cache. (The keys of the removed
    # G3_DIA integration, diarization_engine / dia_server_base_url / dia_api_key, language_detection_model of the
    # removed Whisper language detector and batch_wait_time_ms of the removed batch wait are not settings any more:
    # an old settings file, model profile or preset that still has them loads, normalize_settings drops them and the
    # next save leaves them out.)
    "segmentation_model_path": "",
    # Live speaker turns in transcript mode; offered only while the seg-3.0 checkpoint is usable.
    "speaker_turns_enabled": True,
    # /v1/audio/transcriptions with a model name that is no catalog model at all (e.g. a client's own default):
    # False = 404 model_not_loaded, True = the default model. A catalog id that is not in loaded_models is always 404.
    "unknown_model_fallback": False,
    "model_profiles": {},
    # "loaded_models" (the models this server serves, see _normalize_loaded_models) is deliberately not listed here:
    # without the key it is derived from local_model, so DEFAULT_SETTINGS plus any local_model stays consistent.
}

# Keys a preset may set: model choice, device, precision, batching, scheduler and VRAM behaviour. Machine-specific
# values (local_model_cache_path), secrets (huggingface_token), the transcription language
# and the debug audio switch stay out, so loading a preset never touches them. So does language detection
# (cohere_language_detection): it decides what "auto" means, not how much VRAM a tier needs (Cohere 2.0 detects with
# its own weights), and a preset must not switch it off silently.
PRESET_KEYS: Tuple[str, ...] = (
    "local_model",
    "local_gpu_device",
    "local_model_precision",
    "batch_max_segments",
    "batch_max_audio_seconds",
    "scheduler_long_job_min_chunks",
    "scheduler_max_parallel_long_jobs",
    "scheduler_first_chunk_fast_path",
    "cuda_memory_trim_after_batch",
    "cohere_cuda_graphs",
    "redimnet_max_batch_size",
)

# What each model remembers in model_profiles. The device stays out: it belongs to the machine, not to the model.
MODEL_TUNED_KEYS: Tuple[str, ...] = tuple(
    key for key in PRESET_KEYS if key not in ("local_model", "local_gpu_device")
) + ("transcription_language",)

# The admin form per backend, a field is listed only where the code of that backend really reads it. Parakeet's ONNX
# weights ignore the precision and the engine ignores the language.
_COMMON_MODEL_FIELDS: Tuple[str, ...] = (
    "local_gpu_device",
    "batch_max_segments",
    "batch_max_audio_seconds",
    "scheduler_long_job_min_chunks",
    "scheduler_max_parallel_long_jobs",
    "scheduler_first_chunk_fast_path",
    "cuda_memory_trim_after_batch",
    "redimnet_max_batch_size",
)
MODEL_SETTINGS_FIELDS: Dict[str, Tuple[str, ...]] = {
    "whisper": _COMMON_MODEL_FIELDS + ("local_model_precision", "transcription_language"),
    # Cohere 2.0 is its own language detector (no detection model to choose); its CUDA graphs are the decoder-step
    # and encoder graphs of genesis_whisper_server_cohere_v2_graphs.
    "cohere_transcribe_v2": _COMMON_MODEL_FIELDS
    + (
        "local_model_precision",
        "transcription_language",
        "cohere_cuda_graphs",
        "cohere_language_detection",
    ),
    "parakeet": _COMMON_MODEL_FIELDS,
}
SERVICE_SETTINGS_FIELDS: Tuple[str, ...] = (
    "local_model_cache_path",
    "huggingface_token",
    "segmentation_model_path",
    "speaker_turns_enabled",
    "debug_retain_history_audio",
    "unknown_model_fallback",
)

# Per-model overrides an entry of loaded_models may carry (missing = the value the model runs with today: the
# top-level settings for the default model, its model profile or start tier for any other, see
# genesis_whisper_server_models.model_settings). Only what the per-model code path reads: the load (device,
# precision, Cohere CUDA graphs), the inference batch size and the language used when a request names none. The
# scheduler, ReDimNet and the CUDA trim are one per process and stay service-wide.
LOADED_MODEL_OVERRIDE_KEYS: Tuple[str, ...] = (
    "local_gpu_device",
    "local_model_precision",
    "batch_max_segments",
    "cohere_cuda_graphs",
    "transcription_language",
)


def default_model_precision(model_id: str) -> str:
    """The precision a model runs with when none is saved: bf16 for Cohere 2.0 (measured), fp16 for the others.

    The bf16 measurement covers Cohere 2.0 only, so a Whisper model without a saved precision keeps fp16. Parakeet
    ignores the value.
    """
    return DEFAULT_SETTINGS["local_model_precision"] if uses_cohere_v2_backend(model_id) else "fp16"


def normalize_redimnet_max_batch_size(value: Any) -> int:
    """Largest ReDimNet CUDA batch bucket (1/2/4/8); the reserved pool scales with it.

    RTX 5090: 746 / 1442 / 2816 MiB reserved for 2 / 4 / 8. Other numbers snap down to the next allowed
    bucket (6 -> 4, 0 or negative -> 1, above 8 -> 8); a non-number falls back to the default.
    """

    if isinstance(value, bool):
        return DEFAULT_SETTINGS["redimnet_max_batch_size"]
    try:
        configured = int(value)
    except (TypeError, ValueError):
        return DEFAULT_SETTINGS["redimnet_max_batch_size"]
    allowed = [size for size in REDIMNET_MAX_BATCH_SIZE_VALUES if size <= configured]
    return max(allowed) if allowed else REDIMNET_MAX_BATCH_SIZE_VALUES[0]


def model_profile_values(settings: Dict[str, Any]) -> Dict[str, Any]:
    return {key: settings[key] for key in MODEL_TUNED_KEYS if key in settings}


def with_model_profiles(settings: Dict[str, Any], *sources: Dict[str, Any]) -> Dict[str, Any]:
    """settings with the tuned values of each source stored under that source's local_model, later sources win."""
    profiles = dict(settings.get("model_profiles") or {})
    for source in sources:
        profiles[source["local_model"]] = model_profile_values(source)
    return {**settings, "model_profiles": profiles}


def _normalize_model_profiles(profiles: Any) -> Dict[str, Dict[str, Any]]:
    """Known model ids only, each value checked exactly like a saved setting.

    The profile of a removed model moves to its successor, unless the successor already has its own.
    """
    if not isinstance(profiles, dict):
        return {}
    valid_models = set(LOCAL_ASR_MODEL_MAP.values())
    normalized: Dict[str, Dict[str, Any]] = {}
    inherited: Dict[str, Dict[str, Any]] = {}
    for saved_model_id, values in profiles.items():
        model_id = migrate_legacy_model_id(saved_model_id)
        if model_id not in valid_models or not isinstance(values, dict):
            continue
        sent = model_profile_values(values)
        # With the model, so an invalid precision falls back to this model's default.
        checked = normalize_settings({**sent, "local_model": model_id})
        if sent:
            target = normalized if model_id == saved_model_id else inherited
            target[model_id] = {key: checked[key] for key in sent}
    return {**inherited, **normalized}


def _normalize_loaded_models(value: Any, local_model: str) -> List[Dict[str, Any]]:
    """loaded_models: catalog ids only, no repeats, order kept, each override checked like a saved setting.

    An entry is ``{"id": ..., <LOADED_MODEL_OVERRIDE_KEYS>...}``; a bare id string is accepted, unknown keys are
    dropped.
    Missing, empty or unusable (an old settings file): ``[{"id": local_model}]``, so such a file serves exactly what
    it served before.
    """
    valid_models = set(LOCAL_ASR_MODEL_MAP.values())
    entries: List[Dict[str, Any]] = []
    seen = set()
    for raw in value if isinstance(value, list) else []:
        if isinstance(raw, str):
            raw = {"id": raw}
        if not isinstance(raw, dict):
            continue
        model_id = migrate_legacy_model_id(str(raw.get("id") or "").strip())
        if model_id not in valid_models or model_id in seen:
            continue
        seen.add(model_id)
        entry: Dict[str, Any] = {"id": model_id}
        sent = {
            key: raw[key]
            for key in LOADED_MODEL_OVERRIDE_KEYS
            if key in raw and raw[key] is not None and not (isinstance(raw[key], str) and not raw[key].strip())
        }
        if sent:
            # With the model, so an invalid precision falls back to this model's default.
            checked = normalize_settings({**sent, "local_model": model_id})
            entry.update({key: checked[key] for key in sent})
        entries.append(entry)
    return entries or [{"id": local_model}]


def with_default_model(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    """settings with model_id as local_model (the default model), its loaded_models kept consistent.

    A model that is not served yet takes the place of the previous default's entry (the single-model "switch" of
    the model selection and of a PUT with local_model); a model that is served already just becomes the default.
    """
    previous = str(settings.get("local_model") or "")
    entries = _normalize_loaded_models(settings.get("loaded_models"), previous or model_id)
    if not any(entry["id"] == model_id for entry in entries):
        replaced = False
        for index, entry in enumerate(entries):
            if entry["id"] == previous:
                entries[index] = {"id": model_id}
                replaced = True
                break
        if not replaced:
            entries.insert(0, {"id": model_id})
    return {**settings, "local_model": model_id, "loaded_models": entries}


def normalize_settings(settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    source = settings or {}
    normalized: Dict[str, Any] = {}
    valid_models = set(LOCAL_ASR_MODEL_MAP.values())

    # Silent here (this runs for every snapshot, preset and profile); load_settings logs the migration of a saved file.
    local_model = migrate_legacy_model_id(
        str(source.get("local_model", DEFAULT_SETTINGS["local_model"])).strip() or DEFAULT_SETTINGS["local_model"]
    )
    local_model = local_model if local_model in valid_models else DEFAULT_SETTINGS["local_model"]
    # The default model must be one of the served models; otherwise the first served one is the default.
    loaded_models = _normalize_loaded_models(source.get("loaded_models"), local_model)
    if local_model not in {entry["id"] for entry in loaded_models}:
        local_model = loaded_models[0]["id"]
    normalized["local_model"] = local_model
    normalized["loaded_models"] = loaded_models
    normalized["local_gpu_device"] = str(source.get("local_gpu_device", DEFAULT_SETTINGS["local_gpu_device"])).strip() or DEFAULT_SETTINGS["local_gpu_device"]
    fallback_precision = default_model_precision(normalized["local_model"])
    configured_precision = str(source.get("local_model_precision", fallback_precision)).strip().lower()
    normalized["local_model_precision"] = (
        configured_precision if configured_precision in SUPPORTED_MODEL_PRECISION_VALUES else fallback_precision
    )
    normalized["local_model_cache_path"] = str(source.get("local_model_cache_path", "")).strip()
    configured_language = str(source.get("transcription_language", DEFAULT_SETTINGS["transcription_language"])).strip().lower()
    normalized["transcription_language"] = (
        configured_language if configured_language in SUPPORTED_LANGUAGE_VALUES else DEFAULT_SETTINGS["transcription_language"]
    )
    normalized["huggingface_token"] = str(source.get("huggingface_token", "")).strip()
    normalized["segmentation_model_path"] = str(source.get("segmentation_model_path", "") or "").strip()
    configured_turns = source.get("speaker_turns_enabled", DEFAULT_SETTINGS["speaker_turns_enabled"])
    normalized["speaker_turns_enabled"] = (
        configured_turns if isinstance(configured_turns, bool) else DEFAULT_SETTINGS["speaker_turns_enabled"]
    )

    try:
        normalized["batch_max_segments"] = max(1, int(source.get("batch_max_segments", DEFAULT_SETTINGS["batch_max_segments"])))
    except (TypeError, ValueError):
        normalized["batch_max_segments"] = DEFAULT_SETTINGS["batch_max_segments"]

    try:
        normalized["batch_max_audio_seconds"] = max(1.0, float(source.get("batch_max_audio_seconds", DEFAULT_SETTINGS["batch_max_audio_seconds"])))
    except (TypeError, ValueError):
        normalized["batch_max_audio_seconds"] = DEFAULT_SETTINGS["batch_max_audio_seconds"]

    try:
        normalized["scheduler_long_job_min_chunks"] = max(
            1, int(source.get("scheduler_long_job_min_chunks", DEFAULT_SETTINGS["scheduler_long_job_min_chunks"]))
        )
    except (TypeError, ValueError):
        normalized["scheduler_long_job_min_chunks"] = DEFAULT_SETTINGS["scheduler_long_job_min_chunks"]

    # 0 means "no slot limit": every long job is scheduled immediately.
    try:
        normalized["scheduler_max_parallel_long_jobs"] = max(
            0, int(source.get("scheduler_max_parallel_long_jobs", DEFAULT_SETTINGS["scheduler_max_parallel_long_jobs"]))
        )
    except (TypeError, ValueError):
        normalized["scheduler_max_parallel_long_jobs"] = DEFAULT_SETTINGS["scheduler_max_parallel_long_jobs"]

    configured_fast_path = source.get(
        "scheduler_first_chunk_fast_path",
        DEFAULT_SETTINGS["scheduler_first_chunk_fast_path"],
    )
    normalized["scheduler_first_chunk_fast_path"] = (
        configured_fast_path
        if isinstance(configured_fast_path, bool)
        else DEFAULT_SETTINGS["scheduler_first_chunk_fast_path"]
    )

    configured_cuda_trim = source.get(
        "cuda_memory_trim_after_batch",
        DEFAULT_SETTINGS["cuda_memory_trim_after_batch"],
    )
    normalized["cuda_memory_trim_after_batch"] = (
        configured_cuda_trim
        if isinstance(configured_cuda_trim, bool)
        else DEFAULT_SETTINGS["cuda_memory_trim_after_batch"]
    )

    # Wirkt erst beim naechsten Modell-(Neu-)Laden; die Graphen werden beim Laden installiert.
    configured_cuda_graphs = source.get(
        "cohere_cuda_graphs",
        DEFAULT_SETTINGS["cohere_cuda_graphs"],
    )
    normalized["cohere_cuda_graphs"] = (
        configured_cuda_graphs
        if isinstance(configured_cuda_graphs, bool)
        else DEFAULT_SETTINGS["cohere_cuda_graphs"]
    )

    configured_language_detection = source.get(
        "cohere_language_detection",
        DEFAULT_SETTINGS["cohere_language_detection"],
    )
    normalized["cohere_language_detection"] = (
        configured_language_detection
        if isinstance(configured_language_detection, bool)
        else DEFAULT_SETTINGS["cohere_language_detection"]
    )

    normalized["redimnet_max_batch_size"] = normalize_redimnet_max_batch_size(
        source.get("redimnet_max_batch_size", DEFAULT_SETTINGS["redimnet_max_batch_size"])
    )

    configured_history_audio_debug = source.get(
        "debug_retain_history_audio",
        DEFAULT_SETTINGS["debug_retain_history_audio"],
    )
    normalized["debug_retain_history_audio"] = (
        configured_history_audio_debug
        if isinstance(configured_history_audio_debug, bool)
        else DEFAULT_SETTINGS["debug_retain_history_audio"]
    )

    configured_fallback = source.get("unknown_model_fallback", DEFAULT_SETTINGS["unknown_model_fallback"])
    normalized["unknown_model_fallback"] = (
        configured_fallback if isinstance(configured_fallback, bool) else DEFAULT_SETTINGS["unknown_model_fallback"]
    )

    normalized["model_profiles"] = _normalize_model_profiles(source.get("model_profiles"))

    return normalized


def load_settings() -> Dict[str, Any]:
    os.makedirs(LOGS_DIR, exist_ok=True)
    if not os.path.exists(SETTINGS_FILE):
        return DEFAULT_SETTINGS.copy()

    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as file_obj:
            saved = json.load(file_obj)
        normalized = normalize_settings(saved)
        saved_model = str(saved.get("local_model") or "").strip() if isinstance(saved, dict) else ""
        if saved_model and migrate_legacy_model_id(saved_model) != saved_model:
            # Replacing the active model is a model selection: values the operator already tuned for the successor
            # win over those of the removed model. Otherwise the successor would run with the removed model's values
            # and the next save would overwrite its profile with them.
            saved_profiles = saved.get("model_profiles")
            own_profile = (
                normalized["model_profiles"].get(normalized["local_model"])
                if isinstance(saved_profiles, dict) and isinstance(saved_profiles.get(normalized["local_model"]), dict)
                else None
            )
            if own_profile:
                normalized.update(own_profile)
            print(
                f"[INFO] Einstellungen: Modell '{saved_model}' wurde entfernt, "
                f"es wird '{normalized['local_model']}' "
                f"{'mit seinem gespeicherten Profil ' if own_profile else ''}verwendet."
            )
        return normalized
    except (json.JSONDecodeError, IOError) as exc:
        print(f"[FEHLER] Konnte Einstellungsdatei nicht laden: {exc}", file=sys.stderr)
        return DEFAULT_SETTINGS.copy()


def load_settings_seed() -> Dict[str, Any]:
    """First-start values from SETTINGS_SEED_FILE (written by docker/entrypoint.sh), known keys only; {} without one."""
    if not os.path.exists(SETTINGS_SEED_FILE):
        return {}
    try:
        with open(SETTINGS_SEED_FILE, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
    except (ValueError, OSError) as exc:  # ValueError covers JSONDecodeError and UnicodeDecodeError
        print(f"[FEHLER] Konnte Seed-Einstellungen nicht laden: {exc}", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items() if key in DEFAULT_SETTINGS}


def save_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_settings(settings)
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as file_obj:
            json.dump(normalized, file_obj, indent=4)
        print(f"[INFO] Einstellungen in '{SETTINGS_FILE}' gespeichert.")
    except IOError as exc:
        print(f"[FEHLER] Konnte Einstellungen nicht speichern: {exc}", file=sys.stderr)
    return normalized


def _open_private(path: str, flags: int) -> int:
    """open() opener: a new file is readable by the service account only (0600), an existing one keeps its rights."""
    return os.open(path, flags, 0o600)


def log_transcription(log_data: Dict[str, Any]):
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8", opener=_open_private) as file_obj:
            file_obj.write(json.dumps(log_data) + "\n")
    except IOError as exc:
        print(f"[FEHLER] Konnte Log-Eintrag nicht schreiben: {exc}", file=sys.stderr)
