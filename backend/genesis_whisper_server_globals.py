# genesis_whisper_server_globals.py
# Zentraler Ort fuer Konfigurationen, Konstanten und globale,
# thread-sichere Variablen fuer den lokalen Transkriptions-Server.

import os
import threading
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# --- Pfade und Konstanten ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
SETTINGS_FILE = os.path.join(LOGS_DIR, "genesis_whisper_settings.json")
# Machine-specific first-start values (docker/entrypoint.sh: the model cache volume). Read only while no settings
# file exists, see genesis_whisper_server_presets.load_settings_or_first_start_preset.
SETTINGS_SEED_FILE = os.path.join(LOGS_DIR, "genesis_whisper_settings.seed.json")
# Written by earlier versions: every transcript with its sender. Deleted by g3_debug while debug is off.
LEGACY_LOG_FILE = os.path.join(LOGS_DIR, "transcription_log.jsonl")
HISTORY_MAX_LEN = 100
BATCH_HISTORY_MAX_LEN = 50
JOB_HISTORY_MAX_LEN = 50
COHERE_FALLBACK_LANGUAGE = "de"
# Cohere Transcribe 2.0 (2.15B, Apache 2.0, not gated), native in transformers >= 5.27. It detects the spoken
# language itself (prompt <|unklang|>) but does not return it, see genesis_whisper_server_lid.
COHERE_V2_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
COHERE_V2_MODEL_URL = f"https://huggingface.co/{COHERE_V2_MODEL_ID}"
# The removed predecessor. Saved settings, presets and client requests may still name it; they get 2.0 instead
# (migrate_legacy_model_id), because an unknown id would otherwise be loaded as a Whisper checkpoint.
LEGACY_COHERE_MODEL_ID = "CohereLabs/cohere-transcribe-03-2026"
# ONNX export of NVIDIA's Parakeet TDT 0.6B v3, run through onnx-asr (no PyTorch weights involved).
PARAKEET_MODEL_ID = "istupakov/parakeet-tdt-0.6b-v3-onnx"
PARAKEET_ONNX_MODEL_NAME = "nemo-parakeet-tdt-0.6b-v3"

LOCAL_ASR_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "Cohere Transcribe 2.0 (2B)": {
        "value": COHERE_V2_MODEL_ID,
        "backend": "cohere_transcribe_v2",
        "default_language": "auto",
        "approx_size_gb": 4.3,
    },
    "Parakeet TDT 0.6B v3 (ONNX)": {
        "value": PARAKEET_MODEL_ID,
        "backend": "parakeet",
        "default_language": "auto",
        "approx_size_gb": 2.5,
    },
    "Whisper Large v3 Turbo": {
        "value": "openai/whisper-large-v3-turbo",
        "backend": "whisper",
        "default_language": "auto",
        "approx_size_gb": 1.6,
    },
    "Whisper Large v3": {
        "value": "openai/whisper-large-v3",
        "backend": "whisper",
        "default_language": "auto",
        "approx_size_gb": 3.1,
    },
    "Whisper Medium": {
        "value": "openai/whisper-medium",
        "backend": "whisper",
        "default_language": "auto",
        "approx_size_gb": 1.5,
    },
    "Whisper Small": {
        "value": "openai/whisper-small",
        "backend": "whisper",
        "default_language": "auto",
        "approx_size_gb": 0.5,
    },
    "Whisper Base": {
        "value": "openai/whisper-base",
        "backend": "whisper",
        "default_language": "auto",
        "approx_size_gb": 0.15,
    },
    "Whisper Tiny": {
        "value": "openai/whisper-tiny",
        "backend": "whisper",
        "default_language": "auto",
        "approx_size_gb": 0.1,
    },
}
LOCAL_ASR_MODEL_MAP: Dict[str, str] = {
    label: spec["value"] for label, spec in LOCAL_ASR_MODEL_SPECS.items()
}

SUPPORTED_LANGUAGE_OPTIONS: Dict[str, str] = {
    # Whisper and Cohere 2.0 detect the language themselves and Parakeet ignores it. With cohere_language_detection
    # on, Cohere 2.0 also serves as the detection model that labels every chunk (genesis_whisper_server_lid).
    "Auto detect": "auto",
    "German (de)": "de",
    "English (en)": "en",
    "French (fr)": "fr",
    "Italian (it)": "it",
    "Spanish (es)": "es",
    "Portuguese (pt)": "pt",
    "Greek (el)": "el",
    "Dutch (nl)": "nl",
    "Polish (pl)": "pl",
    "Arabic (ar)": "ar",
    "Vietnamese (vi)": "vi",
    "Chinese / Mandarin (zh)": "zh",
    "Japanese (ja)": "ja",
    "Korean (ko)": "ko",
    # Whisper and Parakeet only: Cohere Transcribe has no Ukrainian prompt token (see MODEL_BACKEND_LANGUAGES).
    "Ukrainian (uk)": "uk",
}
SUPPORTED_LANGUAGE_VALUES = set(SUPPORTED_LANGUAGE_OPTIONS.values())
# The languages Cohere Transcribe takes as its decoder prompt, in option order. Language detection only ever
# chooses among these, so a detected language is always one the ASR model can be prompted with. Spelled out: the
# option list also has languages Cohere cannot do (uk).
COHERE_LANGUAGE_CODES = ("de", "en", "fr", "it", "es", "pt", "el", "nl", "pl", "ar", "vi", "zh", "ja", "ko")
# The explicit languages each backend serves (request validation, /v2/capabilities models[].languages, which
# clients use to pick a model by language, so each list is the model's real one). Whisper knows all of them.
# Parakeet TDT 0.6b v3 transcribes 25 European languages (it detects the language itself and ignores the request's):
# of the options these, without ar, vi, zh, ja, ko.
_ALL_EXPLICIT_LANGUAGES = tuple(value for value in SUPPORTED_LANGUAGE_OPTIONS.values() if value != "auto")
PARAKEET_LANGUAGE_CODES = ("de", "en", "fr", "it", "es", "pt", "el", "nl", "pl", "uk")
MODEL_BACKEND_LANGUAGES: Dict[str, Tuple[str, ...]] = {
    "cohere_transcribe_v2": COHERE_LANGUAGE_CODES,
    "whisper": _ALL_EXPLICIT_LANGUAGES,
    "parakeet": PARAKEET_LANGUAGE_CODES,
}

SUPPORTED_MODEL_PRECISION_OPTIONS: Dict[str, str] = {
    "BF16": "bf16",
    "FP16": "fp16",
    "INT8 (bitsandbytes)": "int8_bnb",
    "FP32": "fp32",
}
SUPPORTED_MODEL_PRECISION_VALUES = set(SUPPORTED_MODEL_PRECISION_OPTIONS.values())


def migrate_legacy_model_id(model_id: str) -> str:
    """COHERE_V2_MODEL_ID for the removed Cohere 03-2026 id (any case, surrounding blanks), else ``model_id`` as is."""
    if str(model_id or "").strip().lower() == LEGACY_COHERE_MODEL_ID.lower():
        return COHERE_V2_MODEL_ID
    return model_id


def get_local_model_spec(model_id: str) -> Dict[str, str]:
    for spec in LOCAL_ASR_MODEL_SPECS.values():
        if spec["value"] == model_id:
            return spec
    return {"value": model_id, "backend": "whisper", "default_language": "auto"}


def get_local_model_backend(model_id: str) -> str:
    return get_local_model_spec(model_id)["backend"]


def get_local_model_label(model_id: str) -> str:
    for label, spec in LOCAL_ASR_MODEL_SPECS.items():
        if spec["value"] == model_id:
            return label
    return model_id


def model_supported_languages(model_id: str) -> Tuple[str, ...]:
    """The explicit languages (no "auto") a catalog model can transcribe, see MODEL_BACKEND_LANGUAGES."""
    return MODEL_BACKEND_LANGUAGES.get(get_local_model_backend(model_id), _ALL_EXPLICIT_LANGUAGES)


def is_local_model_loaded(model_id: str) -> bool:
    """Whether model_id is resident right now (its slot in loaded_asr_models holds weights)."""
    slot = loaded_asr_models.get(model_id)
    return bool(slot) and slot.get("model") is not None


def configured_model_ids(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """The ids of ``loaded_models`` (the models this server serves), in their saved order.

    Reads current_settings without an argument. A settings dict without the key (an old file before it was
    normalised, a test fixture) serves exactly its local_model, like before several models could be loaded.
    """
    if settings is None:
        with settings_lock:
            settings = current_settings.copy()
    entries = settings.get("loaded_models")
    ids: List[str] = []
    if isinstance(entries, list):
        for entry in entries:
            raw = entry.get("id") if isinstance(entry, dict) else entry
            model_id = migrate_legacy_model_id(str(raw or "").strip())
            if model_id and model_id not in ids:
                ids.append(model_id)
    if not ids:
        ids.append(migrate_legacy_model_id(str(settings.get("local_model") or COHERE_V2_MODEL_ID).strip()))
    return ids


def uses_whisper_backend(model_id: str) -> bool:
    return get_local_model_backend(model_id) == "whisper"


def uses_cohere_v2_backend(model_id: str) -> bool:
    return get_local_model_backend(model_id) == "cohere_transcribe_v2"


def uses_language_detection_backend(model_id: str) -> bool:
    """Backends whose "auto" goes through language detection (genesis_whisper_server_lid) when it is switched on.

    Cohere 2.0 could decode "auto" by itself, but detection gives every chunk, speaker and turn its language label
    (2.0 does not return the one it chose) and cuts language-pure superchunks. The detector is the loaded 2.0 model
    itself, so no other backend can have detection.
    """
    return uses_cohere_v2_backend(model_id)


def uses_parakeet_backend(model_id: str) -> bool:
    return get_local_model_backend(model_id) == "parakeet"


def uses_whole_audio_backend(model_id: str) -> bool:
    """Backends that take a whole recording per request (no 30 s Whisper windows).

    Their long recordings are cut into scheduler-visible superchunks, so live requests can run
    between the chunks of a bulk file.
    """
    return uses_cohere_v2_backend(model_id) or uses_parakeet_backend(model_id)


def cohere_language_detection_enabled() -> bool:
    """The admin switch ``cohere_language_detection``; a settings dict without the key counts as the default (on)."""
    with settings_lock:
        return current_settings.get("cohere_language_detection", True) is True


def language_detection_applies(model_id: str, language: str | None) -> bool:
    """Whether a request has to run language detection before ASR.

    Only Cohere 2.0 has it: it gets its language labels and language-pure chunks from it
    (uses_language_detection_backend). ``language`` is the request's override or, without one, the server setting;
    anything but "auto" is an explicit choice and wins. Whisper detects by itself and Parakeet ignores the language,
    so both keep "auto" untouched.
    """
    if not uses_language_detection_backend(model_id):
        return False
    if (language or "auto").strip().lower() != "auto":
        return False
    return cohere_language_detection_enabled()


def get_effective_transcription_language(model_id: str, configured_language: str) -> str:
    """The language a model really runs with for ``configured_language``.

    "auto" stays "auto" for every backend: Whisper and Cohere 2.0 identify the language themselves (2.0 with the
    prompt <|unklang|> when language detection does not resolve it per request) and Parakeet ignores it.
    """
    normalized_language = (configured_language or "auto").strip().lower()
    if normalized_language:
        return normalized_language
    return get_local_model_spec(model_id).get("default_language", "auto")


def resolve_local_model_cache_path(cache_path: str) -> str:
    normalized = str(cache_path or "").strip()
    if not normalized:
        return ""
    path = Path(normalized).expanduser()
    if not path.is_absolute():
        path = Path(PROJECT_ROOT) / path
    return str(path.resolve(strict=False))


# --- GPU-Geraeteerkennung ---
# Indizes folgen CUDA_DEVICE_ORDER=PCI_BUS_ID (backend/__init__.py), also cuda:N == nvidia-smi GPU N.
AVAILABLE_DEVICES: List[str] = ["Auto (Empfohlen)", "CPU"]
DEVICE_MAP_UI_TO_INTERNAL: Dict[str, str] = {"Auto (Empfohlen)": "auto", "CPU": "cpu"}
# Gesamtspeicher je CUDA-Karte in MiB (Index = cuda:N); die Zwei-Karten-Presets waehlen darueber die GPU.
CUDA_DEVICE_TOTAL_MIB: List[int] = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        device_props = torch.cuda.get_device_properties(i)
        total_mib = int(device_props.total_memory // (1024 * 1024))
        CUDA_DEVICE_TOTAL_MIB.append(total_mib)
        device_name = f"GPU {i} ({device_props.name}, {total_mib / 1024:.0f} GB)"
        AVAILABLE_DEVICES.append(device_name)
        DEVICE_MAP_UI_TO_INTERNAL[device_name] = f"cuda:{i}"

# --- Geteilter, thread-sicherer Zustand ---
settings_lock = threading.Lock()
model_load_lock = threading.Lock()
history_lock = threading.Lock()
batch_state_lock = threading.Lock()

current_settings: Dict[str, Any] = {}
# One slot per resident ASR model: model id -> {"model", "processor", "model_identifier", "model_backend",
# "cohere_graphs"}. Written only by genesis_whisper_server_local_asr_engine under model_load_lock; a model is
# loaded only when it is in loaded_models (or by an admin action), see load_local_asr_model.
loaded_asr_models: Dict[str, Dict[str, Any]] = {}
transcription_history = deque(maxlen=HISTORY_MAX_LEN)
batch_history = deque(maxlen=BATCH_HISTORY_MAX_LEN)
job_history = deque(maxlen=JOB_HISTORY_MAX_LEN)
batch_runtime_state: Dict[str, Any] = {
    "worker_running": False,
    "queue_size": 0,
    "pending_buffer_size": 0,
    "active_jobs": 0,
    "waiting_jobs": 0,
    "active_batch_id": None,
    "active_batch_size": 0,
    "active_batch_audio_seconds": 0.0,
    "active_batch_started_at": None,
    "active_batch_fast_path": False,
    "last_batch_completed_at": None,
    "last_batch_duration_ms": None,
    "last_error": None,
    "total_batches_processed": 0,
    "total_batches_failed": 0,
    "total_segments_processed": 0,
}
