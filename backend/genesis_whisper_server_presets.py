"""Named settings presets: built-in GPU tiers plus presets the operator saves from the admin dashboard.

Same model as G3_OmniVoice and G3_RERANK: a preset is a bag of settings values. Loading one fills the settings form;
the operator reviews it and saves through the normal validated PUT /api/admin/settings, so a preset never bypasses
validation and never reloads the model by itself.

Built-in tiers (one name per target machine, identical across the G3 services):
- "32GB VRAM"  RTX 5090, every G3 service on one card, whole-card peak <= 30 GB.
- "24GB VRAM"  RTX 4090 / RTX 3090, every G3 service on one card, whole-card peak <= 23 GB.
- "24+8 VRAM"  3090 (24 GB) + 2070S (8 GB) box, this service on the 24 GB card.
The number in front names the card the service runs on. Whisper always runs on the 24 GB card of the two-GPU box
(it does not fit the 8 GB card), so there is no "8+24 VRAM" tier here; the diarization runs inside this process, so
the 2070S is not used by this service at all. Presets with a target card size pick
local_gpu_device when the list is built: the CUDA device whose memory matches (machines number their cards
differently), see resolve_presets.

User presets live in logs/genesis_whisper_presets.json next to the settings file; they cannot reuse a built-in name.

A preset belongs to a model selection: built-ins through BUILTIN_PRESET_MODELS, user presets through values.local_model,
without one it fits every model. The listing derives this as model_id, the stored format does not change.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from . import genesis_whisper_server_globals as whisper_globals
from . import genesis_whisper_server_storage as storage
from .genesis_whisper_server_globals import LOGS_DIR, get_effective_transcription_language, migrate_legacy_model_id
from .genesis_whisper_server_storage import MODEL_TUNED_KEYS, PRESET_KEYS, normalize_settings

PRESETS_FILE = os.path.join(LOGS_DIR, "genesis_whisper_presets.json")
# A fresh install (no saved settings yet) starts with this tier; the same in every G3 service. It is a single-card
# tier, so it never sets local_gpu_device; the two-card tier is never applied automatically.
FIRST_START_PRESET = "24GB VRAM"
PRESET_NAME_MAX_LENGTH = 64

# Tolerance when matching a preset's card size to a detected card (a "24 GB" card reports ~23.6-24.0 GiB).
CARD_MATCH_TOLERANCE_MIB = 2048

# =====================================================================================================================
# BUILT-IN TIER VALUES
# The tiers run Cohere Transcribe 2.0. Measured with it so far is only the 32GB tier: RTX 5090 (2026-12-15, bf16,
# CUDA graphs on, 16 segments / 400 s batches, ReDimNet batch 8, native language detection), whole card 7.4 GB idle
# after startup and 12.9 GB peak during a diarization, with about 0.9 GB of desktop on the card. The 24 GB tiers
# (RTX 4090, RTX 3090) are not measured with 2.0 yet; they keep the values chosen for its predecessor.
# - local_model_precision bf16: measured faster than fp16 on 2.0 with the same text.
# - cohere_cuda_graphs on: decoder-step and encoder CUDA graphs, paid with a fixed graph pool on the card.
# - batch_max_audio_seconds 400: bulk transcription fills its batches (up to the 16-segment cap). The cost is latency:
#   a live request can wait behind one bulk batch.
# - redimnet_max_batch_size: the largest single VRAM item after the ASR weights. 8 reserves 2816 MiB, 4 1442 MiB; a
#   60-min diarization took 19.6 s at 8 vs 23.2 s at 4 (measured with the predecessor model, 2026-10-16).
# - cuda_memory_trim_after_batch on: idle drops back shortly after the last GPU phase.
# local_gpu_device is never listed here: single-card tiers leave it alone, the two-card tier gets it from card matching.
# There is no "8+24 VRAM" tier: Cohere 2.0 next to ReDimNet and MMS_FA on an 8 GB card is not measured.
# =====================================================================================================================
# The model and the scheduler keys stay as the operator set them (measured with their defaults).
_TIER_COMMON: Dict[str, Any] = {
    "local_model_precision": "bf16",
    "cohere_cuda_graphs": True,
    "batch_max_segments": 16,
    "batch_max_audio_seconds": 400.0,
    "cuda_memory_trim_after_batch": True,
}
BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "32GB VRAM": {
        "description": "RTX 5090, all G3 services on one card (whole-card peak <= 30 GB). Cohere Transcribe 2.0 bf16 "
        "with CUDA graphs, 400 s ASR batches, ReDimNet batch 8: whole card 7.4 GB idle after startup, 12.9 GB peak "
        "during a diarization, including about 0.9 GB of desktop (measured on the RTX 5090).",
        "target_vram_gb": None,
        "values": {**_TIER_COMMON, "redimnet_max_batch_size": 8},
    },
    "24GB VRAM": {
        "description": "RTX 4090 / RTX 3090, all G3 services on one card (target: whole-card peak <= 23 GB). Cohere "
        "Transcribe 2.0 bf16 with CUDA graphs, 400 s ASR batches, ReDimNet batch 4. VRAM not measured with Cohere "
        "Transcribe 2.0 yet.",
        "target_vram_gb": None,
        "values": {**_TIER_COMMON, "redimnet_max_batch_size": 4},
    },
    "24+8 VRAM": {
        "description": "3090 + 2070S box, Whisper on the 3090 (24 GB) with OmniVoice, EMBED and RERANK; the diarization "
        "runs in this process, the 2070S stays free. Same values as 24GB VRAM (ReDimNet batch 4). VRAM not measured "
        "with Cohere Transcribe 2.0 on the RTX 3090 yet.",
        "target_vram_gb": 24,
        "values": {**_TIER_COMMON, "redimnet_max_batch_size": 4},
    },
    "Parakeet 8GB VRAM": {
        "description": "Single 8 GB card (RTX 5070 Laptop), Parakeet TDT 0.6B v3 (ONNX). 100 s batches of at most 4 clips "
        "(the measured fast range; 16-clip batches were 7x realtime vs 108x at 4), ReDimNet batch 2. Measured for the "
        "Parakeet process alone: about 3.3 GB idle, 5.2 GB after batches, flat over repeated batches; ReDimNet and MMS_FA "
        "on the same card are not measured yet.",
        "target_vram_gb": None,
        "values": {
            **_TIER_COMMON,
            "local_model": whisper_globals.PARAKEET_MODEL_ID,
            # Parakeet ignores the precision; fp16 is what a Whisper model selected afterwards inherits.
            "local_model_precision": "fp16",
            "batch_max_segments": 4,
            "batch_max_audio_seconds": 100.0,
            "redimnet_max_batch_size": 2,
        },
    },
}

# The model a built-in belongs to. A map, not a key in `values`: loading a tier fills the form, and the three GPU
# tiers must keep leaving the model choice alone.
BUILTIN_PRESET_MODELS: Dict[str, str] = {
    "32GB VRAM": whisper_globals.COHERE_V2_MODEL_ID,
    "24GB VRAM": whisper_globals.COHERE_V2_MODEL_ID,
    "24+8 VRAM": whisper_globals.COHERE_V2_MODEL_ID,
    "Parakeet 8GB VRAM": whisper_globals.PARAKEET_MODEL_ID,
}
# The tier a model starts from the first time it is selected. The two-card tier never applies by itself.
MODEL_START_PRESETS: Dict[str, str] = {
    whisper_globals.COHERE_V2_MODEL_ID: FIRST_START_PRESET,
    whisper_globals.PARAKEET_MODEL_ID: "Parakeet 8GB VRAM",
}

_lock = threading.RLock()
# Saved presets whose removed model was already reported; the listing re-reads the file on every request.
_reported_legacy_presets: set[str] = set()


def _atomic_write_text(path: str, text: str) -> None:
    """Write via a temp file in the same directory and os.replace, so a crash never leaves a half-written file."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".presets-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file_obj:
            file_obj.write(text)
        os.replace(temp_path, path)
    except BaseException:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def _clean_name(name: str) -> str:
    clean = " ".join(str(name or "").split())
    if not clean:
        raise ValueError("Preset name is required.")
    if len(clean) > PRESET_NAME_MAX_LENGTH:
        raise ValueError(f"Preset names have at most {PRESET_NAME_MAX_LENGTH} characters.")
    return clean


def preset_values(values: Dict[str, Any]) -> Dict[str, Any]:
    """Only PRESET_KEYS, each normalised exactly like a saved setting (unknown keys are dropped)."""
    sent = {key: values[key] for key in PRESET_KEYS if key in (values or {})}
    normalized = normalize_settings(sent)
    return {key: normalized[key] for key in sent}


def _load_user_presets() -> Dict[str, Dict[str, Any]]:
    if not os.path.exists(PRESETS_FILE):
        return {}
    try:
        with open(PRESETS_FILE, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[FEHLER] Konnte Presets nicht laden: {exc}", file=sys.stderr)
        return {}
    presets: Dict[str, Dict[str, Any]] = {}
    if isinstance(data, dict):
        for name, entry in data.items():
            if isinstance(entry, dict) and isinstance(entry.get("values"), dict) and name not in BUILTIN_PRESETS:
                values = preset_values(entry["values"])
                saved_model = entry["values"].get("local_model")
                if (
                    isinstance(saved_model, str)
                    and migrate_legacy_model_id(saved_model.strip()) != saved_model.strip()
                    and name not in _reported_legacy_presets
                ):
                    _reported_legacy_presets.add(name)
                    print(
                        f"[INFO] Preset '{name}': Modell '{saved_model.strip()}' wurde entfernt, "
                        f"es wird '{values['local_model']}' verwendet."
                    )
                presets[str(name)] = {
                    "name": str(name),
                    "values": values,
                    "created_at": entry.get("created_at"),
                }
    return presets


def _write_user_presets(presets: Dict[str, Dict[str, Any]]) -> None:
    _atomic_write_text(PRESETS_FILE, json.dumps(presets, indent=2, ensure_ascii=True))


def _cuda_cards_mib() -> List[int]:
    """Total memory of each CUDA card in MiB, index = cuda:N (read once at startup, no GPU work here)."""
    return list(whisper_globals.CUDA_DEVICE_TOTAL_MIB)


def _match_card(target_gb: Optional[int], cards_mib: List[int]) -> Tuple[Optional[str], Optional[str]]:
    """local_gpu_device for a preset's card size on this machine, plus a note when no card matches."""
    if not target_gb:
        return None, None
    target_mib = target_gb * 1024
    for index, total_mib in enumerate(cards_mib):
        if abs(total_mib - target_mib) <= CARD_MATCH_TOLERANCE_MIB:
            return f"cuda:{index}", None
    detected = ", ".join(f"GPU {index}: {total / 1024:.0f} GB" for index, total in enumerate(cards_mib)) or "none"
    return None, f"No {target_gb} GB card detected (cards: {detected}); the GPU setting is left unchanged."


def resolve_presets(model_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Built-ins first (in tier order), then user presets by name. Built-ins with a card size get local_gpu_device.

    With model_id only the presets of that model plus those without a model (usable for every model).
    """
    if model_id:
        model_id = migrate_legacy_model_id(model_id)
    cards_mib = _cuda_cards_mib()
    result: List[Dict[str, Any]] = []
    for name, preset in BUILTIN_PRESETS.items():
        values = dict(preset["values"])
        device, note = _match_card(preset.get("target_vram_gb"), cards_mib)
        if device:
            values["local_gpu_device"] = device
        result.append(
            {
                "name": name,
                "built_in": True,
                "description": preset.get("description", ""),
                "target_vram_gb": preset.get("target_vram_gb"),
                "note": note,
                "model_id": BUILTIN_PRESET_MODELS.get(name),
                "values": values,
            }
        )
    with _lock:
        user = _load_user_presets()
    for name in sorted(user, key=str.lower):
        entry = user[name]
        result.append(
            {
                "name": name,
                "built_in": False,
                "description": "",
                "target_vram_gb": None,
                "created_at": entry.get("created_at"),
                "note": None,
                "model_id": entry["values"].get("local_model"),
                "values": entry["values"],
            }
        )
    if model_id:
        return [preset for preset in result if preset["model_id"] in (None, model_id)]
    return result


def model_selection_values(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    """Tuned values for model_id replacing the model of settings: its profile, else its start tier, else (apart
    from the precision, see below) nothing.

    Clients cannot send a language on /transcribe/ and /v1, so without a saved language the new model takes the one
    the old model really ran with. "auto" stays "auto": Cohere 2.0 and Whisper both detect by themselves.
    """
    start_preset = BUILTIN_PRESETS.get(MODEL_START_PRESETS.get(model_id, ""), {})
    source = settings.get("model_profiles", {}).get(model_id) or start_preset.get("values", {})
    values = {key: source[key] for key in MODEL_TUNED_KEYS if key in source}
    # A model without profile and tier keeps the current values, except a precision that is Cohere 2.0's: bf16 is
    # measured for 2.0 only, so the next model starts with its own default.
    if "local_model_precision" not in values and whisper_globals.uses_cohere_v2_backend(settings["local_model"]):
        values["local_model_precision"] = storage.default_model_precision(model_id)
    values.setdefault(
        "transcription_language",
        get_effective_transcription_language(settings["local_model"], settings["transcription_language"]),
    )
    return values


def save_user_preset(name: str, values: Dict[str, Any]) -> Dict[str, Any]:
    clean = _clean_name(name)
    if clean in BUILTIN_PRESETS:
        raise ValueError(f"'{clean}' is a built-in preset; save under another name.")
    cleaned = preset_values(values)
    if not cleaned:
        raise ValueError("The preset contains no settings.")
    with _lock:
        presets = _load_user_presets()
        created = (presets.get(clean) or {}).get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%S")
        presets[clean] = {"name": clean, "values": cleaned, "created_at": created}
        _write_user_presets(presets)
    return {
        "name": clean,
        "built_in": False,
        "description": "",
        "target_vram_gb": None,
        "created_at": created,
        "note": None,
        "model_id": cleaned.get("local_model"),
        "values": cleaned,
    }


def delete_user_preset(name: str) -> bool:
    clean = " ".join(str(name or "").split())
    if clean in BUILTIN_PRESETS:
        raise ValueError(f"'{clean}' is a built-in preset and cannot be deleted.")
    with _lock:
        presets = _load_user_presets()
        if clean not in presets:
            return False
        presets.pop(clean)
        _write_user_presets(presets)
    return True


def load_settings_or_first_start_preset() -> Tuple[Dict[str, Any], bool]:
    """The saved settings; without a settings file (first start) the defaults with FIRST_START_PRESET applied, then
    the machine-specific seed values (docker: the model cache path), saved so the dashboard shows what runs.
    Returns (settings, applied)."""
    if os.path.exists(storage.SETTINGS_FILE):
        return storage.load_settings(), False
    values = dict(BUILTIN_PRESETS[FIRST_START_PRESET]["values"])
    return storage.save_settings({**storage.DEFAULT_SETTINGS, **values, **storage.load_settings_seed()}), True
