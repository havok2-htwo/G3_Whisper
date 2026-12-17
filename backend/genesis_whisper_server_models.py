"""The ASR models this server serves (``loaded_models``): per-model settings, request routing and listings.

Only the server decides what is loaded. ``loaded_models`` (admin settings) lists the served catalog models in order,
``local_model`` is the default among them. A public request picks one of them by its ``model`` field (v1 form field,
v2 request JSON); without one (or with a generic alias like ``whisper-1``) it gets the default model, also when it
names a language. A request never names a model into memory: anything that is not served is an error (v1: 404
``model_not_loaded``, v2: 422 ``MODEL_NOT_LOADED``).

Each served model runs with its own values (model_settings): the top-level settings for the default model (as
before), its model profile or start tier for any other model (exactly what it would run with when selected), and on
top of that the overrides of its loaded_models entry (storage.LOADED_MODEL_OVERRIDE_KEYS).
"""

from __future__ import annotations

import contextvars
from typing import Any, Dict, List, Optional, Tuple

from .genesis_whisper_server_globals import (
    LOCAL_ASR_MODEL_MAP,
    SUPPORTED_LANGUAGE_OPTIONS,
    configured_model_ids,
    current_settings,
    get_local_model_backend,
    get_local_model_label,
    is_local_model_loaded,
    migrate_legacy_model_id,
    model_supported_languages,
    settings_lock,
)
from .genesis_whisper_server_presets import model_selection_values
from .genesis_whisper_server_storage import DEFAULT_SETTINGS, LOADED_MODEL_OVERRIDE_KEYS

# OpenAI's generic model names that mean "the server's default model" (v1 clients send them by default).
GENERIC_MODEL_ALIASES = frozenset({"", "whisper-1"})

# The model a v2 request was routed to, for every helper of that request (also in its tasks and threads, which copy
# the context). None outside a request: the default model.
_request_model: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("g3_whisper_request_model", default=None)


class ModelNotLoadedError(Exception):
    """A request named a model this server does not serve."""

    def __init__(self, requested: str, loaded: List[str]):
        self.requested = requested
        self.loaded = list(loaded)
        super().__init__(f"model '{requested}' is not loaded on this server")


class UnsupportedLanguageError(Exception):
    """The model a request runs on cannot transcribe the requested language."""

    def __init__(self, language: str, model_id: str):
        self.language = language
        self.model_id = model_id
        super().__init__(f"language '{language}' is not supported by model '{model_id}'")


def settings_snapshot() -> Dict[str, Any]:
    with settings_lock:
        return current_settings.copy()


def default_model_id(settings: Optional[Dict[str, Any]] = None) -> str:
    """local_model when it is served, else the first served model (normalize_settings keeps them consistent)."""
    settings = settings_snapshot() if settings is None else settings
    served = configured_model_ids(settings)
    local_model = migrate_legacy_model_id(str(settings.get("local_model") or "").strip())
    return local_model if local_model in served else served[0]


def served_model_ids(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """The served ids, default first, then the others in their saved order."""
    settings = settings_snapshot() if settings is None else settings
    default = default_model_id(settings)
    return [default] + [model_id for model_id in configured_model_ids(settings) if model_id != default]


def model_entry(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    """The loaded_models entry of model_id ({} for a model that is not served or has no entry)."""
    for entry in settings.get("loaded_models") or []:
        if isinstance(entry, dict) and migrate_legacy_model_id(str(entry.get("id") or "")) == model_id:
            return entry
    return {}


def entry_overrides(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    entry = model_entry(settings, model_id)
    return {key: entry[key] for key in LOADED_MODEL_OVERRIDE_KEYS if key in entry}


def model_settings(settings: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    """The settings model_id runs with: settings, its own tuned values when it is not the default, its overrides.

    ``local_model`` of the result is model_id, so the result can go wherever one model's settings are expected.
    """
    effective = {**DEFAULT_SETTINGS, **settings}
    if model_id != default_model_id(effective):
        # What the model would run with if it were selected: its profile, else its start tier (presets).
        effective.update(model_selection_values({**effective, "local_model": default_model_id(effective)}, model_id))
    effective.update(entry_overrides(settings, model_id))
    effective["local_model"] = model_id
    return effective


def processing_key_for(
    model_id: Optional[str] = None,
    language_override: Optional[str] = None,
    settings: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str, str, str]:
    """(model, device, cache path, language, precision) of one served model; the batch manager groups by it."""
    settings = settings_snapshot() if settings is None else settings
    model_id = model_id or default_model_id(settings)
    effective = model_settings(settings, model_id)
    return (
        str(model_id),
        str(effective["local_gpu_device"]),
        str(effective["local_model_cache_path"]),
        str(language_override or effective.get("transcription_language") or "auto"),
        str(effective.get("local_model_precision") or "fp16"),
    )


def load_signature(settings: Dict[str, Any], model_id: str) -> Tuple[Any, ...]:
    """What a load of model_id depends on; a change means the admin apply reloads it (and only it).

    The global cohere_cuda_graphs switch keeps its old rule (it takes effect at the next load); an entry's own
    override is part of the entry, so changing it reloads that model.
    """
    effective = model_settings(settings, model_id)
    return (
        model_id,
        str(effective["local_gpu_device"]),
        str(effective["local_model_cache_path"]),
        str(effective.get("local_model_precision") or "fp16"),
        model_entry(settings, model_id).get("cohere_cuda_graphs"),
    )


def default_model_languages(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """The explicit languages of the default model, in option order (/v2/capabilities language.options)."""
    settings = settings_snapshot() if settings is None else settings
    supported = set(model_supported_languages(default_model_id(settings)))
    return [code for code in SUPPORTED_LANGUAGE_OPTIONS.values() if code in supported]


def _alias_matches(name: str, model_id: str) -> bool:
    lowered = name.lower()
    if lowered == model_id.lower():
        return True
    if lowered == get_local_model_label(model_id).lower():
        return True
    return "/" in model_id and lowered == model_id.split("/", 1)[1].lower()


def resolve_model_name(
    name: Optional[str],
    settings: Optional[Dict[str, Any]] = None,
    *,
    unknown_fallback: bool = False,
) -> str:
    """The served model a request's ``model`` names.

    Empty or a generic alias (whisper-1): the default model. A served model's id (any case), its catalog label, its
    short name (after the "/") or the removed id it replaced: that model. A catalog model that is not served:
    ModelNotLoadedError, always. Any other name: the default with ``unknown_fallback``, else ModelNotLoadedError.
    Nothing here loads anything.
    """
    settings = settings_snapshot() if settings is None else settings
    requested = str(name or "").strip()
    served = served_model_ids(settings)
    if requested.lower() in GENERIC_MODEL_ALIASES:
        return served[0]
    migrated = migrate_legacy_model_id(requested)
    for model_id in served:
        if _alias_matches(migrated, model_id):
            return model_id
    catalog = set(LOCAL_ASR_MODEL_MAP.values())
    if unknown_fallback and not any(_alias_matches(migrated, model_id) for model_id in catalog):
        return served[0]
    raise ModelNotLoadedError(requested, served)


def route_request(
    model_name: Optional[str],
    language: Optional[str],
    settings: Optional[Dict[str, Any]] = None,
) -> str:
    """The served model of a v2 request: the one its ``model`` names (resolve_model_name), else the default model.

    There is no routing by language: a request without a model runs on the default model whatever language it
    names. An explicit language the chosen model cannot transcribe is UnsupportedLanguageError ("auto" never is).
    """
    settings = settings_snapshot() if settings is None else settings
    if model_name is not None and str(model_name).strip():
        model_id = resolve_model_name(model_name, settings)
    else:
        model_id = default_model_id(settings)
    code = str(language or "").strip().lower()
    if code and code != "auto" and code not in model_supported_languages(model_id):
        raise UnsupportedLanguageError(code, model_id)
    return model_id


def served_models(settings: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """One row per served model, default first: id, label, backend, loaded (resident now), default, languages."""
    settings = settings_snapshot() if settings is None else settings
    default = default_model_id(settings)
    return [
        {
            "id": model_id,
            "label": get_local_model_label(model_id),
            "backend": get_local_model_backend(model_id),
            "loaded": is_local_model_loaded(model_id),
            "default": model_id == default,
            "languages": list(model_supported_languages(model_id)),
        }
        for model_id in served_model_ids(settings)
    ]


def current_request_model() -> Optional[str]:
    return _request_model.get()


def bind_request_model(model_id: Optional[str]) -> contextvars.Token:
    return _request_model.set(model_id)


def unbind_request_model(token: contextvars.Token) -> None:
    _request_model.reset(token)
