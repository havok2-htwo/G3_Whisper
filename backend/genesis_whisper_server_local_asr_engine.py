import gc
import glob
import importlib.util
import os
import sys
import time
import traceback
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, WhisperForConditionalGeneration, WhisperProcessor

try:
    import torch._dynamo as dynamo

    DYNAMO_AVAILABLE = True
except ImportError:
    DYNAMO_AVAILABLE = False

from .genesis_whisper_server_cohere_v2_graphs import install_cohere_v2_graphs, uninstall_cohere_v2_graphs
from .genesis_whisper_server_globals import (
    COHERE_LANGUAGE_CODES,
    PARAKEET_ONNX_MODEL_NAME,
    configured_model_ids,
    current_settings,
    get_local_model_backend,
    loaded_asr_models,
    migrate_legacy_model_id,
    model_load_lock,
    resolve_local_model_cache_path,
    settings_lock,
    uses_cohere_v2_backend,
    uses_parakeet_backend,
)

COHERE_MAX_INFERENCE_BATCH_SIZE = 16
# Cohere 2.0: "verbatim" keeps fillers and false starts ("clean" drops them).
COHERE_V2_TRANSCRIPT_MODE = "verbatim"
# Cohere 2.0 decode budget per batch: tokens per second of the longest item (the processor cuts at 35 s) plus a
# floor. Real speech measured at most 5.7 tokens/s (owner's de/en meeting); a near-empty item (a 9 ms tail) ran
# into the 512-token generation limit and held its whole batch for all 512 steps (10 min of audio: 6.9 s instead
# of 2.4 s).
COHERE_V2_TOKENS_PER_SECOND = 10.0
COHERE_V2_MIN_NEW_TOKENS = 24
COHERE_V2_MAX_CHUNK_SECONDS = 35.0
# Cohere 2.0 repo files the server never reads: example audio, tests, and fp8_scales for Cohere's own
# fast-gpu-asr runtime. None of them is downloaded.
COHERE_V2_DOWNLOAD_IGNORE = ["assets/*", "tests/*", "fp8_scales.safetensors", "*.md", ".gitattributes"]
PARAKEET_SAMPLE_RATE = 16000
LAST_LOCAL_ASR_LOAD_ERROR: Optional[str] = None
# The last load error per model id (admin model page: why a served model is not ready).
LOCAL_ASR_LOAD_ERRORS: Dict[str, str] = {}
# A request-path load that failed is not retried for this long (same model, same load values): every retry would hold
# the global GPU lock and stall the other served models. Admin loads always try.
LOAD_RETRY_BACKOFF_SECONDS = 60.0
_LOAD_FAILED_AT: Dict[str, Tuple[Tuple[Any, ...], float]] = {}
# Models whose load is running right now (admin "loading" state). Written under model_load_lock, read without it.
_LOADING_MODELS: set[str] = set()
# bf16 (and fp8's bf16 compute) needs compute capability 8.0 (Ampere) or newer.
BF16_MIN_COMPUTE_CAPABILITY = (8, 0)


def _normalize_model_precision(model_precision: str) -> str:
    normalized_precision = (model_precision or "fp16").strip().lower()
    if normalized_precision in {"bf16", "fp16", "int8_bnb", "fp32", "fp8"}:
        return normalized_precision
    return "fp16"


def _maybe_fp8_quantization_config():
    """Experimental fp8 (FineGrainedFP8Config) for maximum VRAM save. Inference needs the
    HF `kernels` package; without it the model would load but every generate() raises, so
    return None (caller falls back to the bf16 compute dtype) unless kernels is importable."""
    if importlib.util.find_spec("kernels") is None:
        print(
            "[INFO] fp8 angefordert, aber das Paket `kernels` fehlt -> Fallback auf bf16. "
            "Fuer echtes fp8: `pip install -U kernels` (vorher pruefen, dass das Modell-Laden nicht bricht).",
            file=sys.stderr,
        )
        return None
    try:
        from transformers import FineGrainedFP8Config

        return FineGrainedFP8Config()
    except Exception as exc:
        print(f"[WARNUNG] fp8 angefordert, aber FineGrainedFP8Config nicht verfuegbar: {exc} -> bf16.", file=sys.stderr)
        return None


def _get_model_device_and_dtype(model):
    parameter = next(model.parameters())
    if not parameter.is_floating_point():
        fallback_dtype = torch.float16 if parameter.device.type == "cuda" else torch.float32
        return parameter.device, fallback_dtype
    return parameter.device, parameter.dtype


def _uses_bitsandbytes_quantization(model_precision: str) -> bool:
    return _normalize_model_precision(model_precision) == "int8_bnb"


def _require_bitsandbytes_quantization(use_gpu: bool):
    if not use_gpu:
        raise RuntimeError("INT8 bitsandbytes Quantization benoetigt ein CUDA-GPU-Geraet.")

    missing_packages = [
        package_name
        for package_name in ("bitsandbytes", "accelerate")
        if importlib.util.find_spec(package_name) is None
    ]
    if missing_packages:
        raise RuntimeError(
            "INT8 bitsandbytes Quantization benoetigt zusaetzliche Pakete: "
            f"{', '.join(missing_packages)}. Bitte requirements installieren und erneut versuchen."
        )

    try:
        from transformers import BitsAndBytesConfig
    except Exception as exc:
        raise RuntimeError(f"BitsAndBytesConfig konnte nicht aus transformers geladen werden: {exc}") from exc

    return BitsAndBytesConfig


def _resolve_local_pretrained_source(model_id: str, cache_path: str):
    if not cache_path:
        return model_id, {}

    repo_cache_dir = os.path.join(cache_path, f"models--{model_id.replace('/', '--')}")
    snapshots_dir = os.path.join(repo_cache_dir, "snapshots")
    refs_main_path = os.path.join(repo_cache_dir, "refs", "main")

    snapshot_candidates = []
    if os.path.isfile(refs_main_path):
        try:
            with open(refs_main_path, "r", encoding="utf-8") as refs_file:
                snapshot_name = refs_file.read().strip()
            if snapshot_name:
                snapshot_candidates.append(os.path.join(snapshots_dir, snapshot_name))
        except OSError:
            pass

    if os.path.isdir(snapshots_dir):
        try:
            snapshot_candidates.extend(
                os.path.join(snapshots_dir, entry.name)
                for entry in os.scandir(snapshots_dir)
                if entry.is_dir()
            )
        except OSError:
            pass

    for snapshot_path in snapshot_candidates:
        if os.path.isfile(os.path.join(snapshot_path, "preprocessor_config.json")):
            return snapshot_path, {"local_files_only": True}

    return model_id, {"cache_dir": cache_path}


def _resolve_snapshot_candidates(model_id: str, cache_path: str) -> List[str]:
    if not cache_path:
        return []

    repo_cache_dir = os.path.join(cache_path, f"models--{model_id.replace('/', '--')}")
    snapshots_dir = os.path.join(repo_cache_dir, "snapshots")
    refs_main_path = os.path.join(repo_cache_dir, "refs", "main")
    snapshot_candidates: List[str] = []

    if os.path.isfile(refs_main_path):
        try:
            with open(refs_main_path, "r", encoding="utf-8") as refs_file:
                snapshot_name = refs_file.read().strip()
            if snapshot_name:
                snapshot_candidates.append(os.path.join(snapshots_dir, snapshot_name))
        except OSError:
            pass

    if os.path.isdir(snapshots_dir):
        try:
            snapshot_candidates.extend(
                os.path.join(snapshots_dir, entry.name)
                for entry in os.scandir(snapshots_dir)
                if entry.is_dir()
            )
        except OSError:
            pass

    return snapshot_candidates


def _snapshot_contains_any(snapshot_path: str, filenames: List[str]) -> bool:
    return any(os.path.isfile(os.path.join(snapshot_path, filename)) for filename in filenames)


def _is_snapshot_ready_for_model(model_id: str, snapshot_path: str) -> bool:
    if not snapshot_path or not os.path.isdir(snapshot_path):
        return False

    if uses_cohere_v2_backend(model_id):
        # Native in transformers 5: no preprocessor_config.json (the feature extractor lives in
        # processor_config.json).
        required_files = ["config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json"]
        if not all(os.path.isfile(os.path.join(snapshot_path, filename)) for filename in required_files):
            return False
        return _snapshot_contains_any(snapshot_path, ["model.safetensors", "model.safetensors.index.json"])

    required_files = ["config.json", "preprocessor_config.json", "tokenizer_config.json"]
    if not all(os.path.isfile(os.path.join(snapshot_path, filename)) for filename in required_files):
        return False

    if not _snapshot_contains_any(snapshot_path, ["tokenizer.json", "vocab.json"]):
        return False

    return _snapshot_contains_any(
        snapshot_path,
        ["model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"],
    )


def _resolve_cached_snapshot_path(model_id: str, cache_path: str) -> Optional[str]:
    for snapshot_path in _resolve_snapshot_candidates(model_id, cache_path):
        if _is_snapshot_ready_for_model(model_id, snapshot_path):
            return snapshot_path
    return None


def _resolve_huggingface_token() -> Optional[str]:
    with settings_lock:
        settings_token = str(current_settings.get("huggingface_token", "")).strip()
    if settings_token:
        return settings_token

    env_token = str(os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    return env_token or None


def _with_huggingface_token(pretrained_args: Dict[str, Any], huggingface_token: Optional[str]) -> Dict[str, Any]:
    if not huggingface_token:
        return dict(pretrained_args)

    args_with_token = dict(pretrained_args)
    args_with_token.setdefault("token", huggingface_token)
    return args_with_token


def _is_authentication_error(exc: Exception) -> bool:
    """True for Hugging Face gated-repo / 401 auth failures.

    These are expected, actionable misconfigurations (missing token / unaccepted
    license), not crashes. Callers use this to log a concise hint instead of
    dumping a full traceback to the console.
    """
    normalized_message = (str(exc).strip() or exc.__class__.__name__).lower()
    return (
        "cannot access gated repo" in normalized_message
        or "gated repo" in normalized_message
        or "401 client error" in normalized_message
        or "401 unauthorized" in normalized_message
        or "please log in" in normalized_message
    )


def _format_model_load_error(model_id: str, exc: Exception, token_present: bool) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    if not _is_authentication_error(exc):
        return message

    if token_present:
        return (
            f"{message} The configured Hugging Face token may not have access to '{model_id}'. "
            "Make sure the same Hugging Face account accepted the model license, then retry."
        )

    return (
        f"{message} No Hugging Face token with access to '{model_id}' is currently configured. "
        "Save one in the admin settings or set HUGGINGFACE_TOKEN/HF_TOKEN, then retry."
    )


class ModelNotDownloadedError(RuntimeError):
    """A load that may not download (a request path) found the model missing from the cache."""


def _resolve_cohere_pretrained_source(
    model_id: str,
    cache_path: str,
    huggingface_token: Optional[str],
    allow_download: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    cached_snapshot_path = _resolve_cached_snapshot_path(model_id, cache_path)
    if cached_snapshot_path:
        return cached_snapshot_path, {"local_files_only": True}
    if not allow_download:
        raise ModelNotDownloadedError(f"Model '{model_id}' is not downloaded; only an admin can download it.")

    print(
        f"[INFO] Cohere-Snapshot fuer '{model_id}' ist lokal unvollstaendig. Starte vollstaendigen Hugging-Face-Download...",
        file=sys.stderr,
    )
    # huggingface_hub >= 1.0 always resumes and no longer takes resume_download.
    snapshot_path = snapshot_download(
        model_id,
        cache_dir=cache_path or None,
        token=huggingface_token,
        ignore_patterns=COHERE_V2_DOWNLOAD_IGNORE,
    )
    print(f"[INFO] Cohere-Snapshot bereit: '{snapshot_path}'", file=sys.stderr)
    return snapshot_path, {"local_files_only": True}


def _device_supports_bf16(target_device: Optional[str]) -> bool:
    """bf16 on the card the model goes to (not the current device): compute capability 8.0+ (Ampere or newer).

    torch.cuda.is_bf16_supported() checks the current device only and counts emulation, so a Turing card (RTX 2070
    SUPER) would pass it.
    """
    try:
        device = torch.device(target_device) if target_device and str(target_device).startswith("cuda") else None
        return tuple(torch.cuda.get_device_capability(device)) >= BF16_MIN_COMPUTE_CAPABILITY
    except Exception:
        return bool(torch.cuda.is_bf16_supported())


def device_supports_bf16(device: str) -> Optional[bool]:
    """Whether the CUDA card ``device`` (cuda:N) can run bf16; None for cpu/auto or without CUDA (admin options)."""
    if not str(device or "").startswith("cuda") or not torch.cuda.is_available():
        return None
    return _device_supports_bf16(device)


def _resolve_requested_torch_dtype(
    model_precision: str, use_gpu: bool, target_device: Optional[str] = None
) -> torch.dtype:
    normalized_precision = _normalize_model_precision(model_precision)

    if normalized_precision == "fp32":
        print("[INFO] Precision: float32 wird fuer das lokale ASR-Modell verwendet.", file=sys.stderr)
        return torch.float32

    if normalized_precision == "fp8":
        if not use_gpu:
            raise RuntimeError("fp8 benoetigt ein CUDA-GPU-Geraet.")
        if not _device_supports_bf16(target_device):
            raise RuntimeError(f"fp8 nutzt bf16-Compute, das die GPU '{target_device}' nicht unterstuetzt.")
        print("[INFO] Precision: fp8 (experimentell, Compute bf16) angefordert.", file=sys.stderr)
        return torch.bfloat16

    if normalized_precision == "int8_bnb":
        if not use_gpu:
            raise RuntimeError("INT8 bitsandbytes Quantization benoetigt ein CUDA-GPU-Geraet.")
        print("[INFO] Precision: INT8 bitsandbytes Quantization wird fuer GPU verwendet.", file=sys.stderr)
        return torch.float16

    if not use_gpu:
        print(
            f"[INFO] Precision '{normalized_precision}' ist nur fuer GPU-Ladevorgaenge aktiv. CPU verwendet float32.",
            file=sys.stderr,
        )
        return torch.float32

    if normalized_precision == "bf16":
        if not _device_supports_bf16(target_device):
            # A pre-Ampere card (e.g. RTX 2070 SUPER as second card): fp16 instead of a failed or emulated load.
            print(
                f"[WARNUNG] bf16 angefordert, die GPU '{target_device}' kann kein bf16 (vor Ampere) -> float16.",
                file=sys.stderr,
            )
            return torch.float16
        print("[INFO] Precision: bfloat16 wird fuer GPU verwendet.", file=sys.stderr)
        return torch.bfloat16

    print("[INFO] Precision: float16 wird fuer GPU verwendet.", file=sys.stderr)
    return torch.float16


def _prepare_model_loading_options(device_selection: str, model_precision: str) -> Tuple[bool, Optional[str], torch.dtype, str]:
    target_device = "cpu"
    attn_implementation = "sdpa"

    use_gpu = False
    if device_selection == "auto" and torch.cuda.is_available():
        use_gpu = True
        target_device = f"cuda:{torch.cuda.current_device()}"
    elif "cuda" in device_selection and torch.cuda.is_available():
        use_gpu = True
        target_device = device_selection

    torch_dtype = _resolve_requested_torch_dtype(model_precision, use_gpu, target_device)

    if use_gpu:
        if not _device_supports_bf16(target_device):
            # FlashAttention 2 needs Ampere (compute capability 8.0) like bf16; a pre-Ampere second card such as
            # the RTX 2070 SUPER would fail every request with "FlashAttention only supports Ampere GPUs or newer".
            print(
                f"[INFO] Optimierung: GPU '{target_device}' ist vor Ampere, Flash Attention 2 geht dort nicht. 'sdpa' wird verwendet.",
                file=sys.stderr,
            )
        else:
            try:
                import flash_attn  # noqa: F401

                attn_implementation = "flash_attention_2"
                print("[INFO] Optimierung: Flash Attention 2 wird verwendet.", file=sys.stderr)
            except ImportError:
                print("[INFO] Optimierung: 'flash-attn' nicht gefunden. Standard 'sdpa' wird verwendet.", file=sys.stderr)

    return use_gpu, target_device, torch_dtype, attn_implementation


def _release_cohere_v2_graphs(slot: Optional[Dict[str, Any]]) -> None:
    """Drop the Cohere 2.0 graphs of one slot only; must run before ``empty_cache``, else their private graph pools
    stay reserved. The graphs of another resident model are never touched."""

    graphs = slot.get("cohere_graphs") if slot else None
    if graphs is not None:
        slot["cohere_graphs"] = None
        uninstall_cohere_v2_graphs(graphs)


def get_cohere_v2_graph_stats(model_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Stats of the recorded graphs of model_id (without one: of the first resident model that has graphs)."""
    slots = [loaded_asr_models.get(model_id) or {}] if model_id else list(loaded_asr_models.values())
    for slot in slots:
        graphs = slot.get("cohere_graphs")
        if graphs is not None:
            return dict(graphs.stats)
    return None


def _cohere_cuda_graphs_enabled(override: Optional[bool] = None) -> bool:
    """The model's own cohere_cuda_graphs override when it has one, else the service-wide setting."""
    if override is not None:
        return override is not False
    with settings_lock:
        return current_settings.get("cohere_cuda_graphs", True) is not False


def _cohere_v2_language_token_ids(processor) -> Optional[List[int]]:
    """Token ids of Cohere 2.0's language slot in COHERE_LANGUAGE_CODES order; None if the tokenizer lacks one."""

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return None
    unknown = getattr(tokenizer, "unk_token_id", None)
    token_ids = [tokenizer.convert_tokens_to_ids(f"<|{code}|>") for code in COHERE_LANGUAGE_CODES]
    if any(token is None or token == unknown for token in token_ids):
        return None
    return [int(token) for token in token_ids]


def _install_cohere_v2_graphs(model, processor, enabled: Optional[bool] = None) -> Optional[Any]:
    """Record Cohere 2.0's decoding graphs at load, on the GPU executor thread that later replays them.

    Returns the graphs handle for the model's slot, None for eager decoding (CPU, switched off, recording failed).
    """

    model_device, _ = _get_model_device_and_dtype(model)
    if model_device.type != "cuda":
        return None
    if not _cohere_cuda_graphs_enabled(enabled):
        print("[INFO] Cohere 2.0 CUDA-Graphs per Einstellung deaktiviert -> eager generate.", file=sys.stderr)
        return None
    graphs = install_cohere_v2_graphs(model, processor, _cohere_v2_language_token_ids(processor))
    if graphs is None:
        gc.collect()
        torch.cuda.empty_cache()
    return graphs


def _unload_slot(model_id: str) -> bool:
    """Unload one resident model and release only its memory (caller holds model_load_lock).

    Its own CUDA graphs go first. A torch.compile'd model (Whisper) keeps its compiled graphs and their CUDA-graph
    pool in torch.compile's global cache, so that cache is reset when the unloaded model was compiled and no other
    resident model is (Cohere's own CUDA graphs are not part of it), and, as before, when no model stays. Only then is the CUDA cache emptied (only unused
    blocks are freed; the weights and graph pools of other resident models stay).
    """

    slot = loaded_asr_models.pop(model_id, None)
    if slot is None:
        return False
    _release_cohere_v2_graphs(slot)
    had_model = slot.get("model") is not None
    was_compiled = bool(slot.get("compiled"))
    slot.clear()
    if not had_model:
        return False

    print(f"[INFO] Entlade lokales Modell '{model_id}' und bereinige seinen Speicher...", file=sys.stderr)
    gc.collect()

    other_compiled = [other for other, other_slot in loaded_asr_models.items() if other_slot.get("compiled")]
    if DYNAMO_AVAILABLE and (was_compiled or not loaded_asr_models):
        if other_compiled:
            # A reset would also drop the compiled graphs of that model; its memory is freed when it unloads.
            print(
                f"[WARNUNG] torch.compile-Cache bleibt, weil '{other_compiled[0]}' ebenfalls kompiliert geladen ist.",
                file=sys.stderr,
            )
        else:
            try:
                dynamo.reset()
                gc.collect()
                print("[INFO] torch.compile Cache erfolgreich zurueckgesetzt.", file=sys.stderr)
            except Exception as exc:
                print(f"[WARNUNG] Konnte torch.compile Cache nicht zuruecksetzen: {exc}", file=sys.stderr)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return True


def unload_local_asr_model(model_id: str) -> bool:
    """Unload model_id (admin apply, model removed from loaded_models); True when weights were released."""

    with model_load_lock:
        LOCAL_ASR_LOAD_ERRORS.pop(model_id, None)
        return _unload_slot(migrate_legacy_model_id(model_id))


def _store_local_model_components(
    model_id, model, processor, model_identifier, model_backend, cohere_graphs=None, compiled=False
):
    loaded_asr_models[model_id] = {
        "model": model,
        "processor": processor,
        "model_identifier": model_identifier,
        "model_backend": model_backend,
        "cohere_graphs": cohere_graphs,
        # torch.compile'd: its graphs live in torch.compile's global cache (see _unload_slot).
        "compiled": compiled,
    }


def is_local_model_loading(model_id: str) -> bool:
    """Whether a load of model_id is running right now (its weights are on their way into its slot)."""
    return migrate_legacy_model_id(model_id) in _LOADING_MODELS


def get_last_local_asr_load_error(model_id: Optional[str] = None) -> Optional[str]:
    """The last load error (of model_id when given; None once that model loaded)."""
    if model_id is not None:
        return LOCAL_ASR_LOAD_ERRORS.get(migrate_legacy_model_id(model_id))
    return LAST_LOCAL_ASR_LOAD_ERROR


def loaded_model_identifier(model_id: str) -> Optional[Tuple[Any, ...]]:
    slot = loaded_asr_models.get(model_id) or {}
    return slot.get("model_identifier") if slot.get("model") is not None else None


def _build_model_kwargs(
    normalized_precision: str,
    use_gpu: bool,
    target_device: str,
    torch_dtype: torch.dtype,
    attn_implementation: str,
) -> Dict[str, Any]:
    model_kwargs: Dict[str, Any] = {
        "dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": attn_implementation,
    }

    if normalized_precision == "fp8":
        fp8_config = _maybe_fp8_quantization_config()
        if fp8_config is not None:
            model_kwargs["quantization_config"] = fp8_config
            model_kwargs["device_map"] = {"": target_device}
            print("[INFO] fp8: FineGrainedFP8Config aktiviert (Compute bf16).", file=sys.stderr)
        # else: kernels missing -> fall through with the bf16 compute dtype already set.
        return model_kwargs

    if not _uses_bitsandbytes_quantization(normalized_precision):
        return model_kwargs

    BitsAndBytesConfig = _require_bitsandbytes_quantization(use_gpu)
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_8bit=True,
        # Whisper large-v3-turbo produced early EOS with every encoder layer quantized.
        llm_int8_skip_modules=["model.encoder.layers.0", "proj_out"],
    )
    model_kwargs["device_map"] = {"": target_device}
    print("[INFO] bitsandbytes: load_in_8bit=True mit Transformers device_map aktiviert.", file=sys.stderr)
    return model_kwargs


def _maybe_compile_whisper_model(model, use_gpu: bool, target_device: Optional[str] = None):
    if not use_gpu:
        return model
    if target_device is not None and not _device_supports_bf16(target_device):
        # Pre-Ampere card (RTX 2070 SUPER): the reduce-overhead CUDA graphs of a compiled Whisper failed there
        # (overwritten graph outputs, then assertions), eager runs fine. Measured on Optimus 17.12.2026.
        print(
            f"[INFO] Optimierung: GPU '{target_device}' ist vor Ampere, torch.compile() wird dort nicht verwendet.",
            file=sys.stderr,
        )
        return model

    try:
        if hasattr(torch, "compile"):
            print("[INFO] Optimierung: Versuche, das Modell mit torch.compile() zu kompilieren...", file=sys.stderr)
            model = torch.compile(model, mode="reduce-overhead", fullgraph=True)
            print("[INFO] Optimierung: torch.compile() erfolgreich angewendet.", file=sys.stderr)
        else:
            print("[WARNUNG] torch.compile() ist fuer diese PyTorch-Version nicht verfuegbar (Version 2.0+ erforderlich).", file=sys.stderr)
    except Exception as exc:
        print(f"[WARNUNG] torch.compile() fehlgeschlagen: {exc}. Fahre ohne Kompilierung fort.", file=sys.stderr)
    return model


class ModelNotConfiguredError(RuntimeError):
    """A non-admin path tried to load a model that is not in loaded_models."""


def load_local_asr_model(
    model_id: str,
    device_selection: str,
    cache_path: str,
    model_precision: str = "fp16",
    *,
    cohere_cuda_graphs: Optional[bool] = None,
    admin: bool = False,
    allow_download: Optional[bool] = None,
) -> bool:
    """Load model_id into its own slot (other resident models stay); a no-op when it is resident as asked.

    Only a model in loaded_models is ever loaded, unless ``admin`` (an admin action that is about to serve it).
    Public requests reach this only through the batch worker, for a model they were routed to; this check is the
    last line of defence should any path ever pass another id. Raises ModelNotConfiguredError then.

    ``allow_download`` (default: ``admin``): a missing model may be fetched from Hugging Face. A request path never
    downloads; it fails at once instead. A request-path load that failed is not retried with the same values for
    LOAD_RETRY_BACKOFF_SECONDS (it would hold the GPU lock each time); it returns False with the stored error.
    """
    global LAST_LOCAL_ASR_LOAD_ERROR

    # Last line of defence for a caller that still names the removed Cohere 03-2026: without it the unknown id
    # would be loaded as a Whisper checkpoint.
    requested_model_id = model_id
    model_id = migrate_legacy_model_id(model_id)
    if model_id != requested_model_id:
        print(
            f"[INFO] Modell '{requested_model_id}' wird nicht mehr unterstuetzt, lade stattdessen '{model_id}'.",
            file=sys.stderr,
        )

    if not admin and model_id not in configured_model_ids():
        message = f"Model '{model_id}' is not in loaded_models; only the server's admin decides what is loaded."
        print(f"[FEHLER] {message}", file=sys.stderr)
        raise ModelNotConfiguredError(message)

    if allow_download is None:
        allow_download = admin

    with model_load_lock:
        normalized_precision = _normalize_model_precision(model_precision)
        target_identifier = (model_id, device_selection, cache_path, normalized_precision)
        model_backend = get_local_model_backend(model_id)
        current_slot = loaded_asr_models.get(model_id) or {}
        current_identifier = current_slot.get("model_identifier")

        if current_identifier == target_identifier and current_slot.get("model") is not None:
            print(
                f"[INFO] Lokales ASR-Modell '{model_id}' auf Geraet '{device_selection}' mit Precision '{normalized_precision}' (Cache: '{cache_path or 'Standard'}') ist bereits geladen.",
                file=sys.stderr,
            )
            LAST_LOCAL_ASR_LOAD_ERROR = None
            LOCAL_ASR_LOAD_ERRORS.pop(model_id, None)
            _LOAD_FAILED_AT.pop(model_id, None)
            return True

        failed = _LOAD_FAILED_AT.get(model_id)
        if (
            not admin
            and failed is not None
            and failed[0] == target_identifier
            and time.monotonic() - failed[1] < LOAD_RETRY_BACKOFF_SECONDS
            and model_id in LOCAL_ASR_LOAD_ERRORS
        ):
            print(
                f"[INFO] Modell '{model_id}' ist kuerzlich beim Laden gescheitert, kein erneuter Versuch "
                f"(<{LOAD_RETRY_BACKOFF_SECONDS:.0f} s): {LOCAL_ASR_LOAD_ERRORS[model_id]}",
                file=sys.stderr,
            )
            return False

        # Only this model's own slot is replaced; other resident models keep serving.
        _unload_slot(model_id)
        _LOADING_MODELS.add(model_id)
        try:
            return _load_into_slot(
                model_id, device_selection, cache_path, normalized_precision, target_identifier, model_backend,
                cohere_cuda_graphs=cohere_cuda_graphs, allow_download=allow_download,
            )
        finally:
            _LOADING_MODELS.discard(model_id)


def _load_into_slot(
    model_id: str,
    device_selection: str,
    cache_path: str,
    normalized_precision: str,
    target_identifier: Tuple[Any, ...],
    model_backend: str,
    *,
    cohere_cuda_graphs: Optional[bool],
    allow_download: bool,
) -> bool:
    """The load itself (caller holds model_load_lock and marks the model as loading)."""
    global LAST_LOCAL_ASR_LOAD_ERROR

    print(
        f"[INFO] Lade lokales ASR-Modell: '{model_id}' (Backend: {model_backend}) auf Geraet '{device_selection}' mit Precision '{normalized_precision}' und Cache-Pfad: '{cache_path or 'Standard'}'...",
        file=sys.stderr,
    )
    huggingface_token: Optional[str] = None
    try:
        use_gpu, target_device, torch_dtype, attn_implementation = _prepare_model_loading_options(device_selection, normalized_precision)
        resolved_cache_path = resolve_local_model_cache_path(cache_path)
        huggingface_token = _resolve_huggingface_token()
        uses_bnb_quantization = _uses_bitsandbytes_quantization(normalized_precision)
        compiled = False

        if resolved_cache_path:
            os.makedirs(resolved_cache_path, exist_ok=True)
        if uses_parakeet_backend(model_id):
            # ONNX weights run in onnxruntime: precision and bitsandbytes settings do not apply.
            model = _load_parakeet_model(model_id, use_gpu, resolved_cache_path, huggingface_token, allow_download)
            _store_local_model_components(model_id, model, None, target_identifier, model_backend)
            LAST_LOCAL_ASR_LOAD_ERROR = None
            LOCAL_ASR_LOAD_ERRORS.pop(model_id, None)
            _LOAD_FAILED_AT.pop(model_id, None)
            print(
                f"[INFO] Modell '{model_id}' erfolgreich geladen (onnx-asr, {'CUDA' if use_gpu else 'CPU'}).",
                file=sys.stderr,
            )
            return True
        if uses_cohere_v2_backend(model_id):
            pretrained_source, pretrained_args = _resolve_cohere_pretrained_source(
                model_id,
                resolved_cache_path,
                huggingface_token,
                allow_download,
            )
        else:
            pretrained_source, pretrained_args = _resolve_local_pretrained_source(model_id, resolved_cache_path)
            if not allow_download:
                # Resolve from the cache only: a missing model fails here instead of downloading.
                pretrained_args = {**pretrained_args, "local_files_only": True}
        pretrained_args = _with_huggingface_token(pretrained_args, huggingface_token)

        if uses_cohere_v2_backend(model_id):
            # Native transformers class (CohereAsrV2ForConditionalGeneration), sdpa attention.
            processor = AutoProcessor.from_pretrained(pretrained_source, **pretrained_args)
            model_kwargs = _build_model_kwargs(
                normalized_precision,
                use_gpu,
                target_device,
                torch_dtype,
                attn_implementation,
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                pretrained_source,
                **model_kwargs,
                **pretrained_args,
            )
        else:
            processor = WhisperProcessor.from_pretrained(pretrained_source, **pretrained_args)
            model_kwargs = _build_model_kwargs(
                normalized_precision,
                use_gpu,
                target_device,
                torch_dtype,
                attn_implementation,
            )
            model = WhisperForConditionalGeneration.from_pretrained(
                pretrained_source,
                **model_kwargs,
                **pretrained_args,
            )
            if target_device != "cpu" and not uses_bnb_quantization:
                model.to(target_device)
            if not uses_bnb_quantization:
                uncompiled_model = model
                model = _maybe_compile_whisper_model(model, use_gpu, target_device)
                compiled = model is not uncompiled_model

        model.eval()
        if uses_cohere_v2_backend(model_id) and target_device != "cpu" and not uses_bnb_quantization:
            model.to(target_device)
        model_device, _ = _get_model_device_and_dtype(model)
        if not use_gpu and model_device.type != "cpu":
            model.to("cpu")
        cohere_graphs = None
        if uses_cohere_v2_backend(model_id):
            # Every call passes max_new_tokens (at most 374); the snapshot's max_length=512 only made
            # transformers warn about both being set on each batch.
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.max_length = None
            if not uses_bnb_quantization:
                cohere_graphs = _install_cohere_v2_graphs(model, processor, cohere_cuda_graphs)

        _store_local_model_components(
            model_id, model, processor, target_identifier, model_backend, cohere_graphs, compiled
        )
        LAST_LOCAL_ASR_LOAD_ERROR = None
        LOCAL_ASR_LOAD_ERRORS.pop(model_id, None)
        _LOAD_FAILED_AT.pop(model_id, None)
        model_device, _ = _get_model_device_and_dtype(model)
        print(f"[INFO] Modell '{model_id}' erfolgreich auf '{str(model_device)}' geladen.", file=sys.stderr)
        return True
    except Exception as exc:
        formatted_error = _format_model_load_error(model_id, exc, token_present=bool(huggingface_token))
        LAST_LOCAL_ASR_LOAD_ERROR = f"{type(exc).__name__}: {formatted_error}"
        LOCAL_ASR_LOAD_ERRORS[model_id] = LAST_LOCAL_ASR_LOAD_ERROR
        _LOAD_FAILED_AT[model_id] = (target_identifier, time.monotonic())
        if _is_authentication_error(exc):
            # Expected, actionable misconfiguration: log a concise hint and
            # skip the full traceback so it does not flood the console.
            print(
                f"[FEHLER] Zugriff auf Modell '{model_id}' verweigert (Hugging Face Gated/401): {formatted_error}",
                file=sys.stderr,
            )
        else:
            print(f"[FEHLER] Kritisches Problem beim Laden des Modells '{model_id}': {formatted_error}", file=sys.stderr)
            traceback.print_exc()
        # A half-loaded model (weights moved, graphs failed) must not stay referenced; others are untouched.
        _unload_slot(model_id)
        return False


def _register_parakeet_cuda_libraries() -> None:
    """Expose the CUDA/cuDNN DLLs of pip's ``nvidia-*`` wheels to onnxruntime on Windows.

    onnxruntime-gpu loads its CUDA libraries by bare name, which on Windows only resolves when
    their folder is on PATH. On Linux the libraries come from the system or the container image.
    """
    if os.name != "nt":
        return
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    for nvidia_root in spec.submodule_search_locations:
        for bin_dir in glob.glob(os.path.join(nvidia_root, "*", "bin", "x86_64")) + glob.glob(
            os.path.join(nvidia_root, "*", "bin")
        ):
            os.add_dll_directory(bin_dir)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def _load_parakeet_model(
    model_id: str, use_gpu: bool, cache_path: str, huggingface_token: Optional[str], allow_download: bool = True
):
    """Load the Parakeet ONNX export through onnx-asr from the snapshot in the configured cache."""
    # Imported lazily: only installations that select Parakeet need onnx-asr and onnxruntime-gpu.
    import onnx_asr

    if use_gpu:
        _register_parakeet_cuda_libraries()
    try:
        snapshot_path = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_path or None,
            token=huggingface_token,
            local_files_only=True,
        )
    except Exception:
        if not allow_download:
            raise ModelNotDownloadedError(f"Model '{model_id}' is not downloaded; only an admin can download it.")
        snapshot_path = snapshot_download(repo_id=model_id, cache_dir=cache_path or None, token=huggingface_token)

    # kSameAsRequested: without it, one large batch grows onnxruntime's GPU memory arena so that later
    # batches of other lengths run ~20x slower (measured: 48 s vs 2.9 s for the same 4 x 4 batches).
    providers = (
        [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
        if use_gpu
        else ["CPUExecutionProvider"]
    )
    return onnx_asr.load_model(PARAKEET_ONNX_MODEL_NAME, path=snapshot_path, providers=providers)


def _transcribe_parakeet_batch(model, audio_batch: List[np.ndarray]) -> List[str]:
    """One batched encoder/decoder run over the scheduler batch.

    Parakeet detects the language itself, so the configured language is not used here.
    Empty chunks have nothing to decode; they keep their slot so results line up with the input.
    """
    waveforms = [np.asarray(audio_data, dtype=np.float32).reshape(-1) for audio_data in audio_batch]
    texts = [""] * len(waveforms)
    decodable = [index for index, waveform in enumerate(waveforms) if waveform.size > 0]
    if not decodable:
        return texts
    results = model.recognize([waveforms[index] for index in decodable], sample_rate=PARAKEET_SAMPLE_RATE)
    for index, text in zip(decodable, results):
        texts[index] = str(text).strip()
    return texts


def _build_whisper_input_features(processor, audio_batch: List[np.ndarray], model_device, model_dtype):
    normalized_audio_batch = [np.asarray(audio_data, dtype=np.float32).flatten() for audio_data in audio_batch]
    input_features = processor(
        normalized_audio_batch,
        sampling_rate=16000,
        return_tensors="pt",
        padding="max_length",
    ).input_features
    return input_features.to(model_device, dtype=model_dtype)


def _normalize_audio_batch(audio_batch: List[np.ndarray]) -> List[np.ndarray]:
    return [np.asarray(audio_data, dtype=np.float32).flatten() for audio_data in audio_batch]


def _transcribe_whisper_batch(
    processor, model, audio_batch: List[np.ndarray], language: str, batch_size: Optional[int] = None
) -> List[str]:
    """Whisper in forward passes of at most ``batch_size`` items (the model's batch_max_segments): a model on a small
    card (8 GB) never gets more items in one pass than its own setting, whatever batch it was handed."""
    model_device, model_dtype = _get_model_device_and_dtype(model)
    generate_kwargs = {"task": "transcribe"}
    if language and language != "auto":
        generate_kwargs["language"] = language

    step = max(1, int(batch_size)) if batch_size else max(1, len(audio_batch))
    transcriptions: List[str] = []
    for start_index in range(0, len(audio_batch), step):
        sub_batch = audio_batch[start_index:start_index + step]
        input_features = _build_whisper_input_features(processor, sub_batch, model_device, model_dtype)
        with torch.inference_mode():
            predicted_ids = model.generate(input_features, **generate_kwargs)
        transcriptions.extend(processor.batch_decode(predicted_ids, skip_special_tokens=True))
    return [transcription.strip() for transcription in transcriptions]


def cohere_v2_prompt_language(language: Optional[str]) -> Optional[str]:
    """The language slot of Cohere 2.0's prompt: a code it knows, or None for its own detection (<|unklang|>)."""

    normalized = (language or "auto").strip().lower()
    return normalized if normalized in COHERE_LANGUAGE_CODES else None


class TranscribedText(str):
    """A transcript that also carries what the model said about its language.

    ``language_logits``: Cohere 2.0's logits over COHERE_LANGUAGE_CODES for this item (log of the mean
    probability over its 35 s chunks), from the decoding pass itself; None when that pass could not give them
    (eager decoding, another model). The batch manager copies it into BatchTranscriptionResult.
    """

    language_logits: Optional[np.ndarray] = None


def _item_language_logits(row_logits: Optional[torch.Tensor], audio_chunk_index: Any, items: int) -> List[Optional[np.ndarray]]:
    """Language logits per audio item from the logits per decoded row (an item over 35 s is several rows)."""

    if row_logits is None or row_logits.numel() == 0:
        return [None] * items
    probabilities = torch.softmax(row_logits.float(), dim=-1)
    owners = [int(entry[0]) for entry in audio_chunk_index] if audio_chunk_index is not None else list(range(items))
    if len(owners) != int(probabilities.shape[0]):
        return [None] * items
    pooled: List[Optional[np.ndarray]] = []
    for item in range(items):
        rows = [row for row, owner in enumerate(owners) if owner == item]
        if not rows:
            pooled.append(None)
            continue
        pooled.append(torch.log(probabilities[rows].mean(dim=0) + 1e-9).numpy())
    return pooled


def cohere_v2_max_new_tokens(audio_batch: List[np.ndarray], sample_rate: int = 16000) -> int:
    """Token budget of one Cohere 2.0 batch: its longest row (at most one 35 s chunk) at 10 tokens/s, at least 24."""

    longest = max((len(audio) for audio in audio_batch), default=0) / float(sample_rate)
    seconds = min(longest, COHERE_V2_MAX_CHUNK_SECONDS)
    return max(COHERE_V2_MIN_NEW_TOKENS, int(seconds * COHERE_V2_TOKENS_PER_SECOND) + COHERE_V2_MIN_NEW_TOKENS)


def _transcribe_cohere_v2_batch(
    processor, model, audio_batch: List[np.ndarray], language: str, batch_size: int, graphs: Optional[Any] = None
) -> List[str]:
    """Cohere 2.0 through the native processor: one prompt language for the batch, "auto" = the model's own LID.

    Items longer than 35 s are cut at quiet points by the processor and joined again by ``audio_chunk_index``, so
    one text comes back per item in order.
    """

    prompt_language = cohere_v2_prompt_language(language)
    model_device, model_dtype = _get_model_device_and_dtype(model)
    effective_batch_size = max(1, min(int(batch_size), COHERE_MAX_INFERENCE_BATCH_SIZE))
    transcriptions: List[str] = []
    for start_index in range(0, len(audio_batch), effective_batch_size):
        sub_batch = _normalize_audio_batch(audio_batch[start_index:start_index + effective_batch_size])
        inputs = processor.apply_transcription_request(
            sub_batch,
            language=prompt_language,
            transcript_mode=COHERE_V2_TRANSCRIPT_MODE,
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        predicted_ids = None
        row_language_logits = None
        if graphs is not None and graphs.model is model:
            try:
                predicted_ids = graphs.generate(inputs)
                row_language_logits = getattr(graphs, "last_language_logits", None) if predicted_ids is not None else None
            except Exception as exc:
                print(f"[WARNUNG] Cohere 2.0 Graph-Decoding fehlgeschlagen, eager: {type(exc).__name__}: {exc}", file=sys.stderr)
                predicted_ids = None
        if predicted_ids is None:
            inputs = inputs.to(model_device, dtype=model_dtype)
            with torch.inference_mode():
                predicted_ids = model.generate(**inputs, max_new_tokens=cohere_v2_max_new_tokens(sub_batch))
        texts = processor.decode(predicted_ids, skip_special_tokens=True, audio_chunk_index=audio_chunk_index)
        if isinstance(texts, str):
            texts = [texts]
        if len(texts) != len(sub_batch):
            raise RuntimeError(f"Cohere 2.0 returned {len(texts)} texts for {len(sub_batch)} audio items.")
        item_logits = _item_language_logits(row_language_logits, audio_chunk_index, len(sub_batch))
        for text, logits in zip(texts, item_logits):
            transcribed = TranscribedText(str(text).strip())
            transcribed.language_logits = logits
            transcriptions.append(transcribed)
    return transcriptions


def transcribe_local_asr(audio_data_np: np.ndarray, language: str, model_id: Optional[str] = None) -> str:
    return transcribe_local_asr_batch([audio_data_np], language=language, batch_size=1, model_id=model_id)[0]


def _resident_slot(model_id: Optional[str]) -> Dict[str, Any]:
    """The slot of model_id; without an id the only resident one (single-model callers and tests)."""
    if model_id is not None:
        return loaded_asr_models.get(migrate_legacy_model_id(model_id)) or {}
    if len(loaded_asr_models) == 1:
        return next(iter(loaded_asr_models.values()))
    return {}


def transcribe_local_asr_batch(
    audio_batch: List[np.ndarray], language: str, batch_size: int, model_id: Optional[str] = None
) -> List[str]:
    components = _resident_slot(model_id)
    model_backend = components.get("model_backend")
    # Parakeet (onnx-asr) has no separate processor object.
    if components.get("model") is None or (model_backend != "parakeet" and components.get("processor") is None):
        raise RuntimeError("Lokales ASR-Modell wurde vor der Nutzung nicht geladen.")

    if not audio_batch:
        return []

    processor = components["processor"]
    model = components["model"]

    if model_backend == "parakeet":
        return _transcribe_parakeet_batch(model, audio_batch)
    # PyTorch picks the SDPA kernel by the CURRENT cuda device, not the device of the tensors: a model on cuda:1
    # (RTX 2070 SUPER) run while cuda:0 (RTX 3090) is current got the Ampere-only flash kernel and failed with
    # "FlashAttention only supports Ampere GPUs or newer". Run every model with its own card current.
    with _model_cuda_device(model):
        if model_backend == "cohere_transcribe_v2":
            return _transcribe_cohere_v2_batch(
                processor, model, audio_batch, language=language, batch_size=batch_size, graphs=components.get("cohere_graphs")
            )
        return _transcribe_whisper_batch(processor, model, audio_batch, language=language, batch_size=batch_size)


def _model_cuda_device(model):
    """torch.cuda.device(<the model's card>) for a CUDA model, otherwise a no-op context."""
    try:
        device, _ = _get_model_device_and_dtype(model)
    except Exception:
        return nullcontext()
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(device)
    return nullcontext()
