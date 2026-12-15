import gc
import glob
import importlib.util
import os
import shutil
import sys
import traceback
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

from .genesis_whisper_server_cohere_cuda_graphs import (
    cohere_cuda_graphs_supported,
    install_cohere_cuda_graphs,
    install_cohere_cudnn_free_encoder,
)
from .genesis_whisper_server_cohere_v2_graphs import install_cohere_v2_graphs, uninstall_cohere_v2_graphs
from .genesis_whisper_server_globals import (
    COHERE_LANGUAGE_CODES,
    COHERE_MODEL_URL,
    PARAKEET_ONNX_MODEL_NAME,
    current_settings,
    get_effective_transcription_language,
    get_local_model_backend,
    local_model_components,
    model_load_lock,
    resolve_local_model_cache_path,
    settings_lock,
    uses_cohere_backend,
    uses_cohere_v2_backend,
    uses_parakeet_backend,
)

COHERE_MAX_INFERENCE_BATCH_SIZE = 16
# Cohere 2.0: "verbatim" keeps fillers and false starts like 03-2026 did ("clean" drops them).
COHERE_V2_TRANSCRIPT_MODE = "verbatim"
# Cohere 2.0 snapshot files the server needs. The repo also carries example audio and tests, and fp8_scales for
# Cohere's own fast-gpu-asr runtime; none of them is downloaded.
# Cohere 2.0 decode budget per batch: tokens per second of the longest item (the processor cuts at 35 s) plus a
# floor. Real speech measured at most 5.7 tokens/s (owner's de/en meeting); a near-empty item (a 9 ms tail) ran
# into the 512-token generation limit and held its whole batch for all 512 steps (10 min of audio: 6.9 s instead
# of 2.4 s).
COHERE_V2_TOKENS_PER_SECOND = 10.0
COHERE_V2_MIN_NEW_TOKENS = 24
COHERE_V2_MAX_CHUNK_SECONDS = 35.0
COHERE_V2_DOWNLOAD_IGNORE = ["assets/*", "tests/*", "fp8_scales.safetensors", "*.md", ".gitattributes"]
PARAKEET_SAMPLE_RATE = 16000
LAST_LOCAL_ASR_LOAD_ERROR: Optional[str] = None
# Installierter Cohere-Inferenz-Patch des geladenen Modells: CohereCudaGraphs (Graphen +
# cuDNN-freier eager Encoder) oder CohereCudnnFreeEncoder (nur eager). None = kein Patch.
_COHERE_INFERENCE_PATCH: Optional[Any] = None
# Cohere 2.0: bucketed static-cache decoding as CUDA graphs (genesis_whisper_server_cohere_v2_graphs).
_COHERE_V2_GRAPHS: Optional[Any] = None
_LOGGED_COMPILE_SKIP_REASONS: set = set()


def _install_fp16_masked_fill_guard() -> None:
    """Make int8_bnb / fp16 inference robust against attention-mask overflow.

    Some remote models (e.g. CohereLabs/cohere-transcribe) fill the attention scores with a
    hardcoded ``-1e9`` (``scores.masked_fill(mask, -1e9)``). With fp16 compute (which
    int8_bnb forces) converting ``-1e9`` to Half overflows and raises
    ``RuntimeError: value cannot be converted to type c10::Half without overflow``.

    This installs a thin guard on ``torch.Tensor.masked_fill`` that clamps a scalar fill
    value to the tensor dtype's finfo bounds. It is a no-op for in-range values (so fp32/bf16
    and normal masks are unaffected) and only rewrites the overflowing fp16 case to the
    dtype's most-negative value -- exactly the intended "very negative" mask. Eager-only;
    torch.compile lowers masked_fill to its aten op directly, so compiled paths are untouched."""
    if getattr(torch.Tensor.masked_fill, "_g3_fp16_guard", False):
        return
    _orig_masked_fill = torch.Tensor.masked_fill

    def _guarded_masked_fill(self, mask, value):
        if isinstance(value, (int, float)) and self.is_floating_point():
            info = torch.finfo(self.dtype)
            if value < info.min:
                value = info.min
            elif value > info.max:
                value = info.max
        return _orig_masked_fill(self, mask, value)

    _guarded_masked_fill._g3_fp16_guard = True
    torch.Tensor.masked_fill = _guarded_masked_fill


_install_fp16_masked_fill_guard()


def _normalize_model_precision(model_precision: str) -> str:
    normalized_precision = (model_precision or "fp16").strip().lower()
    if normalized_precision in {"bf16", "fp16", "int8_bnb", "fp32", "fp8"}:
        return normalized_precision
    return "fp16"


def _maybe_fp8_quantization_config():
    """Experimental fp8 (FineGrainedFP8Config) for maximum VRAM save. Inference needs the
    HF `kernels` package; without it the model would load but every generate() raises, so
    return None (caller falls back to the bf16 compute dtype) unless kernels is importable.
    fp8 uses bf16 compute, which also avoids the fp16 attention-mask overflow some models hit."""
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
        # Native in transformers 5: no remote code, no preprocessor_config.json (the feature extractor lives in
        # processor_config.json), a tokenizer.json instead of a SentencePiece model.
        required_files = ["config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json"]
        if not all(os.path.isfile(os.path.join(snapshot_path, filename)) for filename in required_files):
            return False
        return _snapshot_contains_any(snapshot_path, ["model.safetensors", "model.safetensors.index.json"])

    required_files = ["config.json", "preprocessor_config.json"]
    if uses_cohere_backend(model_id):
        required_files.extend(
            [
                "configuration_cohere_asr.py",
                "modeling_cohere_asr.py",
                "processing_cohere_asr.py",
                "tokenization_cohere_asr.py",
                "processor_config.json",
                "tokenizer_config.json",
                "tokenizer.model",
            ]
        )
        tokenizer_files = ["tokenizer.model"]
    else:
        required_files.append("tokenizer_config.json")
        tokenizer_files = ["tokenizer.json", "vocab.json"]

    if not all(os.path.isfile(os.path.join(snapshot_path, filename)) for filename in required_files):
        return False

    if not _snapshot_contains_any(snapshot_path, tokenizer_files):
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

    license_hint = f" Accept the license at {COHERE_MODEL_URL}." if uses_cohere_backend(model_id) else ""
    if token_present:
        return (
            f"{message} The configured Hugging Face token may not have access to '{model_id}'. "
            f"Make sure the same Hugging Face account accepted the model license, then retry.{license_hint}"
        )

    return (
        f"{message} No Hugging Face token with access to '{model_id}' is currently configured. "
        f"Save one in the admin settings or set HUGGINGFACE_TOKEN/HF_TOKEN, then retry.{license_hint}"
    )


def _resolve_cohere_pretrained_source(
    model_id: str,
    cache_path: str,
    huggingface_token: Optional[str],
) -> Tuple[str, Dict[str, Any]]:
    cached_snapshot_path = _resolve_cached_snapshot_path(model_id, cache_path)
    if cached_snapshot_path:
        return cached_snapshot_path, {"local_files_only": True}

    if not huggingface_token and not uses_cohere_v2_backend(model_id):
        if cache_path:
            return model_id, {"cache_dir": cache_path}
        return model_id, {}

    print(
        f"[INFO] Cohere-Snapshot fuer '{model_id}' ist lokal unvollstaendig. Starte vollstaendigen Hugging-Face-Download...",
        file=sys.stderr,
    )
    download_kwargs: Dict[str, Any] = {"cache_dir": cache_path or None, "token": huggingface_token}
    if uses_cohere_v2_backend(model_id):
        download_kwargs["ignore_patterns"] = COHERE_V2_DOWNLOAD_IGNORE
    # huggingface_hub >= 1.0 always resumes and no longer takes resume_download.
    snapshot_path = snapshot_download(model_id, **download_kwargs)
    print(f"[INFO] Cohere-Snapshot bereit: '{snapshot_path}'", file=sys.stderr)
    return snapshot_path, {"local_files_only": True}


def _resolve_requested_torch_dtype(model_precision: str, use_gpu: bool) -> torch.dtype:
    normalized_precision = _normalize_model_precision(model_precision)

    if normalized_precision == "fp32":
        print("[INFO] Precision: float32 wird fuer das lokale ASR-Modell verwendet.", file=sys.stderr)
        return torch.float32

    if normalized_precision == "fp8":
        if not use_gpu:
            raise RuntimeError("fp8 benoetigt ein CUDA-GPU-Geraet.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("fp8 nutzt bf16-Compute, das diese GPU nicht unterstuetzt.")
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
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 wurde angefordert, wird von der aktuellen CUDA-GPU aber nicht unterstuetzt.")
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

    torch_dtype = _resolve_requested_torch_dtype(model_precision, use_gpu)

    if use_gpu:
        try:
            import flash_attn  # noqa: F401

            attn_implementation = "flash_attention_2"
            print("[INFO] Optimierung: Flash Attention 2 wird verwendet.", file=sys.stderr)
        except ImportError:
            print("[INFO] Optimierung: 'flash-attn' nicht gefunden. Standard 'sdpa' wird verwendet.", file=sys.stderr)

    return use_gpu, target_device, torch_dtype, attn_implementation


def _resolve_backend_attention_implementation(model_id: str, requested_attn_implementation: str) -> str:
    if uses_cohere_backend(model_id):
        if requested_attn_implementation != "eager":
            print(
                "[INFO] Cohere-Backend erzwingt attn_implementation='eager', da sdpa/flash_attention_2 derzeit nicht unterstuetzt werden.",
                file=sys.stderr,
            )
        return "eager"
    return requested_attn_implementation


def _configure_hf_dynamic_module_cache(cache_path: str) -> Optional[str]:
    if not cache_path:
        return None

    modules_cache_path = os.path.join(cache_path, "hf_modules")
    os.makedirs(modules_cache_path, exist_ok=True)
    os.environ["HF_MODULES_CACHE"] = modules_cache_path

    try:
        import transformers.dynamic_module_utils as dynamic_module_utils
        from transformers.utils import hub as hub_utils

        hub_utils.HF_MODULES_CACHE = modules_cache_path
        dynamic_module_utils.HF_MODULES_CACHE = modules_cache_path
    except Exception as exc:
        print(f"[WARNUNG] Konnte HF_MODULES_CACHE nicht vollstaendig auf lokalen Projektpfad umbiegen: {exc}", file=sys.stderr)

    return modules_cache_path


def _uninstall_cohere_inference_patch() -> None:
    """Graphen/Encoder-Patch entfernen; muss vor ``empty_cache`` laufen, sonst bleiben die
    privaten Graph-Pools reserviert."""

    global _COHERE_INFERENCE_PATCH, _COHERE_V2_GRAPHS
    if _COHERE_V2_GRAPHS is not None:
        _COHERE_V2_GRAPHS = None
        uninstall_cohere_v2_graphs()
    patch = _COHERE_INFERENCE_PATCH
    _COHERE_INFERENCE_PATCH = None
    if patch is None:
        return
    try:
        patch.uninstall()
    except Exception as exc:
        print(f"[WARNUNG] Cohere CUDA-Graphs konnten nicht sauber deinstalliert werden: {exc}", file=sys.stderr)


def cohere_cuda_graphs_active(model=None) -> bool:
    v2_graphs = _COHERE_V2_GRAPHS
    if v2_graphs is not None and (model is None or v2_graphs.model is model):
        return True
    patch = _COHERE_INFERENCE_PATCH
    if patch is None or not getattr(patch, "installed", False) or not hasattr(patch, "warmup"):
        return False
    return model is None or getattr(patch, "model", None) is model


def get_cohere_inference_patch_stats() -> Optional[Dict[str, Any]]:
    if _COHERE_V2_GRAPHS is not None:
        return dict(_COHERE_V2_GRAPHS.stats)
    patch = _COHERE_INFERENCE_PATCH
    if patch is None:
        return None
    try:
        return patch.stats()
    except Exception:
        return None


def _cohere_cuda_graphs_enabled() -> bool:
    with settings_lock:
        return current_settings.get("cohere_cuda_graphs", True) is not False


def _install_cohere_inference_patch(model, normalized_precision: str) -> None:
    """CUDA-Graphen fuer Cohere installieren und aufwaermen, sonst cuDNN-freier eager Encoder.

    Laeuft innerhalb von ``load_local_asr_model`` und damit im Server immer auf dem
    GPU-Executor-Thread (Startup-Warmup, Admin-Reload und Lazy-Load im Batch-Worker gehen
    alle ueber ``run_blocking_gpu_phase``). Dieser Thread wird Besitzer der Graphen; nur
    dort darf spaeter lazy gecaptured werden. Jeder Fehler laesst das Modell eager laufen.
    """

    global _COHERE_INFERENCE_PATCH
    _uninstall_cohere_inference_patch()
    model_device, _ = _get_model_device_and_dtype(model)
    if model_device.type != "cuda":
        return

    supported, reason = cohere_cuda_graphs_supported(model, normalized_precision)
    if not _cohere_cuda_graphs_enabled():
        print("[INFO] Cohere CUDA-Graphs per Einstellung deaktiviert -> eager (Encoder ohne cuDNN).", file=sys.stderr)
    elif not supported:
        print(f"[INFO] Cohere CUDA-Graphs nicht aktiv: {reason} -> eager (Encoder ohne cuDNN).", file=sys.stderr)
    else:
        graphs = None
        try:
            graphs = install_cohere_cuda_graphs(model)
            stats = graphs.warmup()
            _COHERE_INFERENCE_PATCH = graphs
            if stats.get("capture_failures"):
                print(
                    f"[WARNUNG] Cohere CUDA-Graphs: {stats['capture_failures']} Capture(s) im Warmup fehlgeschlagen; "
                    "betroffene Formen laufen eager.",
                    file=sys.stderr,
                )
            print(
                f"[INFO] Optimierung: Cohere CUDA-Graphs aktiv ({stats['graphs']} Graphen, "
                f"{stats['graph_memory_mb']} MB, Warmup {stats['warmup_seconds']} s).",
                file=sys.stderr,
            )
            return
        except Exception as exc:
            print(
                f"[WARNUNG] Cohere CUDA-Graphs konnten nicht installiert werden ({type(exc).__name__}: {exc}). "
                "Fahre eager fort.",
                file=sys.stderr,
            )
            _COHERE_INFERENCE_PATCH = None
            if graphs is not None:
                try:
                    graphs.uninstall()
                except Exception:
                    pass
            graphs = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    try:
        _COHERE_INFERENCE_PATCH = install_cohere_cudnn_free_encoder(model)
    except Exception as exc:
        print(f"[WARNUNG] cuDNN-freier Cohere-Encoder konnte nicht installiert werden: {exc}", file=sys.stderr)


def _install_cohere_v2_graphs(model, processor) -> None:
    """Record Cohere 2.0's decoding graphs at load (on the GPU executor thread, like the 03-2026 graphs)."""

    global _COHERE_V2_GRAPHS
    _uninstall_cohere_inference_patch()
    model_device, _ = _get_model_device_and_dtype(model)
    if model_device.type != "cuda":
        return
    if not _cohere_cuda_graphs_enabled():
        print("[INFO] Cohere 2.0 CUDA-Graphs per Einstellung deaktiviert -> eager generate.", file=sys.stderr)
        return
    _COHERE_V2_GRAPHS = install_cohere_v2_graphs(model, processor)
    if _COHERE_V2_GRAPHS is None:
        gc.collect()
        torch.cuda.empty_cache()


def _first_token_id(value) -> Optional[int]:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ensure_cohere_generation_token_ids(model, processor) -> None:
    """Fill eos/pad token ids of a Cohere model whose snapshot has no generation_config.json.

    Older or partial snapshots (the default ``.\\models`` cache on the dev PC) ship only
    config.json, which carries no token ids either, so ``model.generation_config`` has no
    eos/pad and the CUDA graphs refused to install: every request ran eager, about 10x
    slower per clip. Take the ids from the model config, else from the tokenizer
    (special_tokens_map: eos ``<|endoftext|>`` = 3, pad ``<pad>`` = 2), and say so in the log.
    """

    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return
    model_config = getattr(model, "config", None)
    tokenizer = getattr(processor, "tokenizer", None)
    filled = {}
    for name in ("eos_token_id", "pad_token_id"):
        if _first_token_id(getattr(generation_config, name, None)) is not None:
            continue
        source, value = "config.json", _first_token_id(getattr(model_config, name, None))
        if value is None:
            source, value = "Tokenizer", _first_token_id(getattr(tokenizer, name, None))
        if value is None:
            continue
        setattr(generation_config, name, value)
        filled[name] = (value, source)
    if filled:
        details = ", ".join(f"{name}={value} (aus {source})" for name, (value, source) in filled.items())
        print(
            f"[WARNUNG] Cohere-Snapshot ohne generation_config.json/Token-IDs: setze {details}. "
            "Ohne diese IDs liefen die CUDA-Graphs nicht (eager, ~10x langsamer pro Clip).",
            file=sys.stderr,
        )


def _cleanup_previous_model():
    _uninstall_cohere_inference_patch()
    if local_model_components.get("model") is None:
        return

    print("[INFO] Entlade altes lokales Modell und bereinige Speicher aggressiv...", file=sys.stderr)
    try:
        del local_model_components["model"]
        del local_model_components["processor"]
    except KeyError:
        pass
    local_model_components["model_identifier"] = None
    local_model_components["model_backend"] = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    if DYNAMO_AVAILABLE:
        try:
            dynamo.reset()
            print("[INFO] torch.compile Cache erfolgreich zurueckgesetzt.", file=sys.stderr)
        except Exception as exc:
            print(f"[WARNUNG] Konnte torch.compile Cache nicht zuruecksetzen: {exc}", file=sys.stderr)


def _store_local_model_components(model, processor, model_identifier, model_backend):
    local_model_components.clear()
    local_model_components.update(
        {
            "model": model,
            "processor": processor,
            "model_identifier": model_identifier,
            "model_backend": model_backend,
        }
    )


def get_last_local_asr_load_error() -> Optional[str]:
    return LAST_LOCAL_ASR_LOAD_ERROR


def _make_remote_model_class_compatible(pretrained_source: str, pretrained_args: Dict[str, Any]) -> None:
    """Let remote code written for transformers 4 load under transformers 5.

    Cohere 03-2026's remote ``modeling_cohere_asr.py`` declares ``_keys_to_ignore_on_load_unexpected`` as a
    list; transformers 5 unions it with a set (``list | set`` -> TypeError) after the weights are loaded. The
    class is resolved through the snapshot's ``auto_map`` and its key patterns are turned into sets, which both
    major versions accept. Anything going wrong here is left to ``from_pretrained`` to report.
    """
    try:
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        config = AutoConfig.from_pretrained(pretrained_source, trust_remote_code=True, **pretrained_args)
        class_reference = (getattr(config, "auto_map", None) or {}).get("AutoModelForSpeechSeq2Seq")
        if not class_reference:
            return
        model_class = get_class_from_dynamic_module(class_reference, pretrained_source, **pretrained_args)
    except Exception:
        return
    for attribute in ("_keys_to_ignore_on_load_unexpected", "_keys_to_ignore_on_load_missing"):
        patterns = getattr(model_class, attribute, None)
        if isinstance(patterns, (list, tuple)):
            setattr(model_class, attribute, set(patterns))


def _load_auto_speech_model(pretrained_source: str, pretrained_args: Dict[str, Any], model_kwargs: Dict[str, Any]):
    if model_kwargs.get("trust_remote_code"):
        _make_remote_model_class_compatible(pretrained_source, pretrained_args)
    try:
        return AutoModelForSpeechSeq2Seq.from_pretrained(pretrained_source, **model_kwargs, **pretrained_args)
    except TypeError as exc:
        if "attn_implementation" not in str(exc):
            raise
        reduced_model_kwargs = dict(model_kwargs)
        reduced_model_kwargs.pop("attn_implementation", None)
        return AutoModelForSpeechSeq2Seq.from_pretrained(pretrained_source, **reduced_model_kwargs, **pretrained_args)


def _build_model_kwargs(
    normalized_precision: str,
    use_gpu: bool,
    target_device: str,
    torch_dtype: torch.dtype,
    attn_implementation: str,
    trust_remote_code: bool = False,
) -> Dict[str, Any]:
    model_kwargs: Dict[str, Any] = {
        "dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": attn_implementation,
    }
    if trust_remote_code:
        model_kwargs["trust_remote_code"] = True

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


def _maybe_compile_whisper_model(model, use_gpu: bool):
    if not use_gpu:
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


def load_local_asr_model(model_id: str, device_selection: str, cache_path: str, model_precision: str = "fp16") -> bool:
    global local_model_components
    global LAST_LOCAL_ASR_LOAD_ERROR

    with model_load_lock:
        normalized_precision = _normalize_model_precision(model_precision)
        target_identifier = (model_id, device_selection, cache_path, normalized_precision)
        model_backend = get_local_model_backend(model_id)
        current_identifier = local_model_components.get("model_identifier")

        if current_identifier == target_identifier and local_model_components.get("model") is not None:
            print(
                f"[INFO] Lokales ASR-Modell '{model_id}' auf Geraet '{device_selection}' mit Precision '{normalized_precision}' (Cache: '{cache_path or 'Standard'}') ist bereits geladen.",
                file=sys.stderr,
            )
            LAST_LOCAL_ASR_LOAD_ERROR = None
            return True

        _cleanup_previous_model()

        print(
            f"[INFO] Lade lokales ASR-Modell: '{model_id}' (Backend: {model_backend}) auf Geraet '{device_selection}' mit Precision '{normalized_precision}' und Cache-Pfad: '{cache_path or 'Standard'}'...",
            file=sys.stderr,
        )
        huggingface_token: Optional[str] = None
        try:
            use_gpu, target_device, torch_dtype, attn_implementation = _prepare_model_loading_options(device_selection, normalized_precision)
            attn_implementation = _resolve_backend_attention_implementation(model_id, attn_implementation)
            resolved_cache_path = resolve_local_model_cache_path(cache_path)
            huggingface_token = _resolve_huggingface_token()
            uses_bnb_quantization = _uses_bitsandbytes_quantization(normalized_precision)

            if resolved_cache_path:
                os.makedirs(resolved_cache_path, exist_ok=True)
            if uses_parakeet_backend(model_id):
                # ONNX weights run in onnxruntime: precision and bitsandbytes settings do not apply.
                model = _load_parakeet_model(model_id, use_gpu, resolved_cache_path, huggingface_token)
                _store_local_model_components(model, None, target_identifier, model_backend)
                LAST_LOCAL_ASR_LOAD_ERROR = None
                print(
                    f"[INFO] Modell '{model_id}' erfolgreich geladen (onnx-asr, {'CUDA' if use_gpu else 'CPU'}).",
                    file=sys.stderr,
                )
                return True
            if uses_cohere_backend(model_id) or uses_cohere_v2_backend(model_id):
                pretrained_source, pretrained_args = _resolve_cohere_pretrained_source(
                    model_id,
                    resolved_cache_path,
                    huggingface_token,
                )
            else:
                pretrained_source, pretrained_args = _resolve_local_pretrained_source(model_id, resolved_cache_path)
            pretrained_args = _with_huggingface_token(pretrained_args, huggingface_token)

            if uses_cohere_backend(model_id):
                dynamic_modules_cache = _configure_hf_dynamic_module_cache(resolved_cache_path)
                if dynamic_modules_cache:
                    print(f"[INFO] Cohere Dynamic-Module-Cache: '{dynamic_modules_cache}'", file=sys.stderr)
                processor = AutoProcessor.from_pretrained(pretrained_source, trust_remote_code=True, **pretrained_args)
                model_kwargs = _build_model_kwargs(
                    normalized_precision,
                    use_gpu,
                    target_device,
                    torch_dtype,
                    attn_implementation,
                    trust_remote_code=True,
                )
                model = _load_auto_speech_model(pretrained_source, pretrained_args, model_kwargs)
            elif uses_cohere_v2_backend(model_id):
                # Native transformers class (CohereAsrV2ForConditionalGeneration), sdpa attention.
                processor = AutoProcessor.from_pretrained(pretrained_source, **pretrained_args)
                model_kwargs = _build_model_kwargs(
                    normalized_precision,
                    use_gpu,
                    target_device,
                    torch_dtype,
                    attn_implementation,
                )
                model = _load_auto_speech_model(pretrained_source, pretrained_args, model_kwargs)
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
                    model = _maybe_compile_whisper_model(model, use_gpu)

            model.eval()
            if (
                (uses_cohere_backend(model_id) or uses_cohere_v2_backend(model_id))
                and target_device != "cpu"
                and not uses_bnb_quantization
            ):
                model.to(target_device)
            model_device, _ = _get_model_device_and_dtype(model)
            if not use_gpu and model_device.type != "cpu":
                model.to("cpu")
            if uses_cohere_backend(model_id):
                _ensure_cohere_generation_token_ids(model, processor)
                _install_cohere_inference_patch(model, normalized_precision)
            elif uses_cohere_v2_backend(model_id):
                # Every call passes max_new_tokens (at most 374); the snapshot's max_length=512 only made
                # transformers warn about both being set on each batch.
                if getattr(model, "generation_config", None) is not None:
                    model.generation_config.max_length = None
                if not uses_bnb_quantization:
                    _install_cohere_v2_graphs(model, processor)

            _store_local_model_components(model, processor, target_identifier, model_backend)
            LAST_LOCAL_ASR_LOAD_ERROR = None
            model_device, _ = _get_model_device_and_dtype(model)
            print(f"[INFO] Modell '{model_id}' erfolgreich auf '{str(model_device)}' geladen.", file=sys.stderr)
            return True
        except Exception as exc:
            formatted_error = _format_model_load_error(model_id, exc, token_present=bool(huggingface_token))
            LAST_LOCAL_ASR_LOAD_ERROR = f"{type(exc).__name__}: {formatted_error}"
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
            _uninstall_cohere_inference_patch()
            _store_local_model_components(None, None, None, None)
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


def _load_parakeet_model(model_id: str, use_gpu: bool, cache_path: str, huggingface_token: Optional[str]):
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


def _transcribe_whisper_batch(processor, model, audio_batch: List[np.ndarray], language: str) -> List[str]:
    model_device, model_dtype = _get_model_device_and_dtype(model)
    input_features = _build_whisper_input_features(processor, audio_batch, model_device, model_dtype)

    generate_kwargs = {"task": "transcribe"}
    if language and language != "auto":
        generate_kwargs["language"] = language

    with torch.inference_mode():
        predicted_ids = model.generate(input_features, **generate_kwargs)

    transcriptions = processor.batch_decode(predicted_ids, skip_special_tokens=True)
    return [transcription.strip() for transcription in transcriptions]


def _cohere_transcribe_via_generate_api(processor, model, audio_batch: List[np.ndarray], language: str) -> List[str]:
    normalized_audio_batch = _normalize_audio_batch(audio_batch)
    model_device, model_dtype = _get_model_device_and_dtype(model)
    inputs = processor(
        normalized_audio_batch,
        sampling_rate=16000,
        return_tensors="pt",
        language=language,
        punctuation=True,
    )
    audio_chunk_index = inputs.get("audio_chunk_index")
    inputs = inputs.to(model_device, dtype=model_dtype)

    with torch.inference_mode():
        predicted_ids = model.generate(**inputs, max_new_tokens=256)

    decode_kwargs = {"skip_special_tokens": True, "language": language}
    if audio_chunk_index is not None:
        decode_kwargs["audio_chunk_index"] = audio_chunk_index
    texts = processor.decode(predicted_ids, **decode_kwargs)
    if isinstance(texts, str):
        texts = [texts]
    return [str(text).strip() for text in texts]


def _has_triton() -> bool:
    try:
        from torch.utils._triton import has_triton

        return bool(has_triton())
    except Exception:
        return False


def _cohere_transcribe_via_transcribe_api(processor, model, audio_batch: List[np.ndarray], language: str, batch_size: int) -> List[str]:
    if not hasattr(model, "transcribe"):
        raise AttributeError("Das geladene Cohere-Modell bietet keine transcribe()-Methode an.")

    model_device, _ = _get_model_device_and_dtype(model)
    enable_compile = model_device.type == "cuda"
    if enable_compile and cohere_cuda_graphs_active(model):
        # CUDA-Graphen ersetzen Encoder und Decoder bereits; torch.compile der Encoder-Layer
        # wuerde Dynamo in die Graph-Captures ziehen.
        enable_compile = False
    elif enable_compile:
        # torch.compile / Inductor JIT-compiles the kernel wrappers with a host C++ compiler
        # on the first inference. Skip compile (run eager) when none is available so a
        # compiler-less environment degrades gracefully instead of raising
        # "InductorError: No working C++ compiler": MSVC 'cl' on Windows, g++/clang++/c++
        # elsewhere (the Linux container image ships build-essential, so g++ is present).
        # Inductor also needs Triton for the CUDA kernels; without it the first call raises
        # TritonMissing (a Windows venv usually has no triton).
        if os.name == "nt":
            has_cxx = shutil.which("cl") is not None
        else:
            has_cxx = any(shutil.which(cxx) for cxx in ("g++", "clang++", "c++"))
        skip_reason = None
        if not has_cxx:
            skip_reason = "kein C++-Compiler (cl/g++) gefunden"
        elif not _has_triton():
            skip_reason = "Triton nicht installiert"
        if skip_reason is not None:
            enable_compile = False
            if skip_reason not in _LOGGED_COMPILE_SKIP_REASONS:
                _LOGGED_COMPILE_SKIP_REASONS.add(skip_reason)
                print(f"[INFO] Cohere transcribe()-Compile deaktiviert: {skip_reason}.", file=sys.stderr)

    transcribe_kwargs = {
        "processor": processor,
        "audio_arrays": _normalize_audio_batch(audio_batch),
        "sample_rates": [16000] * len(audio_batch),
        "language": language,
        "punctuation": True,
        "batch_size": max(1, int(batch_size)),
        "compile": enable_compile,
    }
    if os.name != "nt":
        transcribe_kwargs["pipeline_detokenization"] = True

    texts = model.transcribe(**transcribe_kwargs)
    return [str(text).strip() for text in texts]


def _transcribe_cohere_batch(processor, model, audio_batch: List[np.ndarray], language: str, batch_size: int) -> List[str]:
    model_id = (local_model_components.get("model_identifier") or ("", "", ""))[0]
    effective_language = get_effective_transcription_language(model_id, language)
    effective_batch_size = max(1, min(int(batch_size), COHERE_MAX_INFERENCE_BATCH_SIZE))
    transcriptions: List[str] = []

    for start_index in range(0, len(audio_batch), effective_batch_size):
        sub_batch = audio_batch[start_index:start_index + effective_batch_size]
        try:
            transcriptions.extend(
                _cohere_transcribe_via_transcribe_api(
                    processor,
                    model,
                    sub_batch,
                    effective_language,
                    effective_batch_size,
                )
            )
        except Exception as exc:
            print(
                f"[WARNUNG] Cohere transcribe()-Pfad fehlgeschlagen ({type(exc).__name__}: {exc}). Fallback auf processor/generate/decode.",
                file=sys.stderr,
            )
            transcriptions.extend(_cohere_transcribe_via_generate_api(processor, model, sub_batch, effective_language))

    return transcriptions


def cohere_v2_prompt_language(language: Optional[str]) -> Optional[str]:
    """The language slot of Cohere 2.0's prompt: a code it knows, or None for its own detection (<|unklang|>)."""

    normalized = (language or "auto").strip().lower()
    return normalized if normalized in COHERE_LANGUAGE_CODES else None


def cohere_v2_max_new_tokens(audio_batch: List[np.ndarray], sample_rate: int = 16000) -> int:
    """Token budget of one Cohere 2.0 batch: its longest row (at most one 35 s chunk) at 10 tokens/s, at least 24."""

    longest = max((len(audio) for audio in audio_batch), default=0) / float(sample_rate)
    seconds = min(longest, COHERE_V2_MAX_CHUNK_SECONDS)
    return max(COHERE_V2_MIN_NEW_TOKENS, int(seconds * COHERE_V2_TOKENS_PER_SECOND) + COHERE_V2_MIN_NEW_TOKENS)


def _transcribe_cohere_v2_batch(processor, model, audio_batch: List[np.ndarray], language: str, batch_size: int) -> List[str]:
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
        graphs = _COHERE_V2_GRAPHS
        if graphs is not None and graphs.model is model:
            try:
                predicted_ids = graphs.generate(inputs)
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
        transcriptions.extend(str(text).strip() for text in texts)
    return transcriptions


def transcribe_local_asr(audio_data_np: np.ndarray, language: str) -> str:
    return transcribe_local_asr_batch([audio_data_np], language=language, batch_size=1)[0]


def transcribe_local_asr_batch(audio_batch: List[np.ndarray], language: str, batch_size: int) -> List[str]:
    components = local_model_components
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
    if model_backend == "cohere_transcribe":
        return _transcribe_cohere_batch(processor, model, audio_batch, language=language, batch_size=batch_size)
    if model_backend == "cohere_transcribe_v2":
        return _transcribe_cohere_v2_batch(processor, model, audio_batch, language=language, batch_size=batch_size)
    return _transcribe_whisper_batch(processor, model, audio_batch, language=language)
