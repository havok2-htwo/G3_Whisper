// Whisper adapter for the shared ServedModelsPanel: maps GET /api/admin/settings (models, loaded_models, options) to
// the panel's types and back. The backend contract is unchanged: loaded_models entries carry exactly the override
// keys below (LOADED_MODEL_OVERRIDE_KEYS on the server).
import type { AdminOption, AdminSettings, LoadedModelEntry, ManagedModel } from "./api";
import type {
  DownloadState,
  ServedCatalogModel,
  ServedEntry,
  ServedField,
  ServedFieldOption,
  ServedModelState,
  ServedSaved,
} from "./ServedModelsPanel";

export function formatBackendLabel(backend: string) {
  if (backend === "cohere_transcribe_v2") return "Cohere 2.0";
  return backend === "parakeet" ? "Parakeet (ONNX)" : "Whisper";
}

function downloadState(status: string): DownloadState {
  if (status === "ready" || status === "downloading" || status === "partial" || status === "error") return status;
  return "missing";
}

export function servedCatalog(models: ManagedModel[]): ServedCatalogModel[] {
  return models.map((model) => {
    const measured = model.size_on_disk_gb !== null && model.size_on_disk_gb !== undefined && model.status === "ready";
    const download = downloadState(model.status);
    return {
      id: model.id,
      label: model.label,
      sub: formatBackendLabel(model.backend),
      sizeGb: measured ? model.size_on_disk_gb : model.approx_size_gb,
      sizeIsEstimate: !measured,
      download,
      downloadProgress: null,
      downloadedGb: download === "downloading" ? model.size_on_disk_gb : null,
      totalGb: download === "downloading" ? model.approx_size_gb : null,
      downloadError: model.error,
      cachePath: model.local_path || model.cache_path || model.storage_root,
      canDelete: Boolean(model.cache_path),
    };
  });
}

export function servedSaved(settings: AdminSettings): ServedSaved {
  return {
    entries: (settings.loaded_models ?? []).map((entry) => ({ ...entry }) as ServedEntry),
    defaultModel: settings.local_model,
  };
}

/** Panel entries back to the server's loaded_models shape (the panel already dropped blank keys). */
export function toLoadedModels(entries: ServedEntry[]): LoadedModelEntry[] {
  return entries.map((entry) => ({ ...entry }) as LoadedModelEntry);
}

// Setting value (local_model_precision) → torch dtype name, the spelling the Precision column and the editor use.
const PRECISION_DTYPE: Record<string, string> = { bf16: "bfloat16", fp16: "float16", fp32: "float32" };
const PRECISION_LABEL: Record<string, string> = { ...PRECISION_DTYPE, int8_bnb: "int8 (bitsandbytes)" };

export function servedStates(models: ManagedModel[], settings: AdminSettings, devices: AdminOption[]): ServedModelState[] {
  const byId = new Map(models.map((model) => [model.id, model]));
  return (settings.loaded_models ?? []).flatMap((entry): ServedModelState[] => {
    const model = byId.get(entry.id);
    if (!model || !model.serving_state) return [];
    let state: ServedModelState["state"];
    if (model.serving_state === "resident") state = "ready";
    else if (model.serving_state === "loading") state = "loading";
    else if (model.serving_state === "failed") state = "failed";
    else state = model.status === "ready" ? "idle" : "not_downloaded";

    let precision = model.precision ?? null;
    let requestedPrecision: string | null = null;
    let precisionNote: string | null = null;
    const deviceId = model.device ?? (entry.local_gpu_device || settings.local_gpu_device || null);
    const device = devices.find((option) => option.value === deviceId);
    let requested = model.requested_precision ?? null;
    if (!precision && state === "loading" && model.backend !== "parakeet") {
      // Still loading: no weights to read the dtype from yet. Show what the load produces, so a bf16 setting on a card
      // without bf16 reads "bfloat16 → float16" here too, not the raw setting.
      requested = String(entry.local_model_precision || settings.local_model_precision || "") || null;
      const wanted = requested ? PRECISION_DTYPE[requested] : undefined;
      if (wanted) precision = requested === "bf16" && device?.bf16 === false ? "float16" : wanted;
    }
    if (requested && precision) {
      const wanted = PRECISION_DTYPE[requested];
      if (wanted && wanted !== precision) {
        requestedPrecision = wanted;
        precisionNote =
          requested === "bf16" && device?.bf16 === false
            ? `${shortDeviceLabel(device.label)} has no bf16: ${state === "loading" ? "loads" : "loaded"} in ${precision}`
            : deviceId === "cpu"
              ? `The CPU runs ${precision}`
              : `Requested ${wanted}, loaded in ${precision}`;
      } else if (!wanted) {
        // int8 (bitsandbytes) and fp8 compute in a float dtype: show the setting, the dtype in the title.
        precisionNote = `Computes in ${precision}`;
        precision = PRECISION_LABEL[requested] ?? requested;
      }
    }
    return [
      {
        id: entry.id,
        state,
        device: model.device ?? null,
        precision,
        requestedPrecision,
        precisionNote,
        vramMb: model.weights_mb ?? null,
        error: model.load_error ?? null,
      },
    ];
  });
}

function options(list: AdminOption[]): ServedFieldOption[] {
  return list.map((option) => ({ value: option.value, label: option.label }));
}

/** The five per-model overrides of Whisper (LOADED_MODEL_OVERRIDE_KEYS), device first, precision second. */
export function servedFields(
  settings: AdminSettings,
  models: ManagedModel[],
  available: { devices: AdminOption[]; precisions: AdminOption[]; languages: AdminOption[] },
): ServedField[] {
  const backendOf = new Map(models.map((model) => [model.id, model.backend]));
  const notParakeet = (id: string) => backendOf.get(id) !== "parakeet";
  return [
    {
      key: "local_gpu_device",
      label: "Device",
      kind: "select",
      group: "Hardware",
      role: "device",
      options: available.devices.map((option) => ({ value: option.value, label: deviceOptionLabel(option.label) })),
      globalValue: settings.local_gpu_device || null,
    },
    {
      key: "local_model_precision",
      label: "Precision",
      kind: "select",
      group: "Hardware",
      role: "precision",
      appliesTo: notParakeet,
      options: (entry: ServedEntry) => {
        const device = String(entry.local_gpu_device || settings.local_gpu_device || "");
        const noBf16 = available.devices.find((option) => option.value === device)?.bf16 === false;
        // Torch dtype names ("bfloat16"), as in the Precision column and the other G3 servers, not the setting values.
        return available.precisions.map((option) => {
          const label = PRECISION_LABEL[option.value] ?? option.label;
          return noBf16 && option.value === "bf16" ? { value: option.value, label, disabled: true, note: "no bf16 on this GPU" } : { value: option.value, label };
        });
      },
      globalValue: settings.local_model_precision || null,
    },
    {
      key: "batch_max_segments",
      label: "Inference batch size",
      kind: "int",
      group: "Performance",
      min: 1,
      hint: "Audio chunks per GPU pass of this model.",
      globalValue: Number.isFinite(settings.batch_max_segments) ? settings.batch_max_segments : null,
    },
    {
      key: "cohere_cuda_graphs",
      label: "CUDA graphs",
      kind: "bool",
      group: "Performance",
      appliesTo: (id: string) => backendOf.get(id) === "cohere_transcribe_v2",
      globalValue: typeof settings.cohere_cuda_graphs === "boolean" ? settings.cohere_cuda_graphs : null,
    },
    {
      key: "transcription_language",
      label: "Language without request language",
      kind: "select",
      group: "Generation",
      appliesTo: notParakeet,
      options: options(available.languages),
      globalValue: settings.transcription_language || null,
    },
  ];
}

// The server names a card like nvidia-smi with its memory: "GPU 1 · GeForce RTX 2070 SUPER · 8 GB".
const MEMORY_SUFFIX = /\s*(?:·\s*\d+(?:\.\d+)?\s*GB|\(\d+(?:\.\d+)?\s*GB\))$/;

function cardName(label: string): string {
  return label.replace(/(^|·\s*)GeForce\s+/i, "$1");
}

/** Device column / header spelling: "GPU 1 · RTX 2070 SUPER" (no vendor prefix, no memory size). */
export function shortDeviceLabel(label: string): string {
  return cardName(label).replace(MEMORY_SUFFIX, "");
}

/** Device select spelling, as in the other G3 servers: "GPU 1 · RTX 2070 SUPER (8 GB)". */
function deviceOptionLabel(label: string): string {
  const name = cardName(label);
  const match = /\s*·\s*(\d+(?:\.\d+)?)\s*GB$/.exec(name);
  return match ? `${name.slice(0, match.index)} (${match[1]} GB)` : name;
}

/** "cuda:1" → "GPU 1 · RTX 2070 SUPER" for the Device column (the server label without vendor prefix and size). */
export function deviceLabeler(devices: AdminOption[]) {
  return (id: string) => {
    const option = devices.find((item) => item.value === id);
    if (option) return shortDeviceLabel(option.label);
    const match = /^cuda:(\d+)$/.exec(id);
    return match ? `GPU ${match[1]}` : id === "cpu" ? "CPU" : id;
  };
}
