import type { PerfSnapshot } from "./PerfPanel";
import type { PortsRequest, PortsState } from "./PortsPanel";

export type AdminOption = {
  label: string;
  value: string;
  // Devices only (cuda:N): whether the card runs bf16 (false on pre-Ampere cards such as the RTX 2070 SUPER).
  bf16?: boolean;
};

export type ModelOption = AdminOption & {
  backend: string;
  active: boolean;
  // In loaded_models: the server serves it (it may still be loading or have failed).
  served?: boolean;
  loaded: boolean;
};

// One entry of loaded_models. A missing override means the value the model runs with without one.
export type LoadedModelEntry = {
  id: string;
  local_gpu_device?: string;
  local_model_precision?: string;
  batch_max_segments?: number;
  cohere_cuda_graphs?: boolean;
  transcription_language?: string;
};

export type AdminSettings = {
  local_model: string;
  local_gpu_device: string;
  local_model_precision: string;
  local_model_cache_path: string;
  transcription_language: string;
  batch_max_segments: number;
  batch_max_audio_seconds: number;
  scheduler_long_job_min_chunks: number;
  scheduler_max_parallel_long_jobs: number;
  scheduler_first_chunk_fast_path: boolean;
  cuda_memory_trim_after_batch: boolean;
  cohere_cuda_graphs: boolean;
  cohere_language_detection: boolean;
  redimnet_max_batch_size: number;
  debug_retain_history_audio: boolean;
  // Masked by the server ("hf_…abcd"); the clear text never reaches the browser.
  huggingface_token: string;
  huggingface_token_set?: boolean;
  segmentation_model_path: string;
  speaker_turns_enabled: boolean;
  unknown_model_fallback?: boolean;
  loaded_models?: LoadedModelEntry[];
  model_profiles?: Record<string, Partial<AdminSettings>>;
};

export type HistoryRetryMode = "transcript" | "transcript_embedding" | null;

export type HistoryDebugAudio = {
  status: "available" | "not_retained";
  reason?: string | null;
  filename?: string | null;
  content_type?: string | null;
  size_bytes?: number | null;
  capture_duration_ms?: number | null;
};

export type HistoryEntry = {
  history_id: string;
  timestamp?: string;
  source_ip?: string;
  engine?: string;
  model_id?: string;
  transcription_language?: string;
  mode?: string | null;
  total_duration_ms: number | null;
  transcription_duration_ms: number | null;
  voice_vector_duration_ms: number | null;
  // Only while debug recording is on; otherwise just the length.
  transcript?: string;
  transcript_chars?: number;
  batched?: boolean;
  segment_count?: number;
  retry_of: string | null;
  retry_mode: HistoryRetryMode;
  debug_audio: HistoryDebugAudio | null;
};

export type HistoryRetryResponse = {
  ok: boolean;
  history_id: string;
  retry_of: string;
  mode: Exclude<HistoryRetryMode, null>;
  status: "completed" | "partial";
  timings_ms: Record<string, number>;
  transcript: string;
  warnings: Array<{ code: string; message: string }>;
};

export type ManagedModel = {
  id: string;
  label: string;
  backend: string;
  active: boolean;
  served?: boolean;
  // Served models only: resident, loading (a load is running right now), failed or not_loaded.
  serving_state?: "resident" | "loading" | "failed" | "not_loaded" | null;
  load_error?: string | null;
  device?: string | null;
  weights_mb?: number | null;
  // Resident models: dtype of the loaded weights ("float16") and the precision setting it was loaded with ("bf16").
  precision?: string | null;
  requested_precision?: string | null;
  loaded: boolean;
  status: string;
  local_path: string | null;
  cache_path: string | null;
  storage_root: string;
  approx_size_gb: number | null;
  size_on_disk_gb: number | null;
  error: string | null;
  updated_at: string | null;
};

export type SettingsResponse = {
  settings: AdminSettings;
  options: {
    models: ModelOption[];
    devices: AdminOption[];
    precisions: AdminOption[];
    languages: AdminOption[];
  };
  models: ManagedModel[];
  loaded_model_identifier: string[] | null;
  model_fields: Record<string, string[]>;
  service_fields: string[];
  model_override_fields?: string[];
};

export type SettingsSaveResponse = SettingsResponse & {
  ok: boolean;
  model_reloaded: boolean;
  model_loaded: boolean | null;
  load_error: string | null;
  load_errors?: Record<string, string>;
};

export type StatsResponse = {
  summary: {
    total_requests: number;
    failed_batches?: number;
    avg_total_duration_ms: number | null;
    avg_transcription_duration_ms: number | null;
  };
  history: HistoryEntry[];
};

export type QueueJob = {
  request_id: string;
  state: "active" | "waiting";
  is_long: boolean;
  total_chunks: number;
  completed_chunks: number;
  pending_chunks: number;
  inflight_chunks: number;
  batch_count: number;
  queue_wait_ms: number;
};

export type QueueResponse = {
  worker_running: boolean;
  queue_size: number;
  pending_buffer_size: number;
  active_jobs: number;
  waiting_jobs: number;
  active_batch_id: string | null;
  active_batch_size: number;
  active_batch_audio_seconds: number;
  active_batch_started_at: string | null;
  active_batch_fast_path: boolean;
  last_batch_completed_at: string | null;
  last_batch_duration_ms: number | null;
  last_error: string | null;
  total_batches_processed: number;
  total_segments_processed: number;
  recent_batches: Array<Record<string, unknown>>;
  recent_jobs: Array<Record<string, unknown>>;
  jobs: QueueJob[];
};

export type BenchmarkResponse = {
  ok: boolean;
  file_name: string;
  workflow: string;
  model_id: string;
  transcription_language: string;
  repeat_count: number;
  audio_seconds: number;
  total_audio_seconds: number;
  chunks_per_run: number;
  total_chunks: number;
  batches_used: number;
  total_wall_time_ms: number;
  avg_wall_time_per_run_ms: number;
  rtf: number | null;
  transcripts_match: boolean;
  transcript: string;
  peak_vram_reserved_mb: number | null;
  peak_vram_allocated_mb: number | null;
};

export type AudioProcessMode = "embedding" | "transcript" | "transcript_embedding" | "diarization";

export type SpeakerRefinementMode = "off" | "shadow" | "conservative";

export type KnownSpeakerProfile = {
  id: string;
  embeddings: number[][];
};

export type AudioProcessRequest = {
  schema_version: "2.0";
  mode: AudioProcessMode;
  // One of the served models; without it the server uses its default model.
  model?: string;
  diarization?: {
    expected_speakers?: number;
    known_speakers: KnownSpeakerProfile[];
    speaker_refinement?: SpeakerRefinementMode;
    unknown_speaker_audio?: boolean;
  };
};

export type UnknownSpeakerAudio = {
  mime_type: string;
  encoding: "base64";
  data: string;
  duration_ms: number;
  snippets: Array<{
    start_ms: number;
    end_ms: number;
    duration_ms: number;
    centrality: number;
  }>;
};

export type AudioProcessUnknownSpeaker = Record<string, unknown> & {
  speaker_id: string;
  diarization_speaker_id: string;
  speaker_kind: "unknown" | "unresolved";
  audio?: UnknownSpeakerAudio;
};

export type AudioProcessTranscriptSegment = {
  start_ms: number;
  end_ms: number;
  speaker_id: string;
  diarization_speaker_id: string;
  refined_diarization_speaker_id?: string;
  speaker_kind: "known" | "unknown" | "unresolved";
  text: string;
  overlap?: boolean;
  /** Language the segment was decoded in (ISO code, e.g. "de"). */
  language?: string;
  /** Where that language came from: speaker, turn, request or setting. */
  language_source?: string;
  [key: string]: unknown;
};

export type AudioProcessResult = {
  transcript?: {
    text: string;
    segments?: AudioProcessTranscriptSegment[];
  };
  embedding?: {
    vector: number[];
  } | null;
  speaker_counts?: {
    expected: number | null;
    detected: number;
    known_provided: number;
    known_assigned: number;
    unknown: number;
    unresolved: number;
  };
  speaker_assignments?: Array<Record<string, unknown>>;
  unknown_speakers?: AudioProcessUnknownSpeaker[];
  unresolved_speakers?: AudioProcessUnknownSpeaker[];
  unresolved_known_speakers?: string[];
  speaker_refinement?: {
    mode: SpeakerRefinementMode;
    status: "disabled" | "not_needed" | "shadow" | "applied" | "rejected";
    eligible_windows: number;
    proposed_turns: number;
    applied_turns: number;
    reassigned_duration_ms: number;
    processing_ms: number;
    rollback_reason: string | null;
    changes_truncated: boolean;
    changes: Array<{
      turn_index: number;
      start_ms: number;
      end_ms: number;
      from_speaker_id: string;
      to_speaker_id: string;
      supporting_windows: number;
      evidence_duration_ms: number;
      evidence_coverage: number;
      weighted_vote_share: number;
      target_cosine: number;
      own_cosine: number;
      similarity_gain: number;
      runner_up_margin: number;
      short_turn_exception: boolean;
      applied: boolean;
    }>;
  };
  [key: string]: unknown;
};

export type AudioProcessResponse = {
  schema_version: "2.0";
  request_id: string;
  status: "completed" | "partial";
  mode: AudioProcessMode;
  audio: {
    duration_ms: number;
  };
  models: Record<string, Record<string, unknown>>;
  timings_ms: Record<string, number>;
  result: AudioProcessResult;
  warnings: Array<Record<string, unknown> | string>;
};

// --- Auth / API keys ---
export type WhoAmI = {
  username: string;
  must_change_password: boolean;
  expires_at?: string | null;
};

export type ApiKeyUsage = {
  total_seconds_processed: number;
  request_count: number;
  last_used_at: string | null; // day, YYYY-MM-DD
};

export type ApiKeyInfo = {
  id: string;
  alias: string;
  hint: string | null;
  created_at: string | null;
  usage: ApiKeyUsage;
};

export type CreatedApiKey = {
  id: string;
  alias: string;
  hint: string | null;
  created_at: string;
  token: string;
};

/**
 * All admin requests carry the httpOnly session cookie (same-origin), so no key handling
 * is needed client-side. 401 -> not logged in; 403 password_change_required -> forced
 * password change. Both are surfaced as distinct error messages the UI reacts to.
 */
async function requestJson<T>(input: string, init?: RequestInit): Promise<T> {
  const nextHeaders = new Headers(init?.headers ?? {});
  if (!(init?.body instanceof FormData) && !nextHeaders.has("Content-Type")) {
    nextHeaders.set("Content-Type", "application/json");
  }

  const response = await fetch(input, {
    credentials: "include",
    ...init,
    headers: nextHeaders,
  });

  await throwForStatus(response);
  if (response.status === 204) {
    return undefined as T;
  }
  return response.json() as Promise<T>;
}

/** FastAPI details are a string, or for 422 a list of {loc, msg}: "batch_size: must be <= 256". */
export function describeErrorDetail(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    return detail
      .map((item) => {
        const entry = item as { loc?: unknown[]; msg?: string };
        const field = Array.isArray(entry.loc) ? entry.loc.filter((part) => part !== "body").join(".") : "";
        return field ? `${field}: ${entry.msg ?? "invalid"}` : entry.msg ?? "invalid";
      })
      .join("; ");
  }
  return `HTTP ${status}`;
}

async function readErrorDetail(response: Response): Promise<string> {
  const payload = (await response.json().catch(() => ({}))) as { detail?: unknown };
  return describeErrorDetail(payload.detail, response.status);
}

/** 401 -> "unauthorized", 403 password_change_required -> "password_change_required", else the server message. */
async function throwForStatus(response: Response): Promise<void> {
  if (response.ok) {
    return;
  }
  if (response.status === 401) {
    throw new Error("unauthorized");
  }
  const message = await readErrorDetail(response);
  if (response.status === 403 && message === "password_change_required") {
    throw new Error("password_change_required");
  }
  throw new Error(message);
}

export async function login(username: string, password: string) {
  return requestJson<WhoAmI>("/api/admin/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function logout() {
  return requestJson<{ ok: boolean }>("/api/admin/auth/logout", { method: "POST" });
}

export async function whoami() {
  return requestJson<WhoAmI>("/api/admin/auth/whoami", { method: "GET" });
}

export async function changePassword(currentPassword: string, newPassword: string) {
  return requestJson<{ ok: boolean; must_change_password: boolean }>("/api/admin/auth/change-password", {
    method: "POST",
    body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
  });
}

export async function getAuthSetup() {
  return requestJson<{ setup_required: boolean }>("/api/admin/auth/setup", { method: "GET" });
}

export async function listApiKeys(signal?: AbortSignal) {
  return requestJson<{ keys: ApiKeyInfo[] }>("/api/admin/api-keys", { method: "GET", signal });
}

export async function createApiKey(alias: string) {
  return requestJson<CreatedApiKey>("/api/admin/api-keys", {
    method: "POST",
    body: JSON.stringify({ alias }),
  });
}

export async function deleteApiKey(id: string) {
  return requestJson<void>(`/api/admin/api-keys/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function getSettings() {
  return requestJson<SettingsResponse>("/api/admin/settings", { method: "GET" });
}

export const ACTIVE_MODEL_CHANGED = "active_model_changed";

// local_model stays out: only the served-models apply changes the default model, a form opened before a switch must not switch it back.
// expected_local_model stops that form from writing the old model's values onto the new one: the save then fails with
// ACTIVE_MODEL_CHANGED.
// The Hugging Face token travels only when a new one was typed (tokenDraft) or an explicit clear was asked for;
// the masked value in `settings` is never sent back.
export async function saveSettings(settings: AdminSettings, token?: { draft: string; clear: boolean }) {
  const {
    local_model: _localModel,
    loaded_models: _loadedModels,
    model_profiles: _modelProfiles,
    huggingface_token: _maskedToken,
    huggingface_token_set: _tokenSet,
    ...editableSettings
  } = settings;
  const payload: Record<string, unknown> = { ...editableSettings, expected_local_model: settings.local_model };
  if (token?.clear) {
    payload.huggingface_token_clear = true;
  } else if (token?.draft.trim()) {
    payload.huggingface_token = token.draft.trim();
  }

  return requestJson<SettingsSaveResponse>("/api/admin/settings", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

// Which models the server serves (loaded_models) and the default among them. The server loads added models, unloads
// removed ones and reloads only entries whose load values changed; the others keep serving.
export async function setServedModels(loadedModels: LoadedModelEntry[], defaultModel: string) {
  return requestJson<SettingsSaveResponse>("/api/admin/models/served", {
    method: "PUT",
    body: JSON.stringify({ loaded_models: loadedModels, default_model: defaultModel }),
  });
}

// Built-in GPU tiers ("32GB VRAM", "24GB VRAM", "24+8 VRAM") plus saved presets. Loading one fills the settings form;
// Save Settings applies it through the normal PUT. A preset only carries runtime/VRAM keys, never tokens or paths.
// model_id names the model a preset belongs to, null means it fits every model.
export type SettingsPreset = {
  name: string;
  built_in: boolean;
  description: string;
  target_vram_gb?: number | null;
  note?: string | null;
  created_at?: string | null;
  model_id: string | null;
  values: Partial<AdminSettings>;
};

export async function listPresets() {
  return requestJson<{ presets: SettingsPreset[] }>("/api/admin/settings/presets", { method: "GET" });
}

export async function savePreset(name: string, values: AdminSettings) {
  return requestJson<{ ok: boolean; preset: SettingsPreset }>(`/api/admin/settings/presets/${encodeURIComponent(name)}`, {
    method: "PUT",
    body: JSON.stringify({ values }),
  });
}

export async function deletePreset(name: string) {
  return requestJson<{ ok: boolean }>(`/api/admin/settings/presets/${encodeURIComponent(name)}`, { method: "DELETE" });
}

export async function getModels(storagePath?: string, signal?: AbortSignal) {
  const query = storagePath !== undefined ? `?storage_path=${encodeURIComponent(storagePath)}` : "";
  return requestJson<{ models: ManagedModel[] }>(`/api/admin/models${query}`, { method: "GET", signal });
}

export async function downloadModel(modelId: string, storagePath: string, huggingfaceToken?: string) {
  return requestJson<{ job: Record<string, unknown>; models: ManagedModel[] }>("/api/admin/models/download", {
    method: "POST",
    body: JSON.stringify({
      model_id: modelId,
      storage_path: storagePath,
      huggingface_token: huggingfaceToken,
    }),
  });
}

export async function deleteModel(modelId: string, storagePath: string) {
  return requestJson<{ ok: boolean; removed: boolean; removed_path: string | null; storage_root: string; models: ManagedModel[] }>(
    "/api/admin/models/delete",
    {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        storage_path: storagePath,
      }),
    },
  );
}

export async function getStats(signal?: AbortSignal) {
  return requestJson<StatsResponse>("/api/admin/stats", { method: "GET", signal });
}

export async function retryHistoryAudio(historyId: string) {
  return requestJson<HistoryRetryResponse>(
    `/api/admin/history/${encodeURIComponent(historyId)}/retry`,
    { method: "POST" },
  );
}

function filenameFromContentDisposition(headerValue: string | null) {
  if (!headerValue) {
    return null;
  }

  const encodedMatch = headerValue.match(/filename\*=UTF-8''([^;]+)/i);
  if (encodedMatch?.[1]) {
    try {
      return decodeURIComponent(encodedMatch[1].trim().replace(/^"|"$/g, ""));
    } catch {
      // Fall through to the plain filename form.
    }
  }

  const plainMatch = headerValue.match(/filename="([^"]+)"|filename=([^;]+)/i);
  return (plainMatch?.[1] ?? plainMatch?.[2] ?? "").trim() || null;
}

function safeDownloadFilename(value: string | null, fallback: string) {
  const leafName = (value ?? "").split(/[\\/]/).pop()?.trim() ?? "";
  const sanitized = leafName.replace(/[\u0000-\u001f<>:"/\\|?*]/g, "_");
  return sanitized && sanitized !== "." && sanitized !== ".." ? sanitized : fallback;
}

export async function downloadHistoryAudio(historyId: string, fallbackFilename?: string | null) {
  const response = await fetch(`/api/admin/history/${encodeURIComponent(historyId)}/audio`, {
    method: "GET",
    credentials: "include",
  });

  await throwForStatus(response);

  const fallback = safeDownloadFilename(fallbackFilename ?? null, `history-audio-${historyId}`);
  return {
    blob: await response.blob(),
    filename: safeDownloadFilename(
      filenameFromContentDisposition(response.headers.get("Content-Disposition")),
      fallback,
    ),
  };
}

// --- Debug switch (shared G3 contract, backend/g3_debug.py) ---
export type DebugHours = 1 | 8 | 24 | null; // null: until switched off
export type DebugState = {
  on: boolean;
  until: number | null; // Unix seconds; null while on: until switched off
  records: string;
};

export async function getDebug(signal?: AbortSignal) {
  return requestJson<DebugState>("/api/admin/debug", { method: "GET", signal });
}

export async function setDebug(on: boolean, hours: DebugHours) {
  return requestJson<DebugState>("/api/admin/debug", { method: "PUT", body: JSON.stringify(on ? { on, hours } : { on }) });
}

/** The addresses and ports of backend/g3_tls.py: PUT with a body, else GET. */
export const portsRequest: PortsRequest = (body, signal) =>
  requestJson<PortsState>("/api/admin/ports", { method: body ? "PUT" : "GET", body: body && JSON.stringify(body), signal });

export async function getQueue(signal?: AbortSignal) {
  return requestJson<QueueResponse>("/api/admin/queue", { method: "GET", signal });
}

export async function getPerf(signal?: AbortSignal) {
  return requestJson<PerfSnapshot>("/api/admin/perf", { method: "GET", signal });
}

export async function runBenchmark(file: File, repeatCount: number, modelId?: string) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("repeat_count", String(repeatCount));
  if (modelId) {
    formData.append("model_id", modelId);
  }

  const response = await fetch("/api/admin/benchmark", {
    method: "POST",
    credentials: "include",
    body: formData,
  });

  await throwForStatus(response);
  return response.json() as Promise<BenchmarkResponse>;
}

export async function processAudioV2(file: File, request: AudioProcessRequest, apiKey?: string) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append(
    "request",
    new Blob([JSON.stringify(request)], { type: "application/json" }),
    "request.json",
  );

  const headers = new Headers();
  const explicitKey = apiKey?.trim() ?? "";
  if (explicitKey) {
    headers.set("Authorization", `Bearer ${explicitKey}`);
  }

  const response = await fetch("/v2/audio/process", {
    method: "POST",
    credentials: "include",
    headers,
    body: formData,
  });

  // Without a typed key the admin session is the credential: a 401 then means the session expired.
  if (response.status === 401 && !explicitKey) {
    throw new Error("unauthorized");
  }
  if (!response.ok) {
    const payload = (await response.json().catch(() => ({}))) as {
      error?: { code?: string; message?: string };
      detail?: string;
    };
    const message = payload.error?.message ?? payload.detail ?? `HTTP ${response.status}`;
    const code = payload.error?.code;
    throw new Error(code ? `${code}: ${message}` : message);
  }

  return response.json() as Promise<AudioProcessResponse>;
}
