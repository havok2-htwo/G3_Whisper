// G3 shared Models page core (STANDARD.md schema 2, section 4). Copy verbatim to frontend/src/ServedModelsPanel.tsx in
// G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice, together with served-models.css. Do not edit per repo: each repo maps
// its API into the types below with a small adapter in repo code and renders
//   <ServedModelsPanel catalog={…} saved={…} states={…} fields={…} busy={…} onApply={…} onDirtyChange={…} />
// on the Models tab. Header helpers: servedStateBadge(states) and servedModelsChip(saved, catalog, states).
// Imports only from react; must compile under React 18 and 19 types and target ES2020.
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

// ---------- contract types ----------
export type ServedValue = string | number | boolean;
/** One loaded_models entry: catalog id plus per-model overrides (missing key = global value). */
export type ServedEntry = { id: string; [key: string]: ServedValue };

export type DownloadState = "ready" | "downloading" | "partial" | "missing" | "error";
export type ServingState = "ready" | "loading" | "reloading" | "failed" | "not_downloaded" | "idle";

export type ServedCatalogModel = {
  id: string;
  label: string;
  sub?: string; // "qwen2-seqcls · 0.5B params · multilingual"
  sizeGb: number | null;
  sizeIsEstimate: boolean;
  download: DownloadState;
  downloadProgress?: number | null; // 0..100, null = unknown
  downloadedGb?: number | null;
  totalGb?: number | null;
  downloadError?: string | null;
  cachePath?: string | null; // title of the Size cell
  canDelete: boolean; // files exist and the server allows deleting
};

export type ServedModelState = {
  id: string;
  state: ServingState;
  device?: string | null; // effective device id ("cuda:1")
  precision?: string | null; // effective dtype
  requestedPrecision?: string | null; // when it differs: "bfloat16 → float16"
  precisionNote?: string | null;
  vramMb?: number | null;
  error?: string | null;
};

/** note: shown after the label ("(no bf16 on this GPU)"); hint: shown under the field while this disabled option is the
 * effective value (default for bf16: "This GPU has no bf16: the model loads in float16."). */
export type ServedFieldOption = { value: string; label: string; disabled?: boolean; note?: string; hint?: string };

export type ServedField = {
  key: string; // override key in the entry, e.g. "gpu_device"
  label: string;
  kind: "select" | "bool" | "int" | "float" | "text";
  group: "Hardware" | "Performance" | "Limits" | "Generation";
  role?: "device" | "precision"; // feeds the Device / Precision columns and their global fallback
  options?: ServedFieldOption[] | ((entry: ServedEntry) => ServedFieldOption[]); // select; the function sees the draft entry
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
  globalValue: ServedValue | null; // shown as "Global (…)"; the select label is looked up in options
  appliesTo?: (modelId: string) => boolean;
};

export type ServedSaved = { entries: ServedEntry[]; defaultModel: string };

export type ServedModelsPanelProps = {
  title?: string; // default "Models"
  intro?: ReactNode; // service-specific hint under the title
  idPrefix?: string; // default "served"
  catalog: ServedCatalogModel[]; // every model the admin may choose from
  saved: ServedSaved; // server truth (loaded_models + default)
  states: ServedModelState[]; // one per saved loaded model (missing = not applied yet)
  fields: ServedField[]; // [] = no overrides button
  deviceLabel?: (deviceId: string) => string; // "cuda:1" → "GPU 1 · RTX 2070 SUPER"
  busy: boolean; // a save is running
  locked?: boolean; // e.g. OmniVoice engine switch, Whisper model switch: everything read-only
  actionBusy?: { id: string; kind: "download" | "delete" } | null;
  onApply: (entries: ServedEntry[], defaultModel: string) => Promise<void> | void;
  onDownload?: (id: string) => void; // omitted → no Download buttons
  onDelete?: (id: string) => void; // omitted → no Delete buttons; the component asks window.confirm first
  onRefresh?: () => void; // omitted → no Refresh button
  refreshing?: boolean;
  onDirtyChange?: (dirty: boolean) => void; // drives the Models tab dot
};

// ---------- helpers ----------
const GROUPS: ServedField["group"][] = ["Hardware", "Performance", "Limits", "Generation"];

const STATE_VIEW: Record<ServingState | "pending", { tone: string; text: string; word: string }> = {
  ready: { tone: "ok", text: "Ready", word: "ready" },
  loading: { tone: "warn", text: "Loading…", word: "loading" },
  reloading: { tone: "warn", text: "Reloading…", word: "reloading" },
  failed: { tone: "danger", text: "Failed", word: "failed" },
  not_downloaded: { tone: "danger", text: "Not downloaded", word: "not downloaded" },
  idle: { tone: "plain", text: "Idle", word: "idle" },
  pending: { tone: "accent", text: "Pending", word: "pending" },
};

function isBlank(value: unknown): boolean {
  return value === undefined || value === null || value === "";
}

/** Saved order: default first, then the rest in list order; id first in every entry, blank keys dropped. */
function cleanEntries(entries: ServedEntry[], defaultModel: string): ServedEntry[] {
  const cleaned = entries.map((entry) => {
    const next: ServedEntry = { id: entry.id };
    for (const key of Object.keys(entry).sort()) {
      if (key === "id" || isBlank(entry[key])) continue;
      next[key] = entry[key];
    }
    return next;
  });
  const first = cleaned.filter((entry) => entry.id === defaultModel);
  return [...first, ...cleaned.filter((entry) => entry.id !== defaultModel)];
}

function draftKey(entries: ServedEntry[], defaultModel: string): string {
  return JSON.stringify({ entries: cleanEntries(entries, defaultModel), defaultModel });
}

function overrideKeys(entry: ServedEntry | undefined): string[] {
  if (!entry) return [];
  return Object.keys(entry).filter((key) => key !== "id" && !isBlank(entry[key]));
}

function sameOverrides(a: ServedEntry | undefined, b: ServedEntry | undefined): boolean {
  return JSON.stringify(cleanEntries(a ? [a] : [], "")) === JSON.stringify(cleanEntries(b ? [b] : [], ""));
}

function fieldOptions(field: ServedField, entry: ServedEntry): ServedFieldOption[] {
  if (!field.options) return [];
  return typeof field.options === "function" ? field.options(entry) : field.options;
}

function valueText(field: ServedField, value: ServedValue | null | undefined, entry: ServedEntry): string {
  if (isBlank(value)) return "";
  if (field.kind === "bool") return value ? "On" : "Off";
  if (field.kind === "select") {
    const option = fieldOptions(field, entry).find((item) => item.value === String(value));
    if (option) return option.label;
  }
  return String(value);
}

function globalText(field: ServedField, entry: ServedEntry): string {
  const text = valueText(field, field.globalValue, entry);
  return text ? `Global (${text})` : "Global";
}

export function formatGb(gb: number | null | undefined, estimate = false): string {
  if (gb === null || gb === undefined || !Number.isFinite(gb)) return "—";
  if (estimate) return `~${gb.toFixed(1)} GB`;
  return `${gb >= 10 ? gb.toFixed(1) : gb.toFixed(2)} GB`;
}

export function formatVram(mb: number | null | undefined): string {
  if (mb === null || mb === undefined || !Number.isFinite(mb)) return "—";
  if (mb < 1024) return `${Math.round(mb)} MB`;
  return `${(mb / 1024).toFixed(1)} GB`;
}

function clip(text: string, max = 160): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

function stateTitle(state: ServingState | "pending", device: string, error: string | null | undefined): string {
  switch (state) {
    case "ready": return device ? `In memory on ${device}` : "In memory";
    case "loading": return device ? `Loading on ${device}` : "Loading";
    case "reloading": return "Reloading with changed settings; the old copy serves until then";
    case "failed": return error || "Load failed";
    case "not_downloaded": return "Loaded is set but the files are missing; download it";
    case "idle": return "Not in memory; loads on its next request";
    default: return "Not applied yet: Save and apply";
  }
}

// ---------- header helpers (section 2.4) ----------
/** Header state badge from the served states (section 2.4). */
export function servedStateBadge(
  states: ServedModelState[] | null,
  extraLoading?: boolean,
): { tone: "ok" | "warn" | "danger" | "plain"; label: string; title?: string } {
  if (!states) return { tone: "plain", label: "Connecting" };
  const failed = states.filter((item) => item.state === "failed" || item.state === "not_downloaded");
  if (failed.length > 0) {
    const first = failed[0];
    return { tone: "danger", label: "Error", title: first.error || (first.state === "not_downloaded" ? `${first.id}: files missing` : `${first.id}: load failed`) };
  }
  const ready = states.filter((item) => item.state === "ready").length;
  const loading = states.some((item) => item.state === "loading" || item.state === "reloading");
  if (loading || extraLoading) {
    return { tone: "warn", label: states.length > 0 ? `Loading ${ready}/${states.length}` : "Loading" };
  }
  if (states.length > 0 && ready === states.length) return { tone: "ok", label: "Ready" };
  return { tone: "plain", label: "Idle", title: "No model in memory; the next request loads it" };
}

/** Header Models chip text (section 2.4). */
export function servedModelsChip(
  saved: ServedSaved | null,
  catalog: ServedCatalogModel[],
  states: ServedModelState[],
): { text: string; title: string } | null {
  if (!saved || saved.entries.length === 0) return null;
  const labelOf = (id: string) => catalog.find((model) => model.id === id)?.label ?? id;
  const ordered = cleanEntries(saved.entries, saved.defaultModel);
  const defaultId = ordered.some((entry) => entry.id === saved.defaultModel) ? saved.defaultModel : ordered[0].id;
  const more = ordered.length - 1;
  const title = ordered
    .map((entry) => {
      const state = states.find((item) => item.id === entry.id);
      return `${labelOf(entry.id)}: ${STATE_VIEW[state ? state.state : "pending"].word}`;
    })
    .join(" · ");
  return { text: more > 0 ? `${labelOf(defaultId)} +${more}` : labelOf(defaultId), title };
}

// ---------- component ----------
type Draft = { entries: ServedEntry[]; defaultModel: string };

export function ServedModelsPanel(props: ServedModelsPanelProps) {
  const {
    title = "Models",
    intro,
    idPrefix = "served",
    catalog,
    saved,
    states,
    fields,
    deviceLabel,
    busy,
    locked = false,
    actionBusy = null,
    onApply,
    onDownload,
    onDelete,
    onRefresh,
    refreshing = false,
    onDirtyChange,
  } = props;

  // Compare by content: some repos hand over a fresh object every poll.
  const savedKey = draftKey(saved.entries, saved.defaultModel);
  const savedDraft = useMemo<Draft>(() => JSON.parse(savedKey) as Draft, [savedKey]);
  const [draft, setDraft] = useState<Draft>(savedDraft);
  const [base, setBase] = useState<string>(savedKey);
  const [editing, setEditing] = useState<string | null>(null);
  const adoptNext = useRef<boolean>(false);

  // A new server value replaces the draft only while the draft has no unsaved edits (or right after our own save).
  useEffect(() => {
    if (savedKey === base) return;
    setDraft((current) => (adoptNext.current || draftKey(current.entries, current.defaultModel) === base ? savedDraft : current));
    adoptNext.current = false;
    setBase(savedKey);
  }, [savedKey, base, savedDraft]);

  const currentKey = draftKey(draft.entries, draft.defaultModel);
  const dirty = currentKey !== savedKey;

  const dirtyCallback = useRef<typeof onDirtyChange>(onDirtyChange);
  dirtyCallback.current = onDirtyChange;
  useEffect(() => {
    dirtyCallback.current?.(dirty);
  }, [dirty]);
  useEffect(() => () => dirtyCallback.current?.(false), []);

  const frozen = busy || locked;
  const savedById = new Map(savedDraft.entries.map((entry) => [entry.id, entry]));
  const draftById = new Map(draft.entries.map((entry) => [entry.id, entry]));
  const stateById = new Map(states.map((item) => [item.id, item]));
  const catalogById = new Map(catalog.map((model) => [model.id, model]));
  const labelOf = (id: string) => catalogById.get(id)?.label ?? id;
  const deviceField = fields.find((field) => field.role === "device");
  const precisionField = fields.find((field) => field.role === "precision");

  // Row order by saved state, so rows never jump while editing.
  const rows = useMemo(() => {
    const known = new Map(catalog.map((model) => [model.id, model]));
    const savedRows: ServedCatalogModel[] = savedDraft.entries.map(
      (entry) =>
        known.get(entry.id) ?? { id: entry.id, label: entry.id, sizeGb: null, sizeIsEstimate: false, download: "ready", canDelete: false },
    );
    const rest = catalog.filter((model) => !savedDraft.entries.some((entry) => entry.id === model.id));
    const extra = draft.entries
      .filter((entry) => !known.has(entry.id) && !savedDraft.entries.some((item) => item.id === entry.id))
      .map((entry): ServedCatalogModel => ({ id: entry.id, label: entry.id, sizeGb: null, sizeIsEstimate: false, download: "ready", canDelete: false }));
    return [
      ...savedRows,
      ...rest.filter((model) => model.download === "ready"),
      ...extra,
      ...rest.filter((model) => model.download !== "ready"),
    ];
  }, [catalog, savedDraft, draft.entries]);

  function describeDevice(id: string): string {
    if (deviceLabel) return deviceLabel(id);
    const option = deviceField ? fieldOptions(deviceField, { id: "" }).find((item) => item.value === id) : undefined;
    return option ? option.label : id;
  }

  function configured(field: ServedField | undefined, entry: ServedEntry): ServedValue | null {
    if (!field) return null;
    const value = entry[field.key];
    return isBlank(value) ? field.globalValue : value;
  }

  function toggleLoaded(id: string, loaded: boolean) {
    setDraft((current) => {
      const entries = loaded
        ? [...current.entries, savedById.get(id) ? { ...(savedById.get(id) as ServedEntry) } : { id }]
        : current.entries.filter((entry) => entry.id !== id);
      const defaultModel = entries.some((entry) => entry.id === current.defaultModel) ? current.defaultModel : entries[0]?.id ?? "";
      return { entries, defaultModel };
    });
    if (!loaded && editing === id) setEditing(null);
  }

  function setOverride(id: string, key: string, value: ServedValue | null) {
    setDraft((current) => ({
      ...current,
      entries: current.entries.map((entry) => {
        if (entry.id !== id) return entry;
        const next: ServedEntry = { ...entry };
        if (value === null || value === "") delete next[key];
        else next[key] = value;
        return next;
      }),
    }));
  }

  function resetOverrides(id: string) {
    setDraft((current) => ({ ...current, entries: current.entries.map((entry) => (entry.id === id ? { id } : entry)) }));
  }

  function confirmDelete(model: ServedCatalogModel) {
    if (!onDelete) return;
    if (window.confirm(`Delete the downloaded files of "${model.label}"?\n\nIt must be downloaded again before it can be loaded.`)) {
      onDelete(model.id);
    }
  }

  async function apply() {
    const entries = cleanEntries(draft.entries, draft.defaultModel);
    adoptNext.current = true;
    try {
      await onApply(entries, draft.defaultModel);
    } catch (error) {
      adoptNext.current = false;
      throw error;
    }
  }

  // Apply bar text
  const validation =
    draft.entries.length === 0
      ? "Load at least one model."
      : !draft.entries.some((entry) => entry.id === draft.defaultModel)
        ? "The default must be a loaded model."
        : null;
  const changes: string[] = [];
  for (const entry of draft.entries) if (!savedById.has(entry.id)) changes.push(`load ${labelOf(entry.id)}`);
  for (const entry of savedDraft.entries) if (!draftById.has(entry.id)) changes.push(`unload ${labelOf(entry.id)}`);
  for (const entry of draft.entries) {
    const before = savedById.get(entry.id);
    if (before && !sameOverrides(before, entry)) changes.push(`overrides of ${labelOf(entry.id)}`);
  }
  if (draft.defaultModel !== savedDraft.defaultModel && draft.defaultModel) changes.push(`default → ${labelOf(draft.defaultModel)}`);
  const statusText = dirty
    ? `Unsaved: ${changes.length > 0 ? changes.join(" · ") : "order"}`
    : `Saved · ${savedDraft.entries.length} loaded · default ${savedDraft.defaultModel ? labelOf(savedDraft.defaultModel) : "—"}`;

  const titleId = `${idPrefix}-title`;

  function renderField(field: ServedField, entry: ServedEntry, model: ServedCatalogModel) {
    const inputId = `${idPrefix}-${model.id.replace(/[^A-Za-z0-9_-]/g, "_")}-${field.key}`;
    const raw = entry[field.key];
    const set = !isBlank(raw);
    const disabled = frozen;
    let control: ReactNode;
    let extraHint: string | null = null;
    if (field.kind === "select") {
      const options = fieldOptions(field, entry);
      control = (
        <select id={inputId} value={set ? String(raw) : ""} disabled={disabled} onChange={(event) => setOverride(entry.id, field.key, event.target.value)}>
          <option value="">{globalText(field, entry)}</option>
          {options.map((option) => (
            <option key={option.value} value={option.value} disabled={option.disabled}>
              {option.note ? `${option.label} (${option.note})` : option.label}
            </option>
          ))}
        </select>
      );
      if (field.role === "precision") {
        const effective = String(configured(field, entry) ?? "");
        const option = options.find((item) => item.value === effective);
        if (option?.disabled) extraHint = option.hint ?? (/bf(loat)?16/i.test(effective) ? "This GPU has no bf16: the model loads in float16." : null);
      }
    } else if (field.kind === "bool") {
      control = (
        <select
          id={inputId}
          value={set ? (raw ? "on" : "off") : ""}
          disabled={disabled}
          onChange={(event) => setOverride(entry.id, field.key, event.target.value === "" ? null : event.target.value === "on")}
        >
          <option value="">{globalText(field, entry)}</option>
          <option value="on">On</option>
          <option value="off">Off</option>
        </select>
      );
    } else if (field.kind === "int" || field.kind === "float") {
      control = (
        <input
          id={inputId}
          type="number"
          inputMode={field.kind === "int" ? "numeric" : "decimal"}
          min={field.min}
          max={field.max}
          step={field.step ?? (field.kind === "int" ? 1 : "any")}
          placeholder={globalText(field, entry)}
          value={set ? String(raw) : ""}
          disabled={disabled}
          onChange={(event) => {
            const text = event.target.value.trim();
            if (text === "") return setOverride(entry.id, field.key, null);
            let value = Number(text);
            if (!Number.isFinite(value)) return;
            if (field.kind === "int") value = Math.trunc(value);
            if (field.min !== undefined) value = Math.max(field.min, value);
            if (field.max !== undefined) value = Math.min(field.max, value);
            setOverride(entry.id, field.key, value);
          }}
        />
      );
    } else {
      control = (
        <input
          id={inputId}
          type="text"
          placeholder={globalText(field, entry)}
          value={set ? String(raw) : ""}
          disabled={disabled}
          onChange={(event) => setOverride(entry.id, field.key, event.target.value)}
        />
      );
    }
    return (
      <div className="field sm-field" key={field.key}>
        <label htmlFor={inputId} className={set ? "sm-field-label field-dirty" : "sm-field-label"}>
          {field.label}
        </label>
        {control}
        {field.hint ? <span className="hint">{field.hint}</span> : null}
        {extraHint ? <span className="hint sm-field-warn">{extraHint}</span> : null}
      </div>
    );
  }

  function renderEditor(model: ServedCatalogModel, entry: ServedEntry) {
    const visible = fields.filter((field) => !field.appliesTo || field.appliesTo(model.id));
    const headId = `${idPrefix}-editor-${model.id.replace(/[^A-Za-z0-9_-]/g, "_")}`;
    return (
      <tr className="sm-editor-row" key={`${model.id}::editor`}>
        <td colSpan={9}>
          <section className="sm-editor" aria-labelledby={headId}>
            <div className="sm-editor-head">
              <div className="sm-editor-titles">
                <h3 id={headId}>Overrides for {model.label}</h3>
                <p className="hint">Blank = the global value from Settings. Saving reloads only this model.</p>
              </div>
              <button
                type="button"
                className="ghost-button small-button"
                disabled={frozen || overrideKeys(entry).length === 0}
                onClick={() => resetOverrides(model.id)}
              >
                Reset overrides
              </button>
            </div>
            {visible.length === 0 ? <p className="hint">No overrides apply to this model.</p> : null}
            {GROUPS.map((group) => {
              const inGroup = visible.filter((field) => field.group === group);
              if (inGroup.length === 0) return null;
              return (
                <div className="sm-field-group" key={group}>
                  <p className="card-label">{group}</p>
                  <div className="sm-field-grid">{inGroup.map((field) => renderField(field, entry, model))}</div>
                </div>
              );
            })}
          </section>
        </td>
      </tr>
    );
  }

  function renderSize(model: ServedCatalogModel) {
    let status: ReactNode = null;
    if (model.download === "missing") status = <span className="badge plain">Not downloaded</span>;
    else if (model.download === "partial") status = <span className="badge warn">Partial</span>;
    else if (model.download === "error") {
      status = (
        <>
          <span className="badge danger">Download failed</span>
          {model.downloadError ? (
            <span className="field-error" title={model.downloadError}>
              {clip(model.downloadError)}
            </span>
          ) : null}
        </>
      );
    } else if (model.download === "downloading") {
      const pct = model.downloadProgress;
      const known = pct !== null && pct !== undefined && Number.isFinite(pct);
      status = (
        <>
          <span className="badge info">{known ? `Downloading ${Math.round(pct as number)}%` : "Downloading"}</span>
          {known ? (
            <span className="bar sm-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct as number)}>
              <span className="seg-service" style={{ width: `${Math.max(0, Math.min(100, pct as number))}%` }} />
            </span>
          ) : null}
          {model.downloadedGb !== null && model.downloadedGb !== undefined && model.totalGb ? (
            <span className="hint">
              {model.downloadedGb.toFixed(1)} / {model.totalGb.toFixed(1)} GB
            </span>
          ) : null}
        </>
      );
    }
    return (
      <td className="num sm-c-size" data-label="Size" title={model.cachePath ?? undefined}>
        <div className="sm-cell-stack">
          <span>{formatGb(model.sizeGb, model.sizeIsEstimate)}</span>
          {status}
        </div>
      </td>
    );
  }

  function renderRow(model: ServedCatalogModel) {
    const entry = draftById.get(model.id);
    const loaded = entry !== undefined;
    const savedEntry = savedById.get(model.id);
    const savedLoaded = savedEntry !== undefined;
    const isSavedDefault = savedLoaded && savedDraft.defaultModel === model.id;
    const state = stateById.get(model.id);
    const pending = loaded && (!savedLoaded || !sameOverrides(savedEntry, entry) || !state);
    const serving: ServingState | "pending" | null = !loaded ? null : pending ? "pending" : state ? state.state : "pending";
    const downloaded = model.download === "ready";
    const lastLoaded = loaded && draft.entries.length === 1;
    const checkDisabled = frozen || (!loaded && !downloaded) || lastLoaded;
    const checkTitle = !loaded && !downloaded ? "Download the model first" : lastLoaded ? "At least one model stays loaded" : undefined;
    const inMemory = !pending && state && (state.state === "ready" || state.state === "loading" || state.state === "reloading");

    // Device column
    let device: ReactNode = <span className="dim">—</span>;
    if (loaded) {
      if (inMemory && state?.device) device = describeDevice(state.device);
      else {
        const value = entry ? configured(deviceField, entry) : null;
        if (!isBlank(value)) device = <span className="dim">{describeDevice(String(value))}</span>;
      }
    }
    // Precision column
    let precision: ReactNode = <span className="dim">—</span>;
    if (loaded) {
      if (inMemory && state?.precision) {
        const requested = state.requestedPrecision;
        precision =
          requested && requested !== state.precision ? (
            <span title={state.precisionNote ?? undefined}>
              {requested} → {state.precision}
            </span>
          ) : (
            <span title={state.precisionNote ?? undefined}>{state.precision}</span>
          );
      } else {
        const value = entry ? configured(precisionField, entry) : null;
        if (!isBlank(value)) precision = <span className="dim">{String(value)}</span>;
      }
    }
    const vram = loaded && inMemory ? formatVram(state?.vramMb) : "—";

    const overrides = overrideKeys(entry).length;
    const open = editing === model.id && loaded && fields.length > 0;
    const downloadRunning = model.download === "downloading" || (actionBusy?.id === model.id && actionBusy.kind === "download");
    const deleteRunning = actionBusy?.id === model.id && actionBusy.kind === "delete";
    const rowClass = ["sm-row", isSavedDefault ? "sm-row-default" : "", loaded ? "" : "sm-row-off", pending ? "sm-row-pending" : ""]
      .filter(Boolean)
      .join(" ");

    const cells = (
      <tr key={model.id} className={rowClass} aria-current={isSavedDefault ? "true" : undefined}>
        <td className="sm-c-check sm-c-loaded" data-label="Loaded">
          <label className="sm-check" title={checkTitle}>
            <input
              type="checkbox"
              aria-label={`Load ${model.label}`}
              checked={loaded}
              disabled={checkDisabled}
              onChange={(event) => toggleLoaded(model.id, event.target.checked)}
            />
          </label>
        </td>
        <td className="sm-c-check sm-c-default" data-label="Default">
          <label className="sm-check">
            <input
              type="radio"
              name={`${idPrefix}-default`}
              aria-label={`Default: ${model.label}`}
              checked={loaded && draft.defaultModel === model.id}
              disabled={!loaded || frozen}
              onChange={() => setDraft((current) => ({ ...current, defaultModel: model.id }))}
            />
          </label>
        </td>
        <td className="sm-c-model" data-label="Model">
          <div className="sm-model">
            <strong className="sm-model-label">{model.label}</strong>
            {model.label !== model.id ? <span className="mono dim">{model.id}</span> : null}
            {model.sub ? <span className="hint">{model.sub}</span> : null}
          </div>
        </td>
        {renderSize(model)}
        <td className="sm-c-status" data-label="Status">
          {serving ? (
            <div className="sm-cell-stack">
              <span
                className={`badge ${STATE_VIEW[serving].tone}`}
                title={stateTitle(serving, state?.device ? describeDevice(state.device) : "", state?.error)}
              >
                {STATE_VIEW[serving].text}
              </span>
              {state?.error && !pending ? (
                <span className="field-error" title={state.error}>
                  {clip(state.error)}
                </span>
              ) : null}
            </div>
          ) : (
            <span className="dim">—</span>
          )}
        </td>
        <td className="sm-c-device" data-label="Device">{device}</td>
        <td className="sm-c-precision" data-label="Precision">{precision}</td>
        <td className="num sm-c-vram" data-label="VRAM">{vram}</td>
        <td className="actions sm-c-actions" data-label="Actions">
          {loaded && fields.length > 0 ? (
            <button
              type="button"
              className="secondary-button small-button"
              aria-expanded={open}
              disabled={locked}
              onClick={() => setEditing(open ? null : model.id)}
            >
              {overrides > 0 ? `Overrides (${overrides})` : "Overrides"}
            </button>
          ) : null}
          {onDownload && !downloaded ? (
            <button
              type="button"
              className="secondary-button small-button"
              disabled={frozen || downloadRunning || deleteRunning}
              aria-busy={downloadRunning || undefined}
              onClick={() => onDownload(model.id)}
            >
              {downloadRunning ? "Downloading…" : model.download === "partial" || model.download === "error" ? "Download again" : "Download"}
            </button>
          ) : null}
          {onDelete && model.canDelete ? (
            <button
              type="button"
              className="danger-button small-button"
              disabled={frozen || savedLoaded || deleteRunning || downloadRunning}
              aria-busy={deleteRunning || undefined}
              title={savedLoaded ? "Untick Loaded and save first" : undefined}
              onClick={() => confirmDelete(model)}
            >
              {deleteRunning ? "Deleting…" : "Delete"}
            </button>
          ) : null}
        </td>
      </tr>
    );
    return open && entry ? [cells, renderEditor(model, entry)] : [cells];
  }

  return (
    <section className="panel sm-panel" aria-labelledby={titleId}>
      <div className="panel-head">
        <h2 id={titleId}>{title}</h2>
        {onRefresh ? (
          <div className="button-row panel-actions">
            <button type="button" className="secondary-button small-button" disabled={refreshing} aria-busy={refreshing || undefined} onClick={onRefresh}>
              {refreshing ? "Refreshing…" : "Refresh"}
            </button>
          </div>
        ) : null}
        {intro ? <div className="hint sm-intro">{intro}</div> : null}
      </div>
      <div className="table-wrap sm-table-wrap">
        <table className="sm-table">
          <thead>
            <tr>
              <th className="sm-c-check">Loaded</th>
              <th className="sm-c-check">Default</th>
              <th>Model</th>
              <th className="num">Size</th>
              <th>Status</th>
              <th>Device</th>
              <th>Precision</th>
              <th className="num">VRAM</th>
              <th className="actions">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td className="empty" colSpan={9}>
                  No models in the catalog.
                </td>
              </tr>
            ) : (
              rows.map((model) => renderRow(model))
            )}
          </tbody>
        </table>
      </div>
      <div className={dirty ? "sm-applybar is-dirty" : "sm-applybar"}>
        <p className={validation ? "field-error sm-applybar-text" : "sm-applybar-text"} role="status" aria-live="polite">
          {validation ?? statusText}
        </p>
        <div className="button-row sm-applybar-actions">
          <button type="button" className="secondary-button" disabled={!dirty || busy} onClick={() => setDraft(savedDraft)}>
            Discard
          </button>
          <button
            type="button"
            className="primary-button"
            disabled={!dirty || busy || locked || validation !== null}
            aria-busy={busy || undefined}
            onClick={() => void apply().catch(() => undefined)}
          >
            {busy ? "Applying…" : "Save and apply"}
          </button>
        </div>
      </div>
    </section>
  );
}
