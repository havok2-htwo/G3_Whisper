// G3 shared admin chrome (G3 admin UI standard, schema 2, section 2): header block, status chips, tab bar, hash
// routing and the login frame. Copy verbatim to frontend/src/AdminChrome.tsx in G3_EMBED, G3_RERANK, G3_WHISPER and
// G3_OmniVoice. Do not edit per repo. The tab panels stay repo code:
//   <main role="tabpanel" id={`panel-${id}`} aria-labelledby={`tab-${id}`} className="tab-panel">
// Styles come from g3-base.css only. Imports only from react and ./PerfPanel; React 18 and 19 types; ES2020.
import { useCallback, useEffect, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import type { PerfSnapshot } from "./PerfPanel";

export type ChromeTab = { id: string; label: string; dirty?: boolean };
export type Tone = "ok" | "warn" | "danger" | "info" | "accent" | "plain";
export type StateBadge = { tone: Tone; label: string; title?: string };

function readHash(): string {
  return window.location.hash.replace(/^#\/?/, "");
}

function focusTab(id: string) {
  window.requestAnimationFrame(() => {
    const element = document.getElementById(`tab-${id}`);
    if (element) element.focus();
  });
}

/** Selected tab from location.hash; select(id) writes the hash. Unknown ids fall back to tabs[0]. */
export function useHashTab(tabIds: readonly string[]): [string, (id: string, focus?: boolean) => void] {
  const [hash, setHash] = useState<string>(() => readHash());
  useEffect(() => {
    const onHash = () => setHash(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const active = tabIds.indexOf(hash) >= 0 ? hash : tabIds[0] ?? "";
  const select = useCallback((id: string, focus?: boolean) => {
    setHash(id);
    // A new history entry, so back/forward walk through the tabs.
    if (readHash() !== id) window.location.hash = id;
    if (focus) focusTab(id);
  }, []);
  return [active, select];
}

/** GPU chip text from the shared perf feed: the cards this service uses, "CPU" without one, "—" before a sample. */
export function gpuChipText(snapshot: PerfSnapshot | null): { text: string; title: string } {
  if (!snapshot) return { text: "—", title: "No GPU sample yet" };
  const used = snapshot.gpus.filter((gpu) => gpu.used_by_service);
  if (used.length === 0) return { text: "CPU", title: "This service uses no GPU" };
  const text = used
    .map((gpu) => {
      const name = gpu.name.replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
      return gpu.nvml_index !== null && gpu.nvml_index !== undefined ? `GPU ${gpu.nvml_index} · ${name}` : name;
    })
    .join(", ");
  return { text, title: text };
}

/** One header chip: label + value; the tooltip sits on the whole chip. */
function Chip(props: { label: string; title?: string; children: ReactNode }) {
  return (
    <span className="chip" title={props.title}>
      <span className="card-label">{props.label}</span>
      <span className="value">{props.children}</span>
    </span>
  );
}

export function AdminHeader(props: {
  service: string; // "G3 Embed"
  state: StateBadge;
  models: { text: string; title?: string } | null;
  gpu: { text: string; title?: string };
  apiKeyCount: number | null; // null = not loaded yet
  version?: string | null;
  onLogout: () => void;
  docsHref?: string; // default "/docs"
}) {
  const { service, state, models, gpu, apiKeyCount, version, onLogout, docsHref = "/docs" } = props;
  return (
    <header className="app-header">
      <div className="titles">
        <p className="eyebrow">G3 GPU service · Admin</p>
        <h1>{service}</h1>
        <div className="status-strip">
          <span className={`badge ${state.tone}`} title={state.title}>
            {state.label}
          </span>
          <Chip label="Models" title={models ? models.title : undefined}>
            {models ? models.text : "—"}
          </Chip>
          <Chip label="GPU" title={gpu.title ?? gpu.text}>
            {gpu.text}
          </Chip>
          <a className="chip" href="#api-keys" title="Manage API keys">
            <span className="card-label">API</span>
            {apiKeyCount === null ? (
              <span className="value">—</span>
            ) : (
              <span className={`badge ${apiKeyCount > 0 ? "ok" : "warn"}`}>{apiKeyCount > 0 ? "Protected" : "Open"}</span>
            )}
          </a>
          {version ? <Chip label="Version">{version.startsWith("v") ? version : `v${version}`}</Chip> : null}
        </div>
      </div>
      <div className="actions">
        <a className="button-link ghost" href={docsHref} target="_blank" rel="noreferrer">
          API docs
        </a>
        <button type="button" className="ghost-button" onClick={onLogout}>
          Log out
        </button>
      </div>
    </header>
  );
}

export function TabBar(props: {
  tabs: ChromeTab[]; // already filtered (OmniVoice hides fine-tuning tabs)
  active: string;
  onSelect: (id: string, focus?: boolean) => void;
}) {
  const { tabs, active, onSelect } = props;

  // On phones the tab bar scrolls sideways: keep the selected tab in view.
  useEffect(() => {
    const element = document.getElementById(`tab-${active}`);
    if (element && typeof element.scrollIntoView === "function") element.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active]);

  function onKeyDown(event: ReactKeyboardEvent<HTMLButtonElement>) {
    const index = tabs.findIndex((tab) => tab.id === active);
    let next: number;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = tabs.length - 1;
    else return;
    event.preventDefault();
    onSelect(tabs[next].id, true);
  }

  return (
    <nav className="tab-bar" role="tablist" aria-label="Sections">
      {tabs.map((tab) => {
        const selected = tab.id === active;
        return (
          <button
            key={tab.id}
            id={`tab-${tab.id}`}
            type="button"
            role="tab"
            className="tab-button"
            aria-selected={selected}
            aria-controls={`panel-${tab.id}`}
            tabIndex={selected ? 0 : -1}
            onClick={() => onSelect(tab.id)}
            onKeyDown={onKeyDown}
          >
            {tab.label}
            {tab.dirty ? <span className="tab-dot" aria-label="unsaved changes" /> : null}
          </button>
        );
      })}
    </nav>
  );
}

/** Login, first setup, forced password change and the boot states: eyebrow + h1 in one centred panel. */
export function AuthFrame(props: { service: string; title: string; children: ReactNode; titleId?: string }) {
  const { service, title, children, titleId = "auth-title" } = props;
  return (
    <div className="auth-frame">
      <main className="panel auth-panel" aria-labelledby={titleId} data-service={service}>
        <p className="eyebrow">G3 GPU service · Admin</p>
        <h1 id={titleId}>{title}</h1>
        {children}
      </main>
    </div>
  );
}
