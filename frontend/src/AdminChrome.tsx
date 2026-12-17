// G3 shared admin chrome (STANDARD.md schema 2, section 2): header block, status chips, tab bar, hash routing and the
// login frame. Meant to be copied verbatim to frontend/src/AdminChrome.tsx in G3_EMBED, G3_RERANK, G3_WHISPER and
// G3_OmniVoice. Do not edit per repo. Imports only from react and the shared PerfPanel; React 18 and 19 types; ES2020.
import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import type { PerfSnapshot } from "./PerfPanel";

export type ChromeTab = { id: string; label: string; dirty?: boolean };
export type Tone = "ok" | "warn" | "danger" | "info" | "accent" | "plain";
export type StateBadge = { tone: Tone; label: string; title?: string };

function hashId(): string {
  return window.location.hash.replace(/^#/, "");
}

/** Selected tab from location.hash; select(id) writes the hash. Unknown ids fall back to tabs[0]. */
export function useHashTab(tabIds: readonly string[]): [string, (id: string, focus?: boolean) => void] {
  const idsKey = tabIds.join("|");
  const resolve = () => {
    const id = hashId();
    return tabIds.indexOf(id) >= 0 ? id : tabIds[0] ?? "";
  };
  const [active, setActive] = useState<string>(resolve);

  useEffect(() => {
    const onHash = () => setActive(resolve());
    onHash();
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idsKey]);

  function select(id: string, focus = false) {
    const next = tabIds.indexOf(id) >= 0 ? id : tabIds[0] ?? "";
    if (hashId() !== next) window.location.hash = next;
    setActive(next);
    if (focus) window.requestAnimationFrame(() => document.getElementById(`tab-${next}`)?.focus());
  }

  return [active, select];
}

/** GPU chip text: every card the service uses as "GPU <nvml_index> · <name>", "CPU" without one, "—" before data. */
export function gpuChipText(snapshot: PerfSnapshot | null): { text: string; title: string } {
  if (!snapshot) return { text: "—", title: "No performance sample yet" };
  const used = snapshot.gpus.filter((gpu) => gpu.used_by_service);
  if (used.length === 0) return { text: "CPU", title: "This service uses no GPU" };
  const names = used.map((gpu) => {
    const name = gpu.name.replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
    return gpu.nvml_index !== null && gpu.nvml_index !== undefined ? `GPU ${gpu.nvml_index} · ${name}` : name;
  });
  const text = names.join(", ");
  return { text, title: text };
}

function Chip(props: { label: string; title?: string; children: ReactNode }) {
  return (
    <span className="chip" title={props.title}>
      <span className="card-label">{props.label}</span>
      <span className="value">{props.children}</span>
    </span>
  );
}

export function AdminHeader(props: {
  service: string;
  state: StateBadge;
  models: { text: string; title?: string } | null;
  gpu: { text: string; title?: string };
  apiKeyCount: number | null;
  version?: string | null;
  onLogout: () => void;
  docsHref?: string;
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
          <Chip label="Models" title={models?.title}>
            {models ? models.text : "—"}
          </Chip>
          <Chip label="GPU" title={gpu.title}>
            {gpu.text}
          </Chip>
          <a className="chip" href="#api-keys" title="Show the API keys">
            <span className="card-label">API</span>
            <span className="value">
              {apiKeyCount === null ? "—" : apiKeyCount > 0 ? <span className="badge ok">Protected</span> : <span className="badge warn">Open</span>}
            </span>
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

export function TabBar(props: { tabs: ChromeTab[]; active: string; onSelect: (id: string, focus?: boolean) => void }) {
  const { tabs, active, onSelect } = props;
  const navRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const button = navRef.current?.querySelector<HTMLElement>(`#tab-${active}`);
    if (button && typeof button.scrollIntoView === "function") button.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active]);

  function onKeyDown(event: ReactKeyboardEvent<HTMLButtonElement>) {
    const index = tabs.findIndex((tab) => tab.id === active);
    let next = -1;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = tabs.length - 1;
    if (next < 0) return;
    event.preventDefault();
    onSelect(tabs[next].id, true);
  }

  return (
    <nav className="tab-bar" role="tablist" aria-label="Sections" ref={navRef}>
      {tabs.map((tab) => (
        <button
          key={tab.id}
          id={`tab-${tab.id}`}
          type="button"
          role="tab"
          className="tab-button"
          aria-selected={active === tab.id}
          aria-controls={`panel-${tab.id}`}
          tabIndex={active === tab.id ? 0 : -1}
          onClick={() => onSelect(tab.id)}
          onKeyDown={onKeyDown}
        >
          {tab.label}
          {tab.dirty ? <span className="tab-dot" aria-label="unsaved changes" /> : null}
        </button>
      ))}
    </nav>
  );
}

/** Login, first setup and forced password change: eyebrow + h1 in one centred panel. */
export function AuthFrame(props: { service: string; title: string; children: ReactNode; titleId?: string }) {
  const { title, children, titleId } = props;
  return (
    <div className="shell login-shell">
      <main className="panel login-panel" aria-labelledby={titleId}>
        <div className="titles">
          <p className="eyebrow">G3 GPU service · Admin</p>
          <h1 id={titleId}>{title}</h1>
        </div>
        {children}
      </main>
    </div>
  );
}
