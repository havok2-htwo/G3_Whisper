// G3 shared "HTTPS access" panel for GET /v1/tls (backend/g3_tls.py, schema 1). Copy verbatim to
// frontend/src/TlsPanel.tsx in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice. Do not edit per repo.
// Mount <TlsPanel /> on the Settings tab right above <PortsPanel />, only while that tab is shown: it reads /v1/tls itself (no key needed).
// Styles come from g3-base.css only. Imports only from react, ./Toasts and ./usePolling; React 18 and 19 types.
import { useState } from "react";
import { CopyButton } from "./Toasts";
import { useVisiblePolling } from "./usePolling";

const POLL_MS = 15_000;
const TIMEOUT_MS = 8_000;
const EXPIRY_WARNING_DAYS = 60; // as in g3_tls.py
const DAY_MS = 86_400_000;

type TlsInfo = {
  enabled: boolean;
  port: number | null;
  caSha256: string | null; // 64 lower-case hex digits
  notAfter: string | null; // ISO 8601 UTC
  created: string | null; // ISO 8601 UTC; null: an own certificate, or a server that does not report it
  names: string[];
  error: string | null;
};

// One sentence per code of g3_tls.py: what is wrong and what to do.
const ERROR_TEXT: Record<string, string> = {
  config_error: "A G3_TLS_* setting is not valid, for example a mistyped port, name or on/off value. Correct it and restart the service.",
  certificate_error:
    "The certificate files are missing, damaged, unreadable or do not belong together. Nothing was replaced. Restore the files; HTTPS then opens by itself within about 30 seconds. A new certificate is only made after a restart.",
  certificate_expired:
    "The certificate has expired, or the clock of this machine is wrong. Clients refuse it. It is not renewed automatically (README, HTTPS access).",
  cryptography_missing: "The Python package \"cryptography\" is not installed. Install the service's requirements and restart it.",
  port_unavailable: "The HTTPS port cannot be opened, usually because another program uses it. Free the port; HTTPS then opens by itself within about 30 seconds. Or choose another port in the panel Ports below.",
  not_ready: "The certificate is still being prepared. HTTPS opens by itself when that is done; if it does not, check that the certificate directory is reachable.",
  listener_stopped: "The HTTPS server stopped while the service is running. It is started again by itself within about 30 seconds; if this stays, look into the service log.",
  no_lifespan: "HTTPS could not be tied to the start of the service. This is a fault of the program, not of your settings.",
  internal_error: "HTTPS failed for an unexpected reason. It is tried again by itself about every 30 seconds; if this stays, look into the service log.",
};

function parseTls(body: unknown): TlsInfo {
  const raw = (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
  if (typeof raw.enabled !== "boolean") throw new Error("the answer of GET /v1/tls is not understood");
  const text = (value: unknown) => (typeof value === "string" && value ? value : null);
  const sha = text(raw.ca_sha256);
  return {
    enabled: raw.enabled,
    port: typeof raw.port === "number" ? raw.port : null,
    caSha256: sha && /^[0-9a-f]{64}$/.test(sha) ? sha : null,
    notAfter: text(raw.not_after),
    created: text(raw.created),
    names: Array.isArray(raw.names) ? raw.names.filter((name): name is string => typeof name === "string") : [],
    error: text(raw.error),
  };
}

/** GET /v1/tls of this server; null when it (or a gateway in front of it) does not know the route. */
async function readTls(signal: AbortSignal): Promise<TlsInfo | null> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal.addEventListener("abort", abort);
  const timer = window.setTimeout(abort, TIMEOUT_MS);
  try {
    const response = await fetch("/v1/tls", { cache: "no-store", signal: controller.signal });
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    // A server without the route may answer with its start page instead of 404.
    if (!(response.headers.get("content-type") ?? "").includes("json")) return null;
    return parseTls(await response.json());
  } catch (error) {
    if (controller.signal.aborted && !signal.aborted) throw new Error("no answer in time");
    throw error;
  } finally {
    window.clearTimeout(timer);
    signal.removeEventListener("abort", abort);
  }
}

function fmtDate(iso: string | null): string {
  const date = iso ? new Date(iso) : null;
  if (!date || Number.isNaN(date.getTime())) return "—";
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

/** Groups of four. The gaps are padding, not characters: marking the text by hand copies the plain 64 digits too. */
function Fingerprint({ value }: { value: string }) {
  const groups = value.match(/.{1,4}/g) ?? [];
  return (
    <code className="mono" style={{ overflowWrap: "anywhere", color: "var(--text-strong)" }}>
      {groups.map((group, index) => (
        <span key={index} style={{ paddingRight: index < groups.length - 1 ? "0.6em" : 0 }}>{group}<wbr /></span>
      ))}
    </code>
  );
}

function Expiry({ notAfter }: { notAfter: string | null }) {
  const end = notAfter ? new Date(notAfter).getTime() : NaN;
  if (Number.isNaN(end)) return null;
  const days = Math.floor((end - Date.now()) / DAY_MS);
  if (days < 0) return <span className="badge danger">Expired</span>;
  if (days < EXPIRY_WARNING_DAYS) return <span className="badge warn">{days === 1 ? "1 day left" : `${days} days left`}</span>;
  return <span className="card-sub">Not renewed automatically</span>;
}

export function TlsPanel() {
  // undefined: not asked yet; null: this address has no GET /v1/tls
  const [info, setInfo] = useState<TlsInfo | null | undefined>(undefined);
  const [loadError, setLoadError] = useState<string | null>(null);

  useVisiblePolling(async (signal) => {
    try {
      const next = await readTls(signal);
      if (signal.aborted) return;
      setInfo(next);
      setLoadError(null);
    } catch (error) {
      if (!signal.aborted) setLoadError(error instanceof Error && error.message ? error.message : "request failed");
    }
  }, POLL_MS, true);

  let badge = { tone: "plain", label: "Loading" };
  if (loadError) badge = { tone: "warn", label: "Unknown" };
  else if (info === null) badge = { tone: "plain", label: "Not available" };
  else if (info?.enabled) badge = { tone: "ok", label: "On" };
  else if (info?.error) badge = { tone: info.error === "not_ready" ? "warn" : "danger", label: info.error === "not_ready" ? "Starting" : "Error" };
  else if (info) badge = { tone: "plain", label: "Off" };

  return (
    <section className="panel" aria-labelledby="tls-title">
      <div className="panel-head">
        <h2 id="tls-title">HTTPS access</h2>
        <span className={`badge ${badge.tone}`}>{badge.label}</span>
        <p className="hint">An encrypted port next to the HTTP port, with the same API and the same keys. The HTTP port stays open either way.</p>
      </div>

      {loadError ? <div className="banner warn" role="status">Could not read the HTTPS state: {loadError}. Trying again.</div> : null}

      {!loadError && info === undefined ? <div className="state"><span className="spinner" /> Loading…</div> : null}

      {!loadError && info === null ? (
        <p className="dim">This address does not report HTTPS access. Behind a gateway, open the service directly to see it.</p>
      ) : null}

      {!loadError && info && !info.enabled && !info.error ? (
        <p className="dim">HTTPS is switched off. To switch it on, set <code>G3_TLS_ENABLED=1</code> for the service and restart it (README, HTTPS access).</p>
      ) : null}

      {!loadError && info && !info.enabled && info.error ? (
        <div className={`banner ${info.error === "not_ready" ? "warn" : "danger"}`} role="status">
          <div className="grid" style={{ gap: "var(--sp-1)" }}>
            <strong>HTTPS is not available</strong>
            <span>{Object.prototype.hasOwnProperty.call(ERROR_TEXT, info.error) ? ERROR_TEXT[info.error] : "HTTPS failed for a reason this page does not know."}</span>
            <span className="hint">Code <code>{info.error}</code>. The service log has the details in the lines starting with [G3_TLS].</span>
          </div>
        </div>
      ) : null}

      {!loadError && info?.enabled ? (
        <>
          <div className="grid grid-3">
            <div className="card">
              <span className="card-label">Port</span>
              <span className="card-value">{info.port ?? "—"}</span>
            </div>
            <div className="card">
              <span className="card-label">Certificate created</span>
              <strong>{info.created ? fmtDate(info.created) : "—"}</strong>
              <span className="card-sub">{info.created ? "By this service, with a CA of its own" : "Own certificate, not made by this service"}</span>
            </div>
            <div className="card">
              <span className="card-label">Valid until</span>
              <strong>{fmtDate(info.notAfter)}</strong>
              <div><Expiry notAfter={info.notAfter} /></div>
            </div>
          </div>

          <div className="card" style={{ gap: "var(--sp-2)" }}>
            <span className="card-label">CA fingerprint (SHA-256)</span>
            {info.caSha256 ? <Fingerprint value={info.caSha256} /> : <span className="dim">Not reported</span>}
            {info.caSha256 ? <div className="button-row"><CopyButton text={info.caSha256} label="Copy fingerprint" /></div> : null}
            <p className="hint">
              Genesis3 and other clients remember this value for this address. If they ask again, the CA has changed: accept it only if the creation
              date above fits what you did. Compare the value once with the service log, because a page opened over HTTP could be forged on the way.
            </p>
          </div>

          <div className="card">
            <span className="card-label">Names in the certificate</span>
            <span className="mono" style={{ overflowWrap: "anywhere" }}>{info.names.length > 0 ? info.names.join(", ") : "—"}</span>
            <p className="hint">Clients must use one of these IPs or host names.</p>
          </div>
        </>
      ) : null}
    </section>
  );
}
