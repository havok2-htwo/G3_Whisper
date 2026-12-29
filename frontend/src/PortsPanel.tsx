// G3 shared addresses and ports, GET/PUT /api/admin/ports (backend/g3_tls.py, schema 1). Copy verbatim to
// frontend/src/PortsPanel.tsx in G3_EMBED, G3_RERANK, G3_WHISPER and G3_OmniVoice. Do not edit per repo.
// Same places in every G3 service: <AddressesCard /> on the first page right below the status tiles, <PortsPanel /> on the
// Settings tab (#settings) right below <TlsPanel />; mount each only while its tab is shown. `request` is the repo's own admin request (session cookie, errors as Error with the server's sentence):
//   (body, signal) => body ? PUT /api/admin/ports with body as JSON : GET /api/admin/ports
// `onAuthError` returns true when it has dealt with a lost session; leave it out where the request does that itself.
// Styles come from g3-base.css only. Imports only from react, ./Toasts and ./usePolling; React 18 and 19 types.
import { useEffect, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { CopyButton, toast } from "./Toasts";
import { useVisiblePolling } from "./usePolling";

export type PortsState = {
  http: { host: string | null; port: number | null };
  https: {
    enabled: boolean; // can be used now
    port: number | null; // in use or, with an error, the one being tried; null: HTTPS is off
    saved_port: number | null;
    default_port: number | null;
    error: string | null;
  };
};
export type PortsRequest = (body?: { https_port: number | null }, signal?: AbortSignal) => Promise<PortsState>;
type Props = { request: PortsRequest; onAuthError?: (error: unknown) => boolean };

const POLL_MS = 15_000;
const LOCAL = /^(localhost|.+\.localhost|127\..+|::1|169\.254\..+)$/i;
const IPV4 = /^\d+(\.\d+){3}$/;
const OFF_TEXT = <>HTTPS is switched off. To switch it on, set <code>G3_TLS_ENABLED=1</code> for the service and restart it (README, HTTPS access).</>;

type Move = { from: number; to: number; address: string };

let jumpToPorts = false; // "Change port" was clicked: the Settings tab scrolls to the panel
let cutOff: Move | null = null; // this page was opened over the HTTPS port that has just closed: it gets no more answers

type Certificate = { names: string[]; ca: string | null }; // ca: SHA-256 of the CA, the fingerprint other programs ask for
const NO_CERTIFICATE: Certificate = { names: [], ca: null };

/** What GET /v1/tls says of the certificate (no login needed); nothing while HTTPS cannot be used. */
async function readCertificate(signal?: AbortSignal): Promise<Certificate> {
  try {
    const body = (await (await fetch("/v1/tls", { cache: "no-store", signal })).json()) as { names?: unknown; ca_sha256?: unknown };
    return {
      names: Array.isArray(body.names) ? body.names.filter((name): name is string => typeof name === "string") : [],
      ca: typeof body.ca_sha256 === "string" && /^[0-9a-f]{64}$/.test(body.ca_sha256) ? body.ca_sha256 : null,
    };
  } catch {
    return NO_CERTIFICATE;
  }
}

/** The address for other machines: the one of this page if the certificate has it, else the first one of the certificate. */
function serverAddress(names: string[]): string {
  const own = window.location.hostname.replace(/^\[|\]$/g, "");
  const covered = names.some((name) => name === own || (name.startsWith("*.") && own.slice(own.indexOf(".")) === name.slice(1)));
  if (covered && !LOCAL.test(own)) return own;
  const usable = names.filter((name) => !LOCAL.test(name) && !name.startsWith("*"));
  return usable.find((name) => IPV4.test(name)) ?? usable[0] ?? own;
}

const urlOf = (scheme: string, address: string, port: number) =>
  `${scheme}://${address.includes(":") ? `[${address}]` : address}:${port}`;

function usePorts({ request, onAuthError }: Props, enabled = true) {
  const [ports, setPorts] = useState<PortsState | null>(null);
  const [certificate, setCertificate] = useState(NO_CERTIFICATE);
  const [error, setError] = useState<string | null>(null);
  useVisiblePolling(async (signal) => {
    try {
      const [next, nextCertificate] = await Promise.all([request(undefined, signal), readCertificate(signal)]);
      if (signal.aborted) return;
      setPorts(next);
      setCertificate(nextCertificate);
      setError(null);
    } catch (failure) {
      if (signal.aborted || onAuthError?.(failure)) return;
      setError(failure instanceof Error && failure.message ? failure.message : "request failed");
    }
  }, POLL_MS, enabled);
  return { ports, setPorts, address: serverAddress(certificate.names), ca: certificate.ca, error };
}

function MovedNote({ move }: { move: Move }) {
  const url = urlOf("https", move.address, move.to);
  return (
    <div className="banner info" role="status">
      <span>
        New HTTPS address: <strong className="mono">{url}</strong>. Enter it in the programs that used port {move.from}.
        {cutOff ? " This page was opened over the old port, which is closed now." : ""}
      </span>
      <span className="button-row">
        <CopyButton text={url} label="Copy URL" />
        {cutOff ? (
          <a className="button-link small-button" href={`https://${window.location.hostname}:${move.to}${window.location.pathname}${window.location.hash}`}>Open the new address</a>
        ) : null}
      </span>
    </div>
  );
}

function LoadState({ ports, error }: { ports: PortsState | null; error: string | null }) {
  if (error) return <div className="banner warn" role="status">Could not read the ports: {error}. Trying again.</div>;
  return ports ? null : <div className="state"><span className="spinner" /> Loading…</div>;
}

function Value({ text, label, shown = text }: { text: string | null; label: string; shown?: string | null }) {
  if (text === null) return <td>—</td>;
  return (
    <td>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)" }}>
        <span className="mono" style={{ whiteSpace: "nowrap" }} title={shown === text ? undefined : text}>{shown}</span>
        <CopyButton text={text} label={label} />
      </div>
    </td>
  );
}

export function AddressesCard(props: Props) {
  const { ports, address, ca, error } = usePorts(props, cutOff === null);
  const https = ports?.https;
  const httpLocal = LOCAL.test(ports?.http.host ?? ""); // for example behind a proxy: no other machine reaches the HTTP port

  const row = (name: string, note: string, scheme: string, port: number | null, state: ReactNode, fingerprint: string | null = null) => (
    <tr>
      <td><strong>{name}</strong><div className="hint">{note}</div></td>
      <Value text={port === null ? null : address} label="Copy IP" />
      <Value text={port === null ? null : String(port)} label="Copy port" />
      <Value text={port === null ? null : urlOf(scheme, address, port)} label="Copy URL" />
      <Value text={fingerprint} shown={fingerprint && `${fingerprint.slice(0, 8)}…`} label="Copy fingerprint" />
      <td>{state}</td>
    </tr>
  );

  let httpsState = <span className="badge plain">Off</span>;
  if (https?.enabled) httpsState = <span className="badge ok">On</span>;
  else if (https?.error === "not_ready") httpsState = <span className="badge warn">Starting</span>;
  else if (https?.error) httpsState = <span className="badge danger">Error</span>;

  return (
    <section className="panel" aria-labelledby="addresses-title">
      <div className="panel-head">
        <h2 id="addresses-title">Addresses</h2>
        <a className="button-link secondary small-button" href="#settings" onClick={() => { jumpToPorts = true; }}>Change port</a>
        <p className="hint">Enter these in other programs, for example Cineplan2 or Genesis3. Take HTTPS where the program can use it; the button copies all 64 digits of the fingerprint.</p>
      </div>
      {cutOff ? <MovedNote move={cutOff} /> : <LoadState ports={ports} error={error} />}
      {ports && https ? (
        <>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Access</th><th>IP</th><th>Port</th><th>URL</th><th>Fingerprint</th><th>State</th></tr></thead>
              <tbody>
                {row("HTTPS", "encrypted", "https", https.enabled ? https.port : null, httpsState, https.enabled ? ca : null)}
                {row("HTTP", "not encrypted", "http", httpLocal ? null : ports.http.port,
                  httpLocal ? <span className="badge plain">This machine only</span> : <span className="badge ok">On</span>)}
              </tbody>
            </table>
          </div>
          {!https.enabled && https.error ? (
            <div className={`banner ${https.error === "not_ready" ? "warn" : "danger"}`} role="status">
              HTTPS cannot be used now (code {https.error}). The panel HTTPS access on the Settings tab says what to do.
            </div>
          ) : null}
          {!https.enabled && !https.error ? <p className="dim">{OFF_TEXT}</p> : null}
          {LOCAL.test(address) && (https.enabled || !httpLocal) ? <p className="hint">Open this page with the IP of the server to see the address for other machines.</p> : null}
        </>
      ) : null}
    </section>
  );
}

function portProblem(text: string, ports: PortsState): string | null {
  const port = /^\d+$/.test(text) ? Number(text) : NaN;
  if (!(port >= 1024 && port <= 65535)) return "A whole number from 1024 to 65535.";
  return port === ports.http.port ? "This is the HTTP port." : null;
}

const systemPort = (port: number) => port >= 32768 && port <= 60999;
const SYSTEM_PORT_TEXT = "The system hands out ports 32768 to 60999 to programs by itself, so this one may be taken after a restart.";

export function PortsPanel(props: Props) {
  const [moved, setMoved] = useState(cutOff);
  const [draft, setDraft] = useState<string | null>(null); // null: untouched
  const [busy, setBusy] = useState(false);
  const { ports, setPorts, address, error } = usePorts(props, cutOff === null && !busy);
  const panel = useRef<HTMLElement>(null);

  useEffect(() => {
    if (!jumpToPorts) return;
    jumpToPorts = false;
    const jump = () => panel.current?.scrollIntoView({ block: "center" });
    jump();
    const observer = new ResizeObserver(jump); // what is above the panel may still be loading
    observer.observe(document.body);
    const timer = window.setTimeout(() => observer.disconnect(), 3000);
    return () => { window.clearTimeout(timer); observer.disconnect(); };
  }, []);

  const https = ports?.https;
  const current = https?.port ?? null;
  const text = draft ?? (current === null ? "" : String(current));
  const problem = ports && draft !== null ? portProblem(text, ports) : null;

  async function change(port: number | null) {
    const target = port ?? https?.default_port ?? null;
    if (current === null || target === null) return;
    if (target !== current && !window.confirm(
      `Change the HTTPS port from ${current} to ${target}?\n\n`
      + `Programs that have port ${current} reach this service again only after you have entered ${target} there. `
      + "Genesis3 may ask once more to confirm the fingerprint for the new address. The certificate stays the same.\n\n"
      + "If the service runs in Docker or behind a firewall, open the new port there first."
      + (systemPort(target) ? `\n\n${SYSTEM_PORT_TEXT}` : ""),
    )) return;
    setBusy(true);
    try {
      const next = await props.request({ https_port: port });
      if (target === current) {
        toast.ok("The saved port was removed.");
      } else if (next.https.enabled) {
        const move = { from: current, to: target, address };
        if (window.location.protocol === "https:" && (window.location.port || "443") === String(current)) {
          cutOff = move;
        } else {
          const { names } = await readCertificate(); // there were none if HTTPS could not be used until now
          if (names.length) move.address = serverAddress(names);
        }
        setMoved(move);
        toast.ok(`The HTTPS port is now ${target}.`);
      } else {
        setMoved(null);
        toast.ok(`Port ${target} is saved. HTTPS opens there when the problem is solved.`);
      }
      setPorts(next);
      setDraft(null);
    } catch (failure) {
      if (props.onAuthError?.(failure)) return;
      toast.error(failure instanceof Error && failure.message ? failure.message : "Could not change the port.");
    } finally {
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (draft !== null && !problem && Number(text) !== current) void change(Number(text));
  }

  return (
    <section className="panel" aria-labelledby="ports-title" ref={panel}>
      <div className="panel-head">
        <h2 id="ports-title">Ports</h2>
        <p className="hint">The HTTPS port can be changed while the service runs: no restart, no loading of models. Requests that are running are completed.</p>
      </div>
      {cutOff ? null : <LoadState ports={ports} error={error} />}

      {moved && (cutOff || https?.enabled) ? <MovedNote move={moved} /> : null}

      {ports && https && !cutOff ? (
        <>
          {current === null ? (
            <p className="dim">{https.error ? `HTTPS does not run (code ${https.error}). The panel HTTPS access above says what to do.` : OFF_TEXT}</p>
          ) : (
            <form onSubmit={submit} style={{ display: "grid", gap: "var(--sp-3)" }}>
              {https.error ? (
                <div className="banner warn" role="status">
                  {https.error === "port_unavailable"
                    ? `Port ${current} cannot be opened, usually because another program uses it. Choose another one here, or free it.`
                    : `HTTPS cannot be used now (code ${https.error}). The panel HTTPS access above says what to do.`}
                </div>
              ) : null}
              <label style={{ maxWidth: "16rem" }}>
                <span>HTTPS port</span>
                <input type="number" min={1024} max={65535} step={1} value={text} disabled={busy} aria-invalid={problem !== null}
                  onChange={(event) => setDraft(event.target.value)} />
                {problem ? <span className="field-error">{problem}</span> : null}
              </label>
              {!problem && systemPort(Number(text)) ? <p className="hint">{SYSTEM_PORT_TEXT}</p> : null}
              <div className="button-row">
                <button type="submit" disabled={busy || draft === null || problem !== null || Number(text) === current} aria-busy={busy}>
                  {busy ? "Changing…" : "Change port"}
                </button>
                {https.saved_port !== null ? (
                  <button type="button" className="secondary-button" disabled={busy} onClick={() => void change(null)}>
                    Reset to default ({https.default_port})
                  </button>
                ) : null}
              </div>
            </form>
          )}
          <p className="hint">
            HTTP port: <strong>{ports.http.port ?? "—"}</strong>. It cannot be changed here: that needs a restart of the service with its models, and this page runs on it.
          </p>
        </>
      ) : null}
    </section>
  );
}
