// The debug switch of this service: GET/PUT /api/admin/debug (backend/g3_debug.py). App polls the state and shows
// <DebugBanner /> on every tab; <DebugPanel /> is the switch on the Settings tab. It takes effect at once, without
// "Save changes".
import { useState } from "react";
import type { DebugHours, DebugState } from "./api";

const DURATIONS: Array<{ value: DebugHours; label: string }> = [
  { value: 1, label: "For 1 hour" },
  { value: 8, label: "For 8 hours" },
  { value: 24, label: "For 24 hours" },
  { value: null, label: "Until I switch it off" },
];

/** "18:30" in the local time of the browser, with the date when it is not today. */
function formatUntil(until: number): string {
  const date = new Date(until * 1000);
  const pad = (value: number) => String(value).padStart(2, "0");
  const time = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  if (date.toDateString() === new Date().toDateString()) return time;
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${time}`;
}

const untilText = (until: number | null) => (until === null ? "until you switch it off" : `until ${formatUntil(until)}`);

export function DebugBanner({ state }: { state: DebugState | null }) {
  if (!state?.on) return null;
  return (
    <div className="banner warn" role="status">
      <span>
        <strong>Debug is on {untilText(state.until)}.</strong> Being recorded: {state.records}.
      </span>
      <a className="button-link secondary-button small-button" href="#settings">Settings</a>
    </div>
  );
}

export function DebugPanel({ state, busy, onSwitch }: {
  state: DebugState | null;
  busy: boolean;
  onSwitch: (on: boolean, hours: DebugHours) => void;
}) {
  const [hours, setHours] = useState<DebugHours>(1);
  return (
    <section className="panel" aria-labelledby="debug-title">
      <div className="panel-head">
        <h2 id="debug-title">Debug recording</h2>
        <span className={`badge ${state?.on ? "warn" : "plain"}`}>
          {state === null ? "Loading" : state.on ? `On ${untilText(state.until)}` : "Off"}
        </span>
        <p className="hint">
          Normally details of single requests are deleted after 5 minutes and never written to disk. Switch this on to look
          for a fault. It takes effect at once.
        </p>
      </div>
      {state && <p className="dim">While on, this is recorded: {state.records}.</p>}
      <div className="form-grid">
        <label>
          <span>{state?.on ? "Change the time" : "How long"}</span>
          <select
            value={String(hours)}
            disabled={busy}
            onChange={(event) => setHours(DURATIONS.find((entry) => String(entry.value) === event.target.value)?.value ?? null)}
          >
            {DURATIONS.map((entry) => (
              <option key={String(entry.value)} value={String(entry.value)}>{entry.label}</option>
            ))}
          </select>
        </label>
        <div className="button-row align-end">
          <button type="button" className={state?.on ? "secondary-button" : undefined} disabled={!state || busy} onClick={() => onSwitch(true, hours)}>
            {state?.on ? "Apply the time" : "Switch on"}
          </button>
          {state?.on && (
            <button type="button" className="danger-button" disabled={busy} onClick={() => onSwitch(false, null)}>
              Switch off and delete recordings
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
