import type { Fault, Health, MissionState, RunbookRow } from "./types";

// Every call surfaces the backend's own error text. The API explains refusals in
// full - which option was not offered, why an incident cannot be approved - and
// replacing that with a generic "request failed" would throw away the only
// explanation the operator gets.
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) {
        detail =
          typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // A non-JSON error body leaves the status line as the best available message.
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/api/health"),
  state: () => request<MissionState>("/api/state"),
  faults: () => request<Fault[]>("/api/faults"),
  runbooks: () => request<RunbookRow[]>("/api/runbooks"),

  // settle_seconds is deliberately not sent. Each fault develops on its own
  // timescale and the server knows them; a single number chosen here was too short
  // for the slow thermal and power faults, so injecting one reported a healthy
  // spacecraft.
  inject: (fault: string) =>
    request<{
      injected: string;
      detected: boolean;
      detail?: string;
      settled_seconds?: number;
      awaiting_approval?: boolean;
      stage_log?: string[];
    }>("/api/inject", {
      method: "POST",
      body: JSON.stringify({ fault }),
    }),

  approve: (operator: string, optionId: string) =>
    request<{
      approved: string;
      operator: string;
      incident_status: string;
      commands_sent: string[];
      execution_summary: string;
      runbook_id: string;
    }>("/api/approve", {
      method: "POST",
      body: JSON.stringify({ operator, option_id: optionId }),
    }),

  reject: (operator: string, reason: string) =>
    request<{ rejected_by: string; reason: string; runbook_id: string }>(
      "/api/reject",
      { method: "POST", body: JSON.stringify({ operator, reason }) },
    ),

  reset: () => request<{ status: string }>("/api/reset", { method: "POST" }),

  runbookMarkdownUrl: (id: string) => `/api/runbooks/${id}/markdown`,
  runbookPdfUrl: (id: string) => `/api/runbooks/${id}/pdf`,
};
