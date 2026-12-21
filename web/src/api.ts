import type {
  ActivityEvent,
  AnalysisState,
  DecisionType,
  HistoryRow,
  MetricsPayload,
  ReportView,
  SettingsPayload,
} from "./types";

async function readError(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) {
      return payload.detail.map((item: { msg?: string }) => item.msg || "Invalid request").join(" ");
    }
  } catch {
    /* ignore */
  }
  return `Request failed (${response.status}).`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return (await response.json()) as T;
}

export function listAnalyses(): Promise<{ analyses: HistoryRow[] }> {
  return request("/api/analyses");
}

export function getSettings(): Promise<SettingsPayload> {
  return request("/api/settings");
}

export function getAnalysis(analysisId: string): Promise<AnalysisState> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}`);
}

export function getReport(analysisId: string): Promise<{ view: ReportView; json: unknown }> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}/report`);
}

export function getTextReport(analysisId: string): Promise<{ text: string }> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}/report?format=text`);
}

export function getMetrics(analysisId: string): Promise<MetricsPayload> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}/metrics`);
}

export function documentUrl(analysisId: string, download = false): string {
  const suffix = download ? "?download=true" : "";
  return `/api/analyses/${encodeURIComponent(analysisId)}/document${suffix}`;
}

export async function createAnalysis(
  contract: File,
  policy: File | null,
): Promise<{ analysis_id: string; run_status: string }> {
  const body = new FormData();
  body.append("contract", contract);
  if (policy) body.append("company_policy", policy);
  return request("/api/analyses", { method: "POST", body });
}

export interface ResumeDecision {
  review_id: string;
  decision_type: DecisionType;
  selected_interpretation: string | null;
  justification: string;
  reviewer: string;
}

export async function resumeAnalysis(
  analysisId: string,
  decisions: ResumeDecision[],
): Promise<{ analysis_id: string; run_status: string }> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decisions }),
  });
}

export async function cancelAnalysis(
  analysisId: string,
): Promise<{ analysis_id: string; run_status: string; cancelled: boolean }> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}/cancel`, { method: "POST" });
}

export async function deleteAnalysis(
  analysisId: string,
): Promise<{ analysis_id: string; deleted: boolean }> {
  return request(`/api/analyses/${encodeURIComponent(analysisId)}`, { method: "DELETE" });
}

export function subscribeEvents(
  analysisId: string,
  onActivity: (events: ActivityEvent[], state: AnalysisState) => void,
  onDone: () => void,
  onError: () => void,
): () => void {
  const source = new EventSource(`/api/analyses/${encodeURIComponent(analysisId)}/events`);
  source.addEventListener("activity", (event) => {
    const payload = JSON.parse((event as MessageEvent).data) as {
      events: ActivityEvent[];
      state: AnalysisState;
    };
    onActivity(payload.events || [], payload.state);
  });
  source.addEventListener("done", () => {
    onDone();
    source.close();
  });
  source.onerror = () => {
    onError();
  };
  return () => source.close();
}
