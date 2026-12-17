import type {
  EvalListItem,
  HITLDecisionType,
  HITLGateType,
  KnowledgeEntry,
  RunDetailResponse,
  RunListItem,
  RunModeInput,
  SkillInfo,
  ToolsCatalogResponse,
  TraceEvent,
} from "../types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${text}`);
  }
  return (await resp.json()) as T;
}

export interface CreateRunPayload {
  query: string;
  mode: RunModeInput;
  use_mock?: boolean;
  hitl_enabled: boolean;
  hitl_gates?: HITLGateType[];
  max_tokens?: number;
  max_rounds?: number;
  max_single_steps?: number;
}

export const api = {
  health: () =>
    requestJson<{ status: string; use_mock_default: boolean; data_dir: string }>(
      "/api/health"
    ),

  createRun: (payload: CreateRunPayload) =>
    requestJson<{ run_id: string; status: string; query: string; mode: string }>(
      "/api/runs",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  listRuns: () => requestJson<RunListItem[]>("/api/runs"),

  getRun: (runId: string) =>
    requestJson<RunDetailResponse>(`/api/runs/${encodeURIComponent(runId)}`),

  submitHitl: (
    runId: string,
    body: {
      interrupt_id?: string;
      decision: HITLDecisionType;
      feedback?: string;
      modifications?: Record<string, unknown>;
    }
  ) =>
    requestJson<{ run_id: string; resolved: boolean; mode: string }>(
      `/api/runs/${encodeURIComponent(runId)}/hitl`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),

  resumeRun: (
    runId: string,
    body: {
      decision?: HITLDecisionType;
      feedback?: string;
      hitl_enabled?: boolean;
    } = {}
  ) =>
    requestJson<{ run_id: string; status: string }>(
      `/api/runs/${encodeURIComponent(runId)}/resume`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),

  killRun: (runId: string, reason = "Killed via UI") =>
    requestJson<{ run_id: string; killed: boolean }>(
      `/api/runs/${encodeURIComponent(runId)}/kill`,
      {
        method: "POST",
        body: JSON.stringify({ reason }),
      }
    ),

  listSkills: () => requestJson<SkillInfo[]>("/api/skills"),

  listTools: () => requestJson<ToolsCatalogResponse>("/api/tools"),

  searchKnowledge: (q: string, limit = 25) =>
    requestJson<{ query: string; total_count: number; entries: KnowledgeEntry[] }>(
      `/api/knowledge?q=${encodeURIComponent(q)}&limit=${limit}`
    ),

  listEvals: () => requestJson<EvalListItem[]>("/api/evals"),

  getEval: (evalId: string) =>
    requestJson<{ report: Record<string, unknown> }>(
      `/api/evals/${encodeURIComponent(evalId)}`
    ),
};

export function subscribeRunEvents(
  runId: string,
  handlers: {
    onEvent: (event: TraceEvent) => void;
    onEnd?: () => void;
    onError?: () => void;
  }
): () => void {
  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  es.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(msg.data) as TraceEvent;
      handlers.onEvent(parsed);
    } catch {
      // ignore malformed frames
    }
  };
  es.addEventListener("end", () => {
    es.close();
    handlers.onEnd?.();
  });
  es.onerror = () => {
    es.close();
    handlers.onError?.();
  };
  return () => es.close();
}
