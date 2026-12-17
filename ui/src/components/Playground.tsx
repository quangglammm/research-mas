import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  FileText,
  OctagonX,
  Play,
  RotateCcw,
  Terminal,
} from "lucide-react";
import { api, subscribeRunEvents } from "../api/client";
import type {
  HITLDecisionType,
  HITLGateType,
  RunDetailResponse,
  RunModeInput,
  TraceEvent,
} from "../types";
import { ExecutionView } from "./ExecutionView";
import { HITLModal } from "./HITLModal";
import { ReportViewer } from "./ReportViewer";
import { StatusBadge } from "./StatusBadge";
import { TraceWaterfall } from "./TraceWaterfall";

const ALL_GATES: { id: HITLGateType; label: string }[] = [
  { id: "plan_approval", label: "Plan Approval" },
  { id: "round_escalation", label: "Round Escalation" },
  { id: "budget_threshold", label: "Budget Threshold" },
  { id: "high_risk_tool", label: "High-Risk Tool" },
  { id: "guardrail_escalation", label: "Guardrail Escalation" },
  { id: "low_citation", label: "Low Citation" },
];

const SAMPLE_QUERIES = [
  { label: "Simple (Single Agent)", query: "How does SQLite FTS5 implement BM25 ranking?" },
  {
    label: "Compare (Agentic)",
    query: "Compare vLLM PagedAttention vs SGLang RadixAttention for structured JSON",
  },
  {
    label: "Complex (Agentic)",
    query: "Analyze primary failure modes in multi-agent research systems and deterministic guardrails",
  },
];

interface PlaygroundProps {
  selectedRunId: string | null;
  onSelectRunId: (id: string) => void;
  defaultUseMock: boolean;
}

export const Playground: React.FC<PlaygroundProps> = ({
  selectedRunId,
  onSelectRunId,
  defaultUseMock,
}) => {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0].query);
  const [mode, setMode] = useState<RunModeInput>("auto");
  const [useMock, setUseMock] = useState<boolean>(defaultUseMock);
  const [hitlEnabled, setHitlEnabled] = useState<boolean>(false);
  const [hitlGates, setHitlGates] = useState<HITLGateType[]>([
    "plan_approval",
    "round_escalation",
    "low_citation",
  ]);
  const [maxSingleSteps, setMaxSingleSteps] = useState<string>("10");
  const [maxRounds, setMaxRounds] = useState<string>("2");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [detail, setDetail] = useState<RunDetailResponse | null>(null);
  const [liveEvents, setLiveEvents] = useState<TraceEvent[]>([]);
  const [activeSubTab, setActiveSubTab] = useState<
    "execution" | "report" | "traces"
  >("execution");

  const unsubRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    setUseMock(defaultUseMock);
  }, [defaultUseMock]);

  const fetchDetail = async (rid: string) => {
    try {
      const data = await api.getRun(rid);
      setDetail(data);
      if (data.events.length > 0) {
        setLiveEvents(data.events);
      }
      if (!data.active && data.state.report && activeSubTab === "execution") {
        // leave user on chosen tab, don't force jump unless needed
      }
    } catch {
      // ignore transient 404 right at start before checkpoint is flushed
    }
  };

  useEffect(() => {
    if (!selectedRunId) return;
    if (unsubRef.current) {
      unsubRef.current();
      unsubRef.current = null;
    }
    setLiveEvents([]);
    void fetchDetail(selectedRunId);

    const poll = window.setInterval(() => {
      void fetchDetail(selectedRunId);
    }, 1500);

    const unsub = subscribeRunEvents(selectedRunId, {
      onEvent: (evt) => {
        setLiveEvents((prev) => {
          if (prev.some((p) => p.event_id === evt.event_id)) return prev;
          return [...prev, evt];
        });
        if (
          [
            "classification_done",
            "skill_loaded",
            "plan_updated",
            "scratchpad_updated",
            "subagent_finished",
            "hitl_requested",
            "hitl_resolved",
            "report_ready",
            "run_finished",
          ].includes(evt.event_type)
        ) {
          void fetchDetail(selectedRunId);
        }
      },
      onEnd: () => {
        void fetchDetail(selectedRunId);
        window.clearInterval(poll);
      },
      onError: () => {
        void fetchDetail(selectedRunId);
      },
    });
    unsubRef.current = unsub;

    return () => {
      unsub();
      window.clearInterval(poll);
    };
  }, [selectedRunId]);

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSubmitting(true);
    setErrorMsg(null);
    setActiveSubTab("execution");
    try {
      const res = await api.createRun({
        query: query.trim(),
        mode,
        use_mock: useMock,
        hitl_enabled: hitlEnabled,
        hitl_gates: hitlEnabled ? hitlGates : undefined,
        max_single_steps: maxSingleSteps ? Number(maxSingleSteps) : undefined,
        max_rounds: maxRounds ? Number(maxRounds) : undefined,
      });
      onSelectRunId(res.run_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleKill = async () => {
    if (!selectedRunId) return;
    await api.killRun(selectedRunId, "Killed from Playground UI");
    await fetchDetail(selectedRunId);
  };

  const handleResume = async () => {
    if (!selectedRunId) return;
    await api.resumeRun(selectedRunId, { hitl_enabled: hitlEnabled });
    await fetchDetail(selectedRunId);
  };

  const handleHitlSubmit = async (payload: {
    interrupt_id: string;
    decision: HITLDecisionType;
    feedback: string;
    modifications?: Record<string, unknown>;
  }) => {
    if (!selectedRunId) return;
    await api.submitHitl(selectedRunId, payload);
    await fetchDetail(selectedRunId);
  };

  const toggleGate = (gate: HITLGateType) => {
    setHitlGates((prev) =>
      prev.includes(gate) ? prev.filter((g) => g !== gate) : [...prev, gate]
    );
  };

  const eventsToShow =
    liveEvents.length > 0 ? liveEvents : detail?.events || [];
  const state = detail?.state || null;
  const pendingInterrupt = detail?.pending_interrupts?.[0] || state?.pending_interrupt || null;

  return (
    <div className="space-y-5">
      <form
        onSubmit={handleStart}
        className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-100">
            Interactive Research Launcher
          </h2>
          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_QUERIES.map((s) => (
              <button
                type="button"
                key={s.label}
                onClick={() => setQuery(s.query)}
                className="px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-300 transition"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-col md:flex-row gap-3">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter research question..."
            className="flex-1 rounded-lg bg-slate-950 border border-slate-700 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500"
          />
          <button
            type="submit"
            disabled={submitting || !query.trim()}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-sm font-medium text-white shrink-0"
          >
            <Play className="w-4 h-4" />
            {submitting ? "Launching..." : "Run Research"}
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5">
            <div className="text-slate-400 mb-1.5 font-medium">Execution Mode</div>
            <div className="flex gap-1.5">
              {(["auto", "single", "agentic"] as RunModeInput[]).map((m) => (
                <button
                  type="button"
                  key={m}
                  onClick={() => setMode(m)}
                  className={`flex-1 py-1 rounded text-xs font-medium border transition ${
                    mode === m
                      ? "bg-sky-500/20 border-sky-500 text-sky-300"
                      : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5 flex flex-col justify-between">
            <div className="text-slate-400 font-medium">Backend Mode</div>
            <label className="inline-flex items-center gap-2 cursor-pointer mt-1">
              <input
                type="checkbox"
                checked={useMock}
                onChange={(e) => setUseMock(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900 text-sky-500"
              />
              <span className="text-slate-200">
                Offline Mock ({useMock ? "ON" : "Live LLM"})
              </span>
            </label>
          </div>

          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5 flex gap-2">
            <div className="flex-1">
              <label className="block text-slate-400 mb-1">Single Steps</label>
              <input
                type="number"
                min={1}
                max={25}
                value={maxSingleSteps}
                onChange={(e) => setMaxSingleSteps(e.target.value)}
                className="w-full rounded bg-slate-900 border border-slate-700 px-2 py-1 text-slate-100"
              />
            </div>
            <div className="flex-1">
              <label className="block text-slate-400 mb-1">Max Rounds</label>
              <input
                type="number"
                min={1}
                max={6}
                value={maxRounds}
                onChange={(e) => setMaxRounds(e.target.value)}
                className="w-full rounded bg-slate-900 border border-slate-700 px-2 py-1 text-slate-100"
              />
            </div>
          </div>

          <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2.5 flex flex-col justify-between">
            <div className="text-slate-400 font-medium">Human-in-the-Loop</div>
            <label className="inline-flex items-center gap-2 cursor-pointer mt-1">
              <input
                type="checkbox"
                checked={hitlEnabled}
                onChange={(e) => setHitlEnabled(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900 text-amber-500"
              />
              <span className="text-slate-200">
                Interactive HITL Gates ({hitlEnabled ? "ON" : "OFF"})
              </span>
            </label>
          </div>
        </div>

        {hitlEnabled && (
          <div className="flex flex-wrap items-center gap-2 pt-1 text-xs">
            <span className="text-slate-400">Active gates:</span>
            {ALL_GATES.map((g) => (
              <label
                key={g.id}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border cursor-pointer ${
                  hitlGates.includes(g.id)
                    ? "bg-amber-500/15 border-amber-500/40 text-amber-200"
                    : "bg-slate-950 border-slate-800 text-slate-400"
                }`}
              >
                <input
                  type="checkbox"
                  checked={hitlGates.includes(g.id)}
                  onChange={() => toggleGate(g.id)}
                  className="hidden"
                />
                {g.label}
              </label>
            ))}
          </div>
        )}

        {errorMsg && (
          <div className="text-xs text-rose-400 bg-rose-950/40 border border-rose-500/30 rounded-lg px-3 py-2">
            {errorMsg}
          </div>
        )}
      </form>

      {selectedRunId && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-xs font-mono text-sky-300">{selectedRunId}</span>
              {state && <StatusBadge value={state.stage} />}
              {state?.classification && (
                <StatusBadge value={state.classification.mode} />
              )}
              {detail?.active && (
                <span className="text-xs text-sky-400 animate-pulse">
                  ● streaming
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
              <span>
                Tokens:{" "}
                <strong className="text-slate-100">
                  {state?.usage.total_tokens ?? detail?.trace_summary.usage.total_tokens ?? 0}
                </strong>
              </span>
              <span>
                Cost:{" "}
                <strong className="text-slate-100">
                  ${(state?.usage.cost_usd ?? 0).toFixed(5)}
                </strong>
              </span>
              {state?.report && (
                <span>
                  Citation Cov:{" "}
                  <strong className="text-emerald-300">
                    {(state.report.citation_coverage * 100).toFixed(0)}%
                  </strong>
                </span>
              )}

              {detail?.active && (
                <button
                  onClick={handleKill}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-rose-600/90 hover:bg-rose-500 text-xs font-medium text-white"
                >
                  <OctagonX className="w-3.5 h-3.5" /> Kill Switch
                </button>
              )}

              {state && !detail?.active && ["killed", "failed"].includes(state.stage) && (
                <button
                  onClick={handleResume}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-xs font-medium text-white"
                >
                  <RotateCcw className="w-3.5 h-3.5" /> Resume
                </button>
              )}
            </div>
          </div>

          {pendingInterrupt && (
            <HITLModal interrupt={pendingInterrupt} onSubmit={handleHitlSubmit} />
          )}

          <div className="flex items-center gap-2 border-b border-slate-800 pb-2">
            <button
              onClick={() => setActiveSubTab("execution")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                activeSubTab === "execution"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Terminal className="w-3.5 h-3.5" /> Live Execution
            </button>
            <button
              onClick={() => setActiveSubTab("report")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                activeSubTab === "report"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <FileText className="w-3.5 h-3.5" /> Report & Citations
            </button>
            <button
              onClick={() => setActiveSubTab("traces")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                activeSubTab === "traces"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Activity className="w-3.5 h-3.5" /> Trace Waterfall ({eventsToShow.length})
            </button>
          </div>

          {activeSubTab === "execution" && (
            <ExecutionView state={state} events={eventsToShow} />
          )}

          {activeSubTab === "report" &&
            (state?.report ? (
              <ReportViewer report={state.report} />
            ) : (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-xs text-slate-400">
                Report will appear here once execution finishes.
              </div>
            ))}

          {activeSubTab === "traces" && detail && (
            <TraceWaterfall
              events={eventsToShow}
              summary={detail.trace_summary}
              failures={detail.failures}
            />
          )}
        </div>
      )}
    </div>
  );
};
