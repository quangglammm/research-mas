import React, { useMemo, useState } from "react";
import { Activity, AlertOctagon, ShieldAlert } from "lucide-react";
import type { FailureRecord, TraceEvent, TraceSummary } from "../types";
import { StatusBadge } from "./StatusBadge";

interface TraceWaterfallProps {
  events: TraceEvent[];
  summary: TraceSummary;
  failures: FailureRecord[];
}

export const TraceWaterfall: React.FC<TraceWaterfallProps> = ({
  events,
  summary,
  failures,
}) => {
  const [componentFilter, setComponentFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<string>("all");

  const components = useMemo(() => {
    const set = new Set(events.map((e) => e.component));
    return ["all", ...Array.from(set)];
  }, [events]);

  const filtered = useMemo(() => {
    return events.filter((e) => {
      if (componentFilter !== "all" && e.component !== componentFilter) return false;
      if (statusFilter !== "all" && e.status !== statusFilter) return false;
      return true;
    });
  }, [events, componentFilter, statusFilter]);

  const maxLatency = useMemo(
    () => Math.max(1, ...events.map((e) => e.latency_ms || 0)),
    [events]
  );

  return (
    <div className="space-y-4">
      {failures.length > 0 && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-3.5 space-y-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-rose-300">
            <AlertOctagon className="w-4 h-4" />
            FailureClassifier Diagnostics ({failures.length})
          </div>
          <div className="space-y-1.5">
            {failures.map((f, idx) => (
              <div
                key={idx}
                className="flex flex-wrap items-center gap-2 text-xs bg-slate-950/70 border border-rose-500/20 rounded-lg px-3 py-2"
              >
                <StatusBadge value="error" label={f.category} />
                <span className="text-amber-300 uppercase text-[10px] font-bold">
                  {f.severity}
                </span>
                <span className="text-slate-200">{f.message}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] text-slate-400">Events</div>
          <div className="text-lg font-semibold text-slate-100">
            {summary.total_events}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] text-slate-400">LLM Calls</div>
          <div className="text-lg font-semibold text-sky-300">
            {summary.total_llm_calls}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] text-slate-400">Tool Calls</div>
          <div className="text-lg font-semibold text-indigo-300">
            {summary.total_tool_calls}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] text-slate-400">Cache Hit Rate</div>
          <div className="text-lg font-semibold text-emerald-300">
            {(summary.cache_hit_rate * 100).toFixed(1)}%
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] text-slate-400">Total Latency</div>
          <div className="text-lg font-semibold text-slate-100">
            {summary.total_latency_ms.toFixed(0)} ms
          </div>
        </div>
      </div>

      {Object.keys(summary.by_component).length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 overflow-x-auto">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
            <Activity className="w-4 h-4 text-sky-400" />
            Component Breakdown
          </div>
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-1.5 pr-4">Component</th>
                <th className="py-1.5 pr-4 text-right">Events</th>
                <th className="py-1.5 pr-4 text-right">Tokens</th>
                <th className="py-1.5 pr-4 text-right">Cost ($)</th>
                <th className="py-1.5 pr-4 text-right">Latency (ms)</th>
                <th className="py-1.5 text-right">Errors</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(summary.by_component).map(([comp, stats]) => (
                <tr key={comp} className="border-b border-slate-800/60">
                  <td className="py-1.5 pr-4 font-mono text-sky-300">{comp}</td>
                  <td className="py-1.5 pr-4 text-right">{stats.events}</td>
                  <td className="py-1.5 pr-4 text-right">{stats.total_tokens}</td>
                  <td className="py-1.5 pr-4 text-right">
                    ${Number(stats.cost_usd || 0).toFixed(5)}
                  </td>
                  <td className="py-1.5 pr-4 text-right">
                    {Number(stats.latency_ms || 0).toFixed(1)}
                  </td>
                  <td className="py-1.5 text-right">
                    <span
                      className={
                        stats.errors > 0 ? "text-rose-400 font-semibold" : "text-slate-400"
                      }
                    >
                      {stats.errors}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            Span & Event Waterfall ({filtered.length})
          </div>
          <div className="flex items-center gap-2">
            <select
              value={componentFilter}
              onChange={(e) => setComponentFilter(e.target.value)}
              className="rounded bg-slate-950 border border-slate-700 px-2 py-1 text-xs text-slate-200"
            >
              {components.map((c) => (
                <option key={c} value={c}>
                  component: {c}
                </option>
              ))}
            </select>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded bg-slate-950 border border-slate-700 px-2 py-1 text-xs text-slate-200"
            >
              <option value="all">status: all</option>
              <option value="ok">ok</option>
              <option value="error">error</option>
              <option value="blocked">blocked</option>
              <option value="sanitized">sanitized</option>
              <option value="awaiting_human">awaiting_human</option>
              <option value="killed">killed</option>
              <option value="budget_exceeded">budget_exceeded</option>
            </select>
          </div>
        </div>

        <div className="space-y-1.5 max-h-[480px] overflow-auto pr-1">
          {filtered.map((evt) => {
            const pct = Math.min(
              100,
              Math.max(2, ((evt.latency_ms || 0) / maxLatency) * 100)
            );
            return (
              <div
                key={evt.event_id}
                className="rounded-lg border border-slate-800/80 bg-slate-950/80 p-2.5 text-xs space-y-1.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2 font-mono">
                    <span className="text-sky-300">{evt.component}</span>
                    <span className="text-slate-100">{evt.step_name}</span>
                    {evt.agent_id !== "main" && (
                      <span className="text-purple-300">[{evt.agent_id}]</span>
                    )}
                    {evt.round_idx !== null && evt.round_idx !== undefined && (
                      <span className="text-slate-400">r{evt.round_idx + 1}</span>
                    )}
                    {evt.event_type !== "trace" && (
                      <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px]">
                        {evt.event_type}
                      </span>
                    )}
                    <StatusBadge value={evt.status} />
                  </div>
                  <div className="flex items-center gap-3 text-[11px] text-slate-400 font-mono">
                    {evt.model && <span className="text-slate-300">{evt.model}</span>}
                    {evt.total_tokens > 0 && <span>{evt.total_tokens} tok</span>}
                    {evt.cache_hit !== null && evt.cache_hit !== undefined && (
                      <span
                        className={
                          evt.cache_hit ? "text-emerald-400" : "text-slate-500"
                        }
                      >
                        {evt.cache_hit ? "cache_hit" : "cache_miss"}
                      </span>
                    )}
                    <span>{evt.latency_ms.toFixed(1)} ms</span>
                  </div>
                </div>
                <div className="w-full h-1.5 rounded bg-slate-900 overflow-hidden">
                  <div
                    className={`h-full rounded ${
                      evt.status === "ok"
                        ? "bg-sky-500/70"
                        : evt.status === "sanitized"
                        ? "bg-amber-500/80"
                        : "bg-rose-500/80"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
                {evt.metadata && Object.keys(evt.metadata).length > 0 && (
                  <div className="text-[11px] text-slate-400 font-mono truncate">
                    {JSON.stringify(evt.metadata)}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
