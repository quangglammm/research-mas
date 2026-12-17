import React, { useEffect, useState } from "react";
import { BarChart3 } from "lucide-react";
import { api } from "../api/client";
import type { EvalListItem } from "../types";

export const EvalsView: React.FC = () => {
  const [evals, setEvals] = useState<EvalListItem[]>([]);

  useEffect(() => {
    void (async () => {
      setEvals(await api.listEvals());
    })();
  }, []);

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
        <BarChart3 className="w-4 h-4 text-violet-400" />
        Ablation Benchmark Reports ({evals.length})
      </div>

      {evals.map((ev) => (
        <div
          key={ev.eval_id}
          className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono text-violet-300 font-semibold">
              {ev.eval_id}
            </span>
            <span className="text-slate-400">
              {ev.case_count} total case-runs | {new Date(ev.created_at).toLocaleString()}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-4">Arm</th>
                  <th className="py-1.5 pr-4 text-right">Cases</th>
                  <th className="py-1.5 pr-4 text-right">Completion</th>
                  <th className="py-1.5 pr-4 text-right">Avg Score</th>
                  <th className="py-1.5 pr-4 text-right">Citation Cov</th>
                  <th className="py-1.5 pr-4 text-right">Avg Tokens</th>
                  <th className="py-1.5 text-right">Failures</th>
                </tr>
              </thead>
              <tbody>
                {ev.arms.map((arm) => {
                  const s = ev.arm_summaries[arm] || {};
                  return (
                    <tr key={arm} className="border-b border-slate-800/60">
                      <td className="py-1.5 pr-4 font-mono text-sky-300">{arm}</td>
                      <td className="py-1.5 pr-4 text-right">{s.cases ?? 0}</td>
                      <td className="py-1.5 pr-4 text-right">
                        {(Number(s.completion_rate || 0) * 100).toFixed(1)}%
                      </td>
                      <td className="py-1.5 pr-4 text-right">
                        {s.avg_score !== null && s.avg_score !== undefined
                          ? Number(s.avg_score).toFixed(2)
                          : "N/A"}
                      </td>
                      <td className="py-1.5 pr-4 text-right">
                        {(Number(s.avg_citation_coverage || 0) * 100).toFixed(1)}%
                      </td>
                      <td className="py-1.5 pr-4 text-right">
                        {Number(s.avg_tokens || 0).toFixed(0)}
                      </td>
                      <td className="py-1.5 text-right">{s.failures ?? 0}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ))}

      {evals.length === 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-xs text-slate-500">
          No eval reports saved yet. Run{" "}
          <code className="font-mono text-slate-300">
            uv run python main.py eval --arms auto,single,agentic --mock
          </code>{" "}
          to generate one.
        </div>
      )}
    </div>
  );
};
