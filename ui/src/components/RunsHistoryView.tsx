import React, { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { api } from "../api/client";
import type { RunListItem } from "../types";
import { StatusBadge } from "./StatusBadge";

interface RunsHistoryViewProps {
  onOpenRun: (runId: string) => void;
}

export const RunsHistoryView: React.FC<RunsHistoryViewProps> = ({ onOpenRun }) => {
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      setRuns(await api.listRuns());
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Checkpointed & Active Runs
          </h2>
          <p className="text-xs text-slate-400">
            Select any run to inspect its live/replayed traces, citations, and execution state.
          </p>
        </div>
        <button
          onClick={load}
          disabled={loading}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2.5 px-3">Run ID</th>
              <th className="py-2.5 px-3">Query</th>
              <th className="py-2.5 px-3">Mode</th>
              <th className="py-2.5 px-3">Stage</th>
              <th className="py-2.5 px-3 text-right">Tokens</th>
              <th className="py-2.5 px-3 text-right">Citation Cov</th>
              <th className="py-2.5 px-3 text-right">Action</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr
                key={r.run_id}
                className="border-b border-slate-800/60 hover:bg-slate-800/30"
              >
                <td className="py-2.5 px-3 font-mono text-sky-300">{r.run_id}</td>
                <td className="py-2.5 px-3 text-slate-200 max-w-md truncate">
                  {r.query}
                </td>
                <td className="py-2.5 px-3">
                  {r.mode ? <StatusBadge value={r.mode} /> : "-"}
                </td>
                <td className="py-2.5 px-3">
                  <StatusBadge value={r.stage} />
                </td>
                <td className="py-2.5 px-3 text-right font-mono">
                  {r.total_tokens}
                </td>
                <td className="py-2.5 px-3 text-right font-mono">
                  {r.citation_coverage !== null && r.citation_coverage !== undefined
                    ? `${(r.citation_coverage * 100).toFixed(0)}%`
                    : "-"}
                </td>
                <td className="py-2.5 px-3 text-right">
                  <button
                    onClick={() => onOpenRun(r.run_id)}
                    className="px-2.5 py-1 rounded bg-sky-600/80 hover:bg-sky-500 text-white text-xs"
                  >
                    Inspect
                  </button>
                </td>
              </tr>
            ))}
            {runs.length === 0 && (
              <tr>
                <td colSpan={7} className="py-6 text-center text-slate-500">
                  No runs recorded yet. Launch one from the Playground!
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
