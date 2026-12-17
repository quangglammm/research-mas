import React from "react";

const STATUS_STYLES: Record<string, string> = {
  completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  ok: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  supported: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  done: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  researching: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  in_progress: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  classified: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
  synthesized: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  cited: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
  awaiting_human: "bg-amber-500/20 text-amber-300 border-amber-500/40 animate-pulse",
  partial: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  partially_supported: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  partial_budget: "bg-orange-500/15 text-orange-300 border-orange-500/30",
  budget_exceeded: "bg-orange-500/15 text-orange-300 border-orange-500/30",
  sanitized: "bg-yellow-500/15 text-yellow-300 border-yellow-500/30",
  blocked: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  killed: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  failed: "bg-red-500/15 text-red-300 border-red-500/30",
  error: "bg-red-500/15 text-red-300 border-red-500/30",
  unsupported: "bg-red-500/15 text-red-300 border-red-500/30",
  single: "bg-teal-500/15 text-teal-300 border-teal-500/30",
  agentic: "bg-purple-500/15 text-purple-300 border-purple-500/30",
  auto: "bg-slate-700/60 text-slate-200 border-slate-600",
  pending: "bg-slate-800 text-slate-400 border-slate-700",
  skipped: "bg-slate-800 text-slate-400 border-slate-700",
};

export const StatusBadge: React.FC<{ value: string; label?: string }> = ({
  value,
  label,
}) => {
  const cls =
    STATUS_STYLES[value] ||
    "bg-slate-800 text-slate-300 border-slate-700";
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium border ${cls}`}
    >
      {label || value}
    </span>
  );
};
