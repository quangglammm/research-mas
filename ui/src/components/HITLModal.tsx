import React, { useEffect, useState } from "react";
import { AlertTriangle, Check, Edit3, FastForward, XCircle } from "lucide-react";
import type { HITLDecisionType, InterruptRequest, SubagentBrief } from "../types";
import { StatusBadge } from "./StatusBadge";

interface HITLModalProps {
  interrupt: InterruptRequest;
  onSubmit: (payload: {
    interrupt_id: string;
    decision: HITLDecisionType;
    feedback: string;
    modifications?: Record<string, unknown>;
  }) => Promise<void>;
}

export const HITLModal: React.FC<HITLModalProps> = ({ interrupt, onSubmit }) => {
  const [feedback, setFeedback] = useState("");
  const [subtasks, setSubtasks] = useState<SubagentBrief[]>([]);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    setFeedback("");
    const rawSubtasks = interrupt.payload?.subtasks;
    if (Array.isArray(rawSubtasks)) {
      setSubtasks(rawSubtasks as SubagentBrief[]);
    } else {
      setSubtasks([]);
    }
  }, [interrupt]);

  const handleDecision = async (decision: HITLDecisionType) => {
    setSubmitting(true);
    try {
      const modifications: Record<string, unknown> = {};
      if (decision === "modify" && subtasks.length > 0) {
        modifications.subtasks = subtasks;
      }
      await onSubmit({
        interrupt_id: interrupt.interrupt_id,
        decision,
        feedback,
        modifications,
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="rounded-xl border border-amber-500/40 bg-amber-950/20 p-4 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-5 h-5 text-amber-400" />
          <h3 className="text-sm font-semibold text-amber-200">
            Human-in-the-Loop Review Required
          </h3>
          <StatusBadge value="awaiting_human" label={interrupt.gate} />
        </div>
        <span className="text-xs font-mono text-slate-400">
          stage: {interrupt.stage} | id: {interrupt.interrupt_id}
        </span>
      </div>

      <p className="text-sm text-slate-200 mb-3">{interrupt.summary}</p>

      {subtasks.length > 0 && (
        <div className="mb-3 space-y-2">
          <div className="text-xs font-medium text-slate-400 uppercase tracking-wider">
            Planned Subagent Briefs (editable for Modify)
          </div>
          {subtasks.map((b, idx) => (
            <div
              key={b.brief_id || idx}
              className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 space-y-1.5"
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-mono text-sky-300">{b.brief_id}</span>
                <span>max_steps: {b.max_steps}</span>
              </div>
              <input
                type="text"
                value={b.objective}
                onChange={(e) => {
                  const next = [...subtasks];
                  next[idx] = { ...next[idx], objective: e.target.value };
                  setSubtasks(next);
                }}
                className="w-full rounded bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-amber-400"
              />
            </div>
          ))}
        </div>
      )}

      {subtasks.length === 0 &&
        interrupt.payload &&
        Object.keys(interrupt.payload).length > 0 && (
          <pre className="mb-3 max-h-48 overflow-auto rounded-lg bg-slate-950 border border-slate-800 p-2.5 text-xs text-slate-300 font-mono">
            {JSON.stringify(interrupt.payload, null, 2)}
          </pre>
        )}

      <div className="mb-3">
        <label className="block text-xs text-slate-400 mb-1">
          Optional Reviewer Guidance / Feedback
        </label>
        <input
          type="text"
          value={feedback}
          onChange={(e) => setFeedback(e.target.value)}
          placeholder="Add guidance, scope constraints, or rejection reason..."
          className="w-full rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-amber-400"
        />
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          disabled={submitting}
          onClick={() => handleDecision("approve")}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-medium text-white"
        >
          <Check className="w-3.5 h-3.5" /> Approve
        </button>
        <button
          disabled={submitting}
          onClick={() => handleDecision("modify")}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-medium text-white"
        >
          <Edit3 className="w-3.5 h-3.5" /> Modify & Continue
        </button>
        <button
          disabled={submitting}
          onClick={() => handleDecision("synthesize_now")}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-xs font-medium text-white"
        >
          <FastForward className="w-3.5 h-3.5" /> Synthesize Now
        </button>
        <button
          disabled={submitting}
          onClick={() => handleDecision("reject")}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-xs font-medium text-white"
        >
          <XCircle className="w-3.5 h-3.5" /> Reject
        </button>
      </div>
    </div>
  );
};
