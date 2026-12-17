import React from "react";
import {
  BookOpen,
  CheckCircle2,
  Circle,
  Clock,
  Cpu,
  Database,
  FileText,
  Layers,
  Wrench,
} from "lucide-react";
import type { RunState, TraceEvent } from "../types";
import { StatusBadge } from "./StatusBadge";

interface ExecutionViewProps {
  state: RunState | null;
  events: TraceEvent[];
}

export const ExecutionView: React.FC<ExecutionViewProps> = ({ state, events }) => {
  const mode = state?.classification?.mode || state?.mode_override || "single";
  const stepEvents = events.filter(
    (e) =>
      e.component !== "lifecycle" &&
      (e.event_type === "trace" ||
        e.event_type === "skill_loaded" ||
        e.event_type === "plan_updated" ||
        e.event_type === "scratchpad_updated" ||
        e.event_type === "subagent_started" ||
        e.event_type === "subagent_finished")
  );

  return (
    <div className="space-y-4">
      {state?.classification && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Router Decision
              </span>
              <StatusBadge value={state.classification.mode} />
              <span className="text-xs text-slate-400">
                complexity: <strong className="text-slate-200">{state.classification.complexity}</strong> ({state.classification.source})
              </span>
            </div>
            <p className="text-xs text-slate-300">{state.classification.reasoning}</p>
          </div>
          <div className="text-xs text-slate-400">
            Sources collected: <strong className="text-slate-100">{Object.keys(state.sources || {}).length}</strong>
          </div>
        </div>
      )}

      {mode === "single" && state && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-1 space-y-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                <BookOpen className="w-4 h-4 text-teal-400" />
                Loaded Skills ({state.loaded_skills?.length || 0})
              </div>
              {state.loaded_skills && state.loaded_skills.length > 0 ? (
                <div className="flex flex-wrap gap-1.5">
                  {state.loaded_skills.map((s) => (
                    <span
                      key={s}
                      className="px-2.5 py-1 rounded-md bg-teal-500/15 border border-teal-500/30 text-teal-300 text-xs font-mono"
                    >
                      {s}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-500">No skills loaded yet.</p>
              )}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                <CheckCircle2 className="w-4 h-4 text-sky-400" />
                Agent Plan ({state.agent_plan?.length || 0})
              </div>
              {state.agent_plan && state.agent_plan.length > 0 ? (
                <ul className="space-y-2">
                  {state.agent_plan.map((step) => (
                    <li key={step.id} className="flex items-start gap-2 text-xs">
                      {step.status === "done" ? (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                      ) : step.status === "in_progress" ? (
                        <Clock className="w-3.5 h-3.5 text-sky-400 shrink-0 mt-0.5" />
                      ) : (
                        <Circle className="w-3.5 h-3.5 text-slate-500 shrink-0 mt-0.5" />
                      )}
                      <div>
                        <span className="text-slate-200">{step.task}</span>
                        {step.notes && (
                          <p className="text-slate-400 text-[11px]">{step.notes}</p>
                        )}
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">No plan steps created yet.</p>
              )}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                <FileText className="w-4 h-4 text-amber-400" />
                Scratchpad ({Object.keys(state.scratchpad || {}).length})
              </div>
              {state.scratchpad && Object.keys(state.scratchpad).length > 0 ? (
                <div className="space-y-2">
                  {Object.entries(state.scratchpad).map(([key, val]) => (
                    <div
                      key={key}
                      className="rounded-lg bg-slate-950 border border-slate-800 p-2"
                    >
                      <div className="text-[11px] font-mono text-amber-300 mb-0.5">
                        {key}
                      </div>
                      <p className="text-xs text-slate-300 whitespace-pre-wrap">
                        {val}
                      </p>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-500">Scratchpad empty.</p>
              )}
            </div>
          </div>

          <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
              <Wrench className="w-4 h-4 text-indigo-400" />
              Single-Agent ReAct & Tool Execution Feed
            </div>
            {state.single_agent_history && state.single_agent_history.length > 0 ? (
              <div className="space-y-2 max-h-[420px] overflow-auto pr-1">
                {state.single_agent_history.map((obs, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg bg-slate-950 border border-slate-800 p-2.5 text-xs text-slate-300 font-mono whitespace-pre-wrap"
                  >
                    <span className="text-slate-500 mr-2">#{idx + 1}</span>
                    {obs}
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Waiting for single-agent steps...
              </p>
            )}
          </div>
        </div>
      )}

      {mode === "agentic" && state && (
        <div className="space-y-4">
          {state.recalled_knowledge && state.recalled_knowledge.length > 0 && (
            <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-3.5">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-300 mb-2">
                <Database className="w-4 h-4" />
                Recalled Cross-Run Knowledge ({state.recalled_knowledge.length})
              </div>
              <div className="space-y-1.5">
                {state.recalled_knowledge.map((k) => (
                  <div key={k.entry_id} className="text-xs text-slate-300">
                    <span className="text-cyan-300 font-medium">• {k.claim}</span>{" "}
                    <span className="text-slate-500">
                      ({k.source_title || k.source_url}, conf={k.confidence.toFixed(2)})
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {state.rounds && state.rounds.length > 0 ? (
            state.rounds.map((rnd) => (
              <div
                key={rnd.round_idx}
                className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-purple-400" />
                    <h4 className="text-sm font-semibold text-slate-100">
                      Round {rnd.round_idx + 1}
                    </h4>
                    <span className="text-xs text-slate-400">
                      {rnd.briefs.length} subagent(s)
                    </span>
                  </div>
                  {rnd.assessment && (
                    <div className="flex items-center gap-2 text-xs">
                      <StatusBadge
                        value={rnd.assessment.sufficient ? "done" : "in_progress"}
                        label={
                          rnd.assessment.sufficient
                            ? `Sufficient (${(rnd.assessment.coverage_score * 100).toFixed(0)}%)`
                            : `More Evidence Needed (${(rnd.assessment.coverage_score * 100).toFixed(0)}%)`
                        }
                      />
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                  {rnd.briefs.map((brief) => {
                    const finding = rnd.findings.find(
                      (f) => f.brief_id === brief.brief_id
                    );
                    return (
                      <div
                        key={brief.brief_id}
                        className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-2"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-mono text-purple-300">
                            {brief.brief_id}
                          </span>
                          <StatusBadge
                            value={finding ? finding.status : "in_progress"}
                          />
                        </div>
                        <p className="text-xs font-medium text-slate-200">
                          {brief.objective}
                        </p>
                        {finding ? (
                          <>
                            <p className="text-xs text-slate-400 line-clamp-3">
                              {finding.summary}
                            </p>
                            <div className="flex items-center gap-3 text-[11px] text-slate-400 pt-1 border-t border-slate-800/80">
                              <span>Sources: {finding.sources.length}</span>
                              <span>Claims: {finding.claims.length}</span>
                            </div>
                          </>
                        ) : (
                          <p className="text-xs text-slate-500 italic">
                            Executing subagent loop...
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>

                {rnd.assessment && (
                  <div className="rounded-lg bg-slate-950 border border-slate-800 p-2.5 text-xs text-slate-300">
                    <strong className="text-slate-200">Assessment: </strong>
                    {rnd.assessment.rationale}
                    {rnd.assessment.gaps.length > 0 && (
                      <span className="block mt-1 text-amber-300/90">
                        Gaps: {rnd.assessment.gaps.join("; ")}
                      </span>
                    )}
                  </div>
                )}
              </div>
            ))
          ) : (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-400">
              Planning orchestrator round...
            </div>
          )}
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
          <Cpu className="w-4 h-4 text-emerald-400" />
          Live Event Stream ({stepEvents.length})
        </div>
        <div className="max-h-56 overflow-auto space-y-1 font-mono text-xs">
          {stepEvents.slice(-40).map((evt) => (
            <div
              key={evt.event_id}
              className="flex flex-wrap items-center gap-2 py-1 px-2 rounded bg-slate-950/70 border border-slate-800/60"
            >
              <span className="text-slate-500">
                {new Date(evt.timestamp).toLocaleTimeString()}
              </span>
              <span className="text-sky-300">{evt.component}</span>
              <span className="text-slate-200">{evt.step_name}</span>
              {evt.agent_id !== "main" && (
                <span className="text-purple-300">[{evt.agent_id}]</span>
              )}
              <StatusBadge value={evt.status} />
              {evt.total_tokens > 0 && (
                <span className="text-slate-400">{evt.total_tokens} tok</span>
              )}
              {evt.cache_hit !== null && evt.cache_hit !== undefined && (
                <span
                  className={
                    evt.cache_hit ? "text-emerald-400" : "text-slate-500"
                  }
                >
                  {evt.cache_hit ? "CACHE HIT" : "live"}
                </span>
              )}
              <span className="text-slate-500 ml-auto">
                {evt.latency_ms.toFixed(1)} ms
              </span>
            </div>
          ))}
          {stepEvents.length === 0 && (
            <div className="text-slate-500 py-2">No events emitted yet.</div>
          )}
        </div>
      </div>
    </div>
  );
};
