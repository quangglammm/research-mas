import React, { useEffect, useState } from "react";
import { BookOpen, Wrench } from "lucide-react";
import { api } from "../api/client";
import type { SkillInfo, ToolsCatalogResponse } from "../types";
import { StatusBadge } from "./StatusBadge";

export const SkillsToolsView: React.FC = () => {
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [catalog, setCatalog] = useState<ToolsCatalogResponse | null>(null);
  const [selectedSkill, setSelectedSkill] = useState<SkillInfo | null>(null);

  useEffect(() => {
    void (async () => {
      const [s, t] = await Promise.all([api.listSkills(), api.listTools()]);
      setSkills(s);
      setCatalog(t);
      if (s.length > 0) setSelectedSkill(s[0]);
    })();
  }, []);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="space-y-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <BookOpen className="w-4 h-4 text-teal-400" />
            Progressive-Disclosure Skills ({skills.length})
          </div>
          {skills.map((s) => (
            <button
              key={s.name}
              onClick={() => setSelectedSkill(s)}
              className={`w-full text-left rounded-xl border p-3 transition ${
                selectedSkill?.name === s.name
                  ? "border-teal-500/60 bg-teal-950/20"
                  : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
              }`}
            >
              <div className="text-xs font-mono text-teal-300">{s.name}</div>
              <p className="text-xs text-slate-400 mt-1">{s.description}</p>
            </button>
          ))}
        </div>

        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          {selectedSkill ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
                <div>
                  <h3 className="text-sm font-semibold text-teal-300 font-mono">
                    {selectedSkill.name}
                  </h3>
                  <p className="text-xs text-slate-400">
                    {selectedSkill.description}
                  </p>
                </div>
                <div className="flex gap-1.5">
                  {selectedSkill.tags.map((t) => (
                    <span
                      key={t}
                      className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[11px]"
                    >
                      {t}
                    </span>
                  ))}
                </div>
              </div>
              <pre className="text-xs text-slate-300 whitespace-pre-wrap font-mono leading-relaxed">
                {selectedSkill.instructions}
              </pre>
            </div>
          ) : (
            <p className="text-xs text-slate-500">Select a skill to inspect.</p>
          )}
        </div>
      </div>

      {catalog && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Wrench className="w-4 h-4 text-sky-400" />
            Registered Tools & Least-Privilege Role Policies ({catalog.tools.length})
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {catalog.tools.map((tool) => (
              <div
                key={tool.name}
                className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-2 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-sky-300 font-semibold">
                    {tool.name}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <StatusBadge value={tool.risk_level} />
                    {tool.cacheable && (
                      <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/30 text-[11px]">
                        cached
                      </span>
                    )}
                  </div>
                </div>
                <p className="text-slate-300">{tool.description}</p>
                <div className="flex flex-wrap gap-1 pt-1">
                  {tool.assigned_roles.map((r) => (
                    <span
                      key={r}
                      className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[11px] font-mono"
                    >
                      {r}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
