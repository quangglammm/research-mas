import React, { useEffect, useState } from "react";
import {
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  History,
  PlayCircle,
} from "lucide-react";
import { api } from "./api/client";
import { EvalsView } from "./components/EvalsView";
import { KnowledgeView } from "./components/KnowledgeView";
import { Playground } from "./components/Playground";
import { RunsHistoryView } from "./components/RunsHistoryView";
import { SkillsToolsView } from "./components/SkillsToolsView";

type TabId = "playground" | "runs" | "skills" | "knowledge" | "evals";

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("playground");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [defaultUseMock, setDefaultUseMock] = useState<boolean>(true);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const h = await api.health();
        setDefaultUseMock(h.use_mock_default);
        setBackendOk(true);
      } catch {
        setBackendOk(false);
      }
    })();
  }, []);

  const navItems: { id: TabId; label: string; icon: React.ReactNode }[] = [
    {
      id: "playground",
      label: "Playground",
      icon: <PlayCircle className="w-4 h-4" />,
    },
    {
      id: "runs",
      label: "Runs & Traces",
      icon: <History className="w-4 h-4" />,
    },
    {
      id: "skills",
      label: "Skills & Tools",
      icon: <BookOpen className="w-4 h-4" />,
    },
    {
      id: "knowledge",
      label: "Knowledge Store",
      icon: <Database className="w-4 h-4" />,
    },
    {
      id: "evals",
      label: "Evals",
      icon: <BarChart3 className="w-4 h-4" />,
    },
  ];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-sky-500/20 border border-sky-500/40 flex items-center justify-center">
              <Cpu className="w-4 h-4 text-sky-400" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-slate-100">
                research-mas
              </div>
              <div className="text-[11px] text-slate-400">
                Standalone Single Agent + Agentic MAS Console
              </div>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1">
            {navItems.map((item) => (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                  tab === item.id
                    ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-900 border border-transparent"
                }`}
              >
                {item.icon}
                {item.label}
              </button>
            ))}
          </nav>

          <div className="text-xs flex items-center gap-1.5">
            <span
              className={`w-2 h-2 rounded-full ${
                backendOk === true
                  ? "bg-emerald-400"
                  : backendOk === false
                  ? "bg-rose-400"
                  : "bg-slate-500"
              }`}
            />
            <span className="text-slate-400">
              {backendOk === true
                ? "API connected"
                : backendOk === false
                ? "API unreachable"
                : "Connecting..."}
            </span>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6">
        {tab === "playground" && (
          <Playground
            selectedRunId={selectedRunId}
            onSelectRunId={setSelectedRunId}
            defaultUseMock={defaultUseMock}
          />
        )}
        {tab === "runs" && (
          <RunsHistoryView
            onOpenRun={(rid) => {
              setSelectedRunId(rid);
              setTab("playground");
            }}
          />
        )}
        {tab === "skills" && <SkillsToolsView />}
        {tab === "knowledge" && <KnowledgeView />}
        {tab === "evals" && <EvalsView />}
      </main>
    </div>
  );
};
