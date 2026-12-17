import React, { useEffect, useState } from "react";
import { Database, Search } from "lucide-react";
import { api } from "../api/client";
import type { KnowledgeEntry } from "../types";

export const KnowledgeView: React.FC = () => {
  const [query, setQuery] = useState("");
  const [total, setTotal] = useState(0);
  const [entries, setEntries] = useState<KnowledgeEntry[]>([]);

  const search = async (q: string) => {
    const res = await api.searchKnowledge(q, 30);
    setTotal(res.total_count);
    setEntries(res.entries);
  };

  useEffect(() => {
    void search("");
  }, []);

  return (
    <div className="space-y-4">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void search(query);
        }}
        className="flex gap-2"
      >
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search SQLite FTS5 cross-run knowledge (BM25)..."
          className="flex-1 rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm text-slate-100 placeholder-slate-500"
        />
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 text-sm font-medium text-white"
        >
          <Search className="w-4 h-4" /> Search
        </button>
      </form>

      <div className="flex items-center gap-2 text-xs text-slate-400">
        <Database className="w-4 h-4 text-cyan-400" />
        <span>
          Showing {entries.length} of {total} persisted knowledge entries
        </span>
      </div>

      <div className="space-y-2.5">
        {entries.map((entry) => (
          <div
            key={entry.entry_id}
            className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 space-y-1.5 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-medium text-slate-100">{entry.claim}</span>
              <span className="font-mono text-cyan-300">
                conf={entry.confidence.toFixed(2)}
              </span>
            </div>
            {entry.evidence && (
              <p className="text-slate-400">{entry.evidence}</p>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 pt-1">
              <a
                href={entry.source_url}
                target="_blank"
                rel="noreferrer"
                className="text-sky-400 hover:underline truncate max-w-lg"
              >
                {entry.source_title || entry.source_url}
              </a>
              <span className="font-mono">run: {entry.run_id}</span>
            </div>
          </div>
        ))}
        {entries.length === 0 && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-center text-xs text-slate-500">
            No matching entries found in knowledge store.
          </div>
        )}
      </div>
    </div>
  );
};
