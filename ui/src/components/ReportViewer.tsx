import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CheckCircle2, ExternalLink, FileCheck2, Link2 } from "lucide-react";
import type { FinalReport } from "../types";
import { StatusBadge } from "./StatusBadge";

export const ReportViewer: React.FC<{ report: FinalReport }> = ({ report }) => {
  const covPct = Math.round(report.citation_coverage * 100);

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-slate-100">{report.title}</h3>
          <div className="flex flex-wrap items-center gap-2 mt-1 text-xs text-slate-400">
            <StatusBadge value={report.mode} />
            <StatusBadge value={report.status} />
            <span>{report.sources.length} sources</span>
            <span>{report.citations.length} verified citations</span>
            <span>{report.usage.total_tokens} tokens</span>
          </div>
        </div>
        <div className="min-w-[180px]">
          <div className="flex items-center justify-between text-xs mb-1">
            <span className="text-slate-400">Citation Coverage</span>
            <span className="font-semibold text-emerald-300">{covPct}%</span>
          </div>
          <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
            <div
              className={`h-full ${
                covPct >= 80
                  ? "bg-emerald-500"
                  : covPct >= 50
                  ? "bg-amber-500"
                  : "bg-rose-500"
              }`}
              style={{ width: `${covPct}%` }}
            />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5 prose-dark">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>
            {report.markdown}
          </ReactMarkdown>
        </div>

        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              <Link2 className="w-4 h-4 text-sky-400" />
              Verified Citations ({report.citations.length})
            </div>
            {report.citations.length > 0 ? (
              <div className="space-y-2 max-h-72 overflow-auto pr-1">
                {report.citations.map((c) => (
                  <a
                    key={c.source_id}
                    href={c.url}
                    target="_blank"
                    rel="noreferrer"
                    className="block rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 hover:border-sky-500/40 transition"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-mono text-sky-300">
                        [{c.citation_number}] {c.source_id}
                      </span>
                      <ExternalLink className="w-3 h-3 text-slate-500" />
                    </div>
                    <div className="text-xs font-medium text-slate-200 mt-0.5 line-clamp-1">
                      {c.title}
                    </div>
                    {c.supporting_excerpt && (
                      <p className="text-[11px] text-slate-400 mt-1 line-clamp-2">
                        {c.supporting_excerpt}
                      </p>
                    )}
                  </a>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No verified citations.</p>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              <FileCheck2 className="w-4 h-4 text-emerald-400" />
              Claim Grounding Checks ({report.claim_checks.length})
            </div>
            {report.claim_checks.length > 0 ? (
              <div className="space-y-2 max-h-72 overflow-auto pr-1">
                {report.claim_checks.map((chk, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 space-y-1 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <StatusBadge value={chk.status} />
                      <span className="font-mono text-[11px] text-slate-400">
                        {chk.source_ids.join(", ") || "no source"}
                      </span>
                    </div>
                    <p className="text-slate-200">{chk.claim}</p>
                    {chk.note && (
                      <p className="text-[11px] text-slate-400">{chk.note}</p>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <CheckCircle2 className="w-4 h-4" />
                No explicit claim checks recorded.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
