"""Command-line interface for running, resuming, evaluating, and inspecting research-mas."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Sequence

from research_mas.config import AppConfig
from research_mas.control.kill_switch import clear_kill_file, write_kill_file
from research_mas.eval.harness import (
    EvalHarness,
    format_markdown_table,
    load_eval_cases,
)
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.observability.tracer import TraceLogger
from research_mas.runner import ResearchSystem


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _build_config(args: argparse.Namespace) -> AppConfig:
    config = AppConfig.from_env(
        use_mock=True if getattr(args, "mock", False) else None,
        data_dir=getattr(args, "data_dir", None),
    )
    if getattr(args, "max_tokens", None) is not None:
        config.control.max_total_tokens = int(args.max_tokens)
    if getattr(args, "max_rounds", None) is not None:
        config.control.max_rounds = int(args.max_rounds)
    if getattr(args, "max_subagents", None) is not None:
        config.control.max_total_subagents = int(args.max_subagents)
    if getattr(args, "no_guardrails", False):
        config.guardrails.enabled = False
    if getattr(args, "hitl", False):
        config.hitl.enabled = True
    if getattr(args, "hitl_mode", None) is not None:
        config.hitl.mode = args.hitl_mode
    if getattr(args, "hitl_gates", None):
        gates = [g.strip() for g in args.hitl_gates.split(",") if g.strip()]
        if gates:
            config.hitl.gates = gates  # type: ignore[assignment]
    config.storage.ensure_dirs()
    return config


async def _cmd_run(args: argparse.Namespace) -> int:
    config = _build_config(args)
    system = ResearchSystem(config)
    report = await system.run(
        args.query,
        mode_override=args.mode,
        run_id=args.run_id,
    )

    output_text = (
        f"# {report.title}\n\n"
        f"- **Run ID:** `{report.run_id}`\n"
        f"- **Mode:** `{report.mode}` | **Status:** `{report.status}`\n"
        f"- **Sources:** {len(report.sources)} | **Citation Coverage:** {report.citation_coverage * 100:.1f}%\n"
        f"- **Tokens:** {report.usage.total_tokens} | **Cost:** ${report.usage.cost_usd:.4f} | "
        f"**Latency:** {report.latency_ms:.1f} ms\n\n"
        f"{report.markdown}\n"
    )
    if report.status == "awaiting_human":
        output_text += (
            f"\n> **Action Required:** Run paused at HITL gate. Resume with:\n"
            f"> `research-mas resume {report.run_id} --decision approve`\n"
        )
    elif report.error:
        output_text += f"\n> **Notice:** {report.error}\n"

    print(output_text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        print(f"Saved report to {out_path}")

    return 0 if report.status in ("completed", "partial_budget", "awaiting_human") else 1


async def _cmd_resume(args: argparse.Namespace) -> int:
    config = _build_config(args)
    system = ResearchSystem(config)
    report = await system.resume(
        args.run_id,
        decision=getattr(args, "decision", None),
        feedback=getattr(args, "feedback", "") or "",
    )
    print(f"# {report.title}\n")
    print(f"Run ID: {report.run_id} | Mode: {report.mode} | Status: {report.status}")
    print(f"Tokens: {report.usage.total_tokens} | Sources: {len(report.sources)}\n")
    print(report.markdown)
    if report.status == "awaiting_human":
        print(
            f"\n> **Action Required:** Resume with `research-mas resume {report.run_id} --decision approve`"
        )
    return 0 if report.status in ("completed", "partial_budget", "awaiting_human") else 1


async def _cmd_eval(args: argparse.Namespace) -> int:
    config = _build_config(args)
    cases = load_eval_cases(Path(args.dataset))
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]

    harness = EvalHarness(
        system_factory=lambda: ResearchSystem(config),
        judge_factory=lambda: ResearchSystem(config).build_judge(),
        evals_dir=config.storage.evals_dir,
        traces_dir=config.storage.traces_dir,
    )
    eval_report = await harness.run(cases, arms=arms, use_judge=not args.no_judge)
    print(f"Eval ID: {eval_report.eval_id}")
    print(f"Artifact: {config.storage.evals_dir / f'{eval_report.eval_id}.json'}\n")
    print(format_markdown_table(eval_report))
    if eval_report.failure_counts:
        print("\nFailure Counts:")
        print(json.dumps(eval_report.failure_counts, indent=2))
    return 0


def _cmd_inspect_trace(args: argparse.Namespace) -> int:
    config = _build_config(args)
    trace_path = config.storage.traces_dir / f"{args.run_id}.jsonl"
    if not trace_path.exists():
        print(f"Trace file not found: {trace_path}", file=sys.stderr)
        return 1

    events = TraceLogger.load_trace(trace_path)
    summary = TraceLogger.summarize_events(args.run_id, events)
    print(f"Trace Summary for {summary.run_id}")
    print(f"  Events:       {summary.total_events}")
    print(f"  LLM Calls:    {summary.total_llm_calls}")
    print(f"  Tool Calls:   {summary.total_tool_calls}")
    print(f"  Cache Hits:   {summary.cache_hits} ({summary.cache_hit_rate * 100:.1f}%)")
    print(
        f"  Tokens:       {summary.usage.total_tokens} "
        f"(in={summary.usage.input_tokens}, out={summary.usage.output_tokens})"
    )
    print(f"  Cost (USD):   ${summary.usage.cost_usd:.6f}")
    print(f"  Latency (ms): {summary.total_latency_ms:.1f}")
    if summary.by_component:
        print("  By Component:")
        for comp, stats in summary.by_component.items():
            print(f"    - {comp}: {stats}")
    if summary.errors:
        print("  Errors:")
        for err in summary.errors:
            print(f"    - {err}")
    return 0


async def _cmd_knowledge_search(args: argparse.Namespace) -> int:
    config = _build_config(args)
    store = KnowledgeStore(config.storage.knowledge_db_path)
    await store.initialize()
    entries = await store.search(args.query, limit=args.limit)
    if not entries:
        print("No matching knowledge entries found.")
        return 0
    for idx, entry in enumerate(entries, start=1):
        print(
            f"[{idx}] {entry.claim} (confidence={entry.confidence:.2f}, run={entry.run_id})"
        )
        if entry.evidence:
            print(f"    Evidence: {entry.evidence}")
        print(
            f"    Source:   {entry.source_title or entry.source_url} ({entry.source_url})"
        )
    return 0


def _cmd_kill(args: argparse.Namespace) -> int:
    config = _build_config(args)
    target = (
        config.storage.data_dir / f"KILL_{args.run_id}"
        if args.run_id
        else config.storage.global_kill_file
    )
    if args.clear:
        existed = clear_kill_file(target)
        print(f"{'Cleared' if existed else 'No'} kill file at {target}")
    else:
        write_kill_file(target, reason=args.reason)
        print(f"Wrote kill file at {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="research-mas",
        description="Bounded multi-agent research system CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir", type=Path, default=None, help="Override data directory"
    )
    common.add_argument(
        "--mock",
        action="store_true",
        help="Use offline MockLLMClient and MockSearch/Fetch",
    )

    p_run = sub.add_parser("run", parents=[common], help="Run a new research query")
    p_run.add_argument("query", help="Research question to investigate")
    p_run.add_argument(
        "--mode",
        choices=["single", "agentic"],
        default=None,
        help="Override classifier mode",
    )
    p_run.add_argument("--run-id", default=None, help="Optional explicit run ID")
    p_run.add_argument(
        "--max-tokens", type=int, default=None, help="Override max total tokens"
    )
    p_run.add_argument(
        "--max-rounds", type=int, default=None, help="Override max orchestrator rounds"
    )
    p_run.add_argument(
        "--max-subagents", type=int, default=None, help="Override max total subagents"
    )
    p_run.add_argument(
        "--out", type=Path, default=None, help="Write report markdown to file"
    )
    p_run.add_argument(
        "--hitl",
        action="store_true",
        help="Enable Human-in-the-Loop review gates (default OFF)",
    )
    p_run.add_argument(
        "--hitl-mode",
        choices=["interactive", "checkpoint"],
        default=None,
        help="HITL interaction mode",
    )
    p_run.add_argument(
        "--hitl-gates",
        default=None,
        help="Comma-separated HITL gates (e.g. plan_approval,round_escalation,high_risk_tool)",
    )
    p_run.add_argument(
        "--no-guardrails",
        action="store_true",
        help="Disable middleware guardrails for this run",
    )

    p_resume = sub.add_parser(
        "resume", parents=[common], help="Resume a checkpointed run"
    )
    p_resume.add_argument("run_id", help="Run ID to resume")
    p_resume.add_argument(
        "--decision",
        choices=["approve", "reject", "modify", "synthesize_now"],
        default=None,
        help="HITL decision when resuming a run in awaiting_human stage",
    )
    p_resume.add_argument(
        "--feedback",
        default="",
        help="Optional guidance or reason passed with --decision",
    )
    p_resume.add_argument(
        "--hitl",
        action="store_true",
        help="Enable Human-in-the-Loop review gates during resumed execution",
    )
    p_resume.add_argument(
        "--hitl-mode",
        choices=["interactive", "checkpoint"],
        default=None,
        help="HITL interaction mode during resumed execution",
    )
    p_resume.add_argument(
        "--hitl-gates",
        default=None,
        help="Comma-separated HITL gates during resumed execution",
    )

    p_eval = sub.add_parser(
        "eval", parents=[common], help="Run multi-arm ablation benchmark"
    )
    p_eval.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/sample_benchmark.json"),
        help="Path to EvalCase JSON/JSONL",
    )
    p_eval.add_argument(
        "--arms",
        default="auto,single,agentic",
        help="Comma-separated arms to compare",
    )
    p_eval.add_argument("--no-judge", action="store_true", help="Skip LLMJudge scoring")

    p_trace = sub.add_parser(
        "inspect-trace", parents=[common], help="Inspect trace summary for a run"
    )
    p_trace.add_argument("run_id", help="Run ID whose JSONL trace to summarize")

    p_ks = sub.add_parser(
        "knowledge-search",
        parents=[common],
        help="Query cross-run FTS5 knowledge store",
    )
    p_ks.add_argument("query", help="Search query")
    p_ks.add_argument("--limit", type=int, default=5, help="Max results to return")

    p_kill = sub.add_parser(
        "kill", parents=[common], help="Create or clear a kill switch sentinel file"
    )
    p_kill.add_argument(
        "--run-id", default=None, help="Target a specific run ID instead of global kill"
    )
    p_kill.add_argument(
        "--clear", action="store_true", help="Clear an existing kill file"
    )
    p_kill.add_argument(
        "--reason", default="Killed via CLI", help="Reason message written to kill file"
    )

    p_serve = sub.add_parser(
        "serve", parents=[common], help="Start FastAPI server for the interactive UI and trace API"
    )
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")

    return parser


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from research_mas.api.app import create_app

    config = _build_config(args)
    application = create_app(config)
    uvicorn.run(application, host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "resume":
        return asyncio.run(_cmd_resume(args))
    if args.command == "eval":
        return asyncio.run(_cmd_eval(args))
    if args.command == "inspect-trace":
        return _cmd_inspect_trace(args)
    if args.command == "knowledge-search":
        return asyncio.run(_cmd_knowledge_search(args))
    if args.command == "kill":
        return _cmd_kill(args)
    if args.command == "serve":
        return _cmd_serve(args)

    parser.print_help()
    return 2
