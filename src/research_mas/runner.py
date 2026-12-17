"""Top-level ResearchSystem coordinator wiring agents, tools, control, and memory."""

from __future__ import annotations

import time
from typing import Any

from research_mas.agents.citation import CitationAgent
from research_mas.agents.classifier import QueryClassifier
from research_mas.agents.orchestrator import OrchestratorArm
from research_mas.agents.pipeline import FixedFanOutPipelineArm
from research_mas.agents.single_agent import SingleAgentArm
from research_mas.agents.subagent import SearchSubagent
from research_mas.agents.synthesizer import AnswerSynthesizer
from research_mas.config import AppConfig
from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitch, KillSwitchError
from research_mas.eval.judge import LLMJudge
from research_mas.hitl.manager import (
    HITLManager,
    HumanInterruptError,
    HumanReviewHandler,
)
from research_mas.llm.client import LangChainOpenAIClient, LLMClient, MockLLMClient
from research_mas.memory.checkpoint import CheckpointStore
from research_mas.memory.knowledge_store import KnowledgeStore
from research_mas.middleware import (
    GuardrailViolationError,
    MiddlewarePipeline,
    SSRFAndDomainGuardMiddleware,
    build_default_middleware_pipeline,
    redact_pii,
)
from research_mas.observability.tracer import TraceLogger
from research_mas.schemas import (
    AnswerDraft,
    CitationItem,
    ExecutionMode,
    FinalReport,
    HITLDecisionType,
    HITLRecord,
    InterruptResponse,
    KnowledgeEntry,
    ResearchRequest,
    RunState,
    SourceDocument,
    SubagentFindings,
    new_id,
)
from research_mas.tools.builtins import (
    KnowledgeSearchTool,
    WebFetchTool,
    WebSearchTool,
)
from research_mas.tools.cache import DiskCache
from research_mas.tools.fetch import FetchBackend, HttpTrafilaturaFetcher, MockFetcher
from research_mas.tools.layer import ToolLayer
from research_mas.tools.registry import ToolPool
from research_mas.tools.search import (
    DuckDuckGoSearchBackend,
    MockSearchBackend,
    SearchBackend,
)


def _collect_findings(state: RunState) -> list[SubagentFindings]:
    """Extract all SubagentFindings collected so far from RunState."""
    if state.single_agent_findings is not None:
        return [state.single_agent_findings]
    return [finding for rnd in state.rounds for finding in rnd.findings]


def _build_fallback_draft(
    query: str,
    findings: list[SubagentFindings],
    sources: dict[str, SourceDocument],
    reason: str,
) -> AnswerDraft:
    """Create a deterministic best-effort AnswerDraft when budget stops synthesis."""
    bullets = [f"- **{f.objective}**: {f.summary}" for f in findings if f.summary]
    if not bullets and sources:
        bullets = [
            f"- [{sid}] {doc.title}: {doc.snippet}"
            for sid, doc in list(sources.items())[:5]
        ]
    body = (
        "\n".join(bullets)
        if bullets
        else "_Partial evidence gathered before budget limit._"
    )
    markdown = (
        f"## Partial Research Summary\n\n{body}\n\n_Note: Stopped early ({reason})._"
    )
    claims = [c.claim for f in findings for c in f.claims][:6]
    return AnswerDraft(
        title=f"Partial Research Report: {query[:80]}",
        executive_summary=f"Partial findings compiled prior to stopping: {reason}",
        draft_markdown=markdown,
        key_claims=claims,
        limitations=[reason],
    )


def _build_fallback_report(
    *,
    run_id: str,
    query: str,
    mode: ExecutionMode,
    draft: AnswerDraft,
    sources: dict[str, SourceDocument],
    usage: Any,
    latency_ms: float,
    status: str,
    error: str,
) -> FinalReport:
    """Build a deterministic FinalReport when citation step cannot run."""
    citations = [
        CitationItem(
            citation_number=idx,
            source_id=doc.source_id,
            url=doc.url,
            title=doc.title or doc.url,
            supporting_excerpt=(doc.snippet or doc.extracted_text or "")[:240],
        )
        for idx, doc in enumerate(list(sources.values())[:10], start=1)
    ]
    refs = (
        "\n".join(
            f"[{c.citation_number}] [{c.title}]({c.url}) ({c.source_id})"
            for c in citations
        )
        if citations
        else "_No verified external references._"
    )
    markdown = f"{draft.draft_markdown}\n\n## References\n\n{refs}"
    return FinalReport(
        run_id=run_id,
        query=query,
        mode=mode,
        title=draft.title,
        markdown=markdown,
        citations=citations,
        claim_checks=[],
        unsupported_claims=[],
        citation_coverage=0.0,
        sources=list(sources.values()),
        usage=usage,
        latency_ms=latency_ms,
        status=status,  # type: ignore[arg-type]
        error=error,
    )


def _extract_knowledge_entries(
    state: RunState,
    findings: list[SubagentFindings],
) -> list[KnowledgeEntry]:
    """Convert verified high-confidence findings into cross-run KnowledgeEntry items."""
    by_url = {doc.url: doc for doc in state.sources.values()}
    entries: list[KnowledgeEntry] = []

    for finding in findings:
        if finding.status == "failed":
            continue
        for claim in finding.claims:
            if claim.confidence < 0.6 or not claim.claim.strip():
                continue
            target_urls = claim.source_urls or [doc.url for doc in finding.sources[:1]]
            if not target_urls:
                continue
            primary_url = target_urls[0]
            doc = by_url.get(primary_url)
            entries.append(
                KnowledgeEntry(
                    run_id=state.run_id,
                    query=state.query,
                    claim=claim.claim.strip(),
                    evidence=claim.evidence.strip() or finding.summary[:300],
                    source_url=primary_url,
                    source_title=doc.title if doc else "",
                    confidence=claim.confidence,
                )
            )
    return entries


class ResearchSystem:
    """End-to-end multi-agent research coordinator supporting run, resume, and memory."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        llm: LLMClient | None = None,
        search_backend: SearchBackend | None = None,
        fetch_backend: FetchBackend | None = None,
        tool_pool: ToolPool | None = None,
        middleware: MiddlewarePipeline | None = None,
        hitl_handler: HumanReviewHandler | None = None,
    ) -> None:
        self.config = config or AppConfig.from_env()
        self.config.storage.ensure_dirs()

        self.llm: LLMClient = llm or (
            MockLLMClient()
            if self.config.use_mock
            else LangChainOpenAIClient(
                self.config.models,
                timeout_s=self.config.control.llm_timeout_s,
            )
        )
        self.search_backend: SearchBackend = search_backend or (
            MockSearchBackend() if self.config.use_mock else DuckDuckGoSearchBackend()
        )
        if fetch_backend is not None:
            self.fetch_backend: FetchBackend = fetch_backend
        elif self.config.use_mock:
            self.fetch_backend = MockFetcher()
        else:
            url_validator = None
            if (
                self.config.guardrails.enabled
                and self.config.guardrails.enable_ssrf_guard
            ):
                ssrf_guard = SSRFAndDomainGuardMiddleware(
                    blocked_domains=self.config.guardrails.blocked_domains,
                    allow_mock_local=self.config.use_mock,
                )

                async def _validate_redirect_url(target_url: str) -> None:
                    reason = await ssrf_guard.validate_url(target_url)
                    if reason is not None:
                        raise GuardrailViolationError(
                            reason,
                            rule="ssrf_or_blocked_domain",
                            stage="http_redirect",
                        )

                url_validator = _validate_redirect_url

            self.fetch_backend = HttpTrafilaturaFetcher(
                timeout_s=min(12.0, self.config.control.tool_timeout_s),
                url_validator=url_validator,
            )

        self.cache = DiskCache(
            self.config.storage.cache_db_path,
            default_ttl_s=self.config.storage.cache_ttl_seconds,
        )
        self.checkpoints = CheckpointStore(self.config.storage.checkpoints_dir)
        self.knowledge_store = KnowledgeStore(self.config.storage.knowledge_db_path)
        self.tool_pool = tool_pool
        self.middleware = middleware
        self.hitl_handler = hitl_handler

    def build_judge(self, run_id: str | None = None) -> LLMJudge:
        """Create an LLMJudge instance wired to a fresh ControlLayer and TraceLogger."""
        rid = run_id or new_id("judge")
        tracer = TraceLogger(rid, self.config.storage.traces_dir)
        control = ControlLayer(self.config.control, tracer)
        return LLMJudge(self.llm, control)

    def _build_runtime(self, state: RunState) -> dict[str, Any]:
        tracer = TraceLogger(state.run_id, self.config.storage.traces_dir)
        run_kill_file = self.config.storage.data_dir / f"KILL_{state.run_id}"
        kill_switch = KillSwitch(
            global_kill_file=self.config.storage.global_kill_file,
            run_kill_file=run_kill_file,
        )
        kill_switch.install_signal_handlers()

        control = ControlLayer(self.config.control, tracer, kill_switch=kill_switch)
        if state.usage.total_tokens > 0 or state.subagents_spawned > 0:
            control.restore_state(
                usage=state.usage,
                subagents_spawned=state.subagents_spawned,
            )

        hitl = HITLManager(
            self.config.hitl,
            handler=self.hitl_handler,
            control=control,
            tracer=tracer,
        )
        if self.middleware is not None:
            middleware = self.middleware.with_runtime(tracer=tracer, hitl=hitl)
        else:
            middleware = build_default_middleware_pipeline(
                self.config,
                tracer=tracer,
                hitl=hitl,
                llm=self.llm,
                control=control,
            )
        control.middleware = middleware

        tools = ToolLayer(
            self.search_backend,
            self.fetch_backend,
            self.cache,
            control,
            tracer,
            fetch_max_chars=self.config.storage.fetch_max_chars,
        )

        pool = ToolPool()
        if self.tool_pool is not None:
            for custom_tool in self.tool_pool.list_tools():
                pool.register(custom_tool)
        for builtin_tool in (
            WebSearchTool(tools),
            WebFetchTool(tools),
            KnowledgeSearchTool(self.knowledge_store, control),
        ):
            if not pool.has(builtin_tool.name):
                pool.register(builtin_tool)

        policies = self.config.tools.agent_tool_policies
        single_policy = [
            name
            for name in policies.get(
                "single_agent", ["web_search", "web_fetch", "knowledge_search"]
            )
            if pool.has(name)
        ]
        subagent_policy = [
            name
            for name in policies.get("search_subagent", ["web_search", "web_fetch"])
            if pool.has(name)
        ]
        single_belt = pool.bind(
            "single_agent",
            single_policy,
            control=control,
            tracer=tracer,
            middleware=middleware,
            hitl=hitl,
        )
        subagent_belt = pool.bind(
            "search_subagent",
            subagent_policy,
            control=control,
            tracer=tracer,
            middleware=middleware,
            hitl=hitl,
        )

        classifier = QueryClassifier(self.llm, control, tracer)
        subagent = SearchSubagent(
            self.llm, tools, control, tool_belt=subagent_belt
        )
        single_arm = SingleAgentArm(
            self.llm, tools, control, self.checkpoints, tool_belt=single_belt
        )
        pipeline_arm = FixedFanOutPipelineArm(
            self.llm,
            subagent,
            control,
            self.checkpoints,
            hitl=hitl,
            available_worker_tools=subagent_belt.allowed_names(),
        )
        orchestrator_arm = OrchestratorArm(
            self.llm,
            subagent,
            control,
            self.checkpoints,
            self.knowledge_store,
            hitl=hitl,
            available_worker_tools=subagent_belt.allowed_names(),
        )
        synthesizer = AnswerSynthesizer(self.llm, control)
        citation_agent = CitationAgent(self.llm, control)

        return {
            "tracer": tracer,
            "control": control,
            "hitl": hitl,
            "middleware": middleware,
            "tool_pool": pool,
            "tools": tools,
            "classifier": classifier,
            "single_arm": single_arm,
            "pipeline_arm": pipeline_arm,
            "orchestrator_arm": orchestrator_arm,
            "synthesizer": synthesizer,
            "citation_agent": citation_agent,
        }

    async def run(
        self,
        query: str,
        *,
        mode_override: ExecutionMode | None = None,
        run_id: str | None = None,
    ) -> FinalReport:
        """Execute a new research run from scratch and return the cited FinalReport."""
        req = (
            ResearchRequest(query=query, mode_override=mode_override, run_id=run_id)
            if run_id is not None
            else ResearchRequest(query=query, mode_override=mode_override)
        )
        state = RunState(
            run_id=req.run_id,
            query=req.query,
            mode_override=req.mode_override,
        )
        return await self._execute_state(state)

    async def resume(
        self,
        run_id: str,
        *,
        decision: HITLDecisionType | None = None,
        feedback: str = "",
        modifications: dict[str, Any] | None = None,
    ) -> FinalReport:
        """Load a saved checkpoint by run_id and resume execution from the last stage."""
        state = self.checkpoints.load(run_id)
        if state.stage == "completed" and state.report is not None:
            return state.report
        if state.stage == "blocked":
            raise GuardrailViolationError(
                state.error or "Run was previously blocked by a guardrail.",
                rule="checkpoint_blocked",
                stage="resume",
            )
        if state.stage == "awaiting_human" and state.pending_interrupt is not None:
            pending = state.pending_interrupt
            if decision is None:
                if self.hitl_handler is None and self.config.hitl.mode != "interactive":
                    raise ValueError(
                        f"Run {run_id!r} is awaiting human review at gate {pending.gate!r}; "
                        "provide decision='approve'|'reject'|'modify'|'synthesize_now'."
                    )
                if self.hitl_handler is not None:
                    resp = await self.hitl_handler.review(pending)
                    decision = resp.decision
                    feedback = resp.feedback or feedback
                    modifications = resp.modifications or modifications
            if decision is not None:
                state.hitl_history.append(
                    HITLRecord(
                        request=pending,
                        response=InterruptResponse(
                            interrupt_id=pending.interrupt_id,
                            decision=decision,
                            feedback=feedback,
                            modifications=dict(modifications or {}),
                        ),
                    )
                )
                if feedback.strip():
                    state.human_feedback.append(feedback.strip())
                state.pending_interrupt = None
                state.error = None
                if pending.stage.startswith("middleware:before_run") or state.classification is None:
                    state.stage = "init"
                elif pending.gate == "low_citation" and state.report is not None:
                    state.stage = "cited"
                else:
                    state.stage = "researching"
                self.checkpoints.save(state)
        if state.stage in ("killed", "failed"):
            state.error = None
        return await self._execute_state(state)

    async def _execute_state(self, state: RunState) -> FinalReport:
        t0 = time.perf_counter()
        await self.knowledge_store.initialize()
        rt = self._build_runtime(state)
        control: ControlLayer = rt["control"]
        hitl: HITLManager = rt["hitl"]
        middleware: MiddlewarePipeline = rt["middleware"]
        classifier: QueryClassifier = rt["classifier"]
        synthesizer: AnswerSynthesizer = rt["synthesizer"]
        citation_agent: CitationAgent = rt["citation_agent"]

        mode: ExecutionMode = state.mode_override or "single"
        budget_hit = False
        budget_reason = ""

        try:
            # 0. Input Guardrail Middleware (persist initial checkpoint only after redaction)
            if state.stage == "init":
                guarded_query = await middleware.run_before_run(state.query, state)
                state.query = guarded_query
                self.checkpoints.save(state)

            # 1. Classify / Mode Override
            if state.classification is None:
                req = ResearchRequest(
                    query=state.query,
                    run_id=state.run_id,
                    mode_override=state.mode_override,
                )
                state.classification = await classifier.classify(req)
                state.stage = "classified"
                state.usage = control.budget.snapshot()
                self.checkpoints.save(state)

            mode = state.classification.mode

            # 2. Research Arm Execution
            if state.draft is None and state.stage in (
                "init",
                "classified",
                "researching",
                "killed",
                "failed",
            ):
                state.stage = "researching"
                self.checkpoints.save(state)

                if mode == "single":
                    findings = await rt["single_arm"].run(state)
                elif mode == "pipeline":
                    findings = await rt["pipeline_arm"].run(state)
                else:
                    findings = await rt["orchestrator_arm"].run(state)

                if any(f.status == "budget_stopped" for f in findings):
                    budget_hit = True
                    budget_reason = "Research arm reached token or cost budget limit."
            else:
                findings = _collect_findings(state)

            # 3. Synthesis
            if state.draft is None:
                try:
                    state.draft = await synthesizer.synthesize(
                        state.query,
                        mode,
                        findings,
                        state.sources,
                        state.recalled_knowledge,
                    )
                except BudgetExceededError as exc:
                    budget_hit = True
                    budget_reason = str(exc)
                    state.draft = _build_fallback_draft(
                        state.query, findings, state.sources, budget_reason
                    )
                state.stage = "synthesized"
                state.usage = control.budget.snapshot()
                self.checkpoints.save(state)

            # 4. Post-Synthesis Citation Verification
            if state.report is None:
                preferred_urls = {
                    url
                    for finding in findings
                    for claim in finding.claims
                    for url in claim.source_urls
                }
                try:
                    report = await citation_agent.cite(
                        state.run_id,
                        state.query,
                        mode,
                        state.draft,
                        state.sources,
                        preferred_urls=preferred_urls,
                    )
                except BudgetExceededError as exc:
                    budget_hit = True
                    budget_reason = str(exc)
                    report = _build_fallback_report(
                        run_id=state.run_id,
                        query=state.query,
                        mode=mode,
                        draft=state.draft,
                        sources=state.sources,
                        usage=control.budget.snapshot(),
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        status="partial_budget",
                        error=budget_reason,
                    )

                if budget_hit:
                    report.status = "partial_budget"
                    if not report.error and budget_reason:
                        report.error = budget_reason

                report.usage = control.budget.snapshot()
                report.latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                state.report = report
                state.stage = "cited"
                state.usage = report.usage
                self.checkpoints.save(state)

            assert state.report is not None
            if (
                hitl.find_resolved(state, "post_citation") is not None
                or (
                    hitl.is_gate_enabled("low_citation")
                    and state.report.citation_coverage < self.config.hitl.min_citation_coverage
                )
            ):
                cit_resp = await hitl.request_review(
                    state,
                    gate="low_citation",
                    stage="post_citation",
                    summary=(
                        f"Citation coverage ({state.report.citation_coverage * 100:.1f}%) is below "
                        f"threshold ({self.config.hitl.min_citation_coverage * 100:.1f}%)."
                    ),
                    payload={
                        "citation_coverage": state.report.citation_coverage,
                        "unsupported_claims": state.report.unsupported_claims,
                    },
                    interrupt_id="post_citation",
                )
                if cit_resp is not None and cit_resp.decision == "reject":
                    raise KillSwitchError(
                        f"Human rejected low-citation report: {cit_resp.feedback or 'rejected'}"
                    )

            # 4.5. Output Guardrail Middleware
            state.report = await middleware.run_after_run(state.report, state=state)

            # 5. Persist Cross-Run Knowledge
            entries = _extract_knowledge_entries(state, findings)
            if entries:
                entries = await middleware.run_before_memory_write(entries, state=state)
                if entries:
                    await self.knowledge_store.add_entries(entries)

            state.stage = "completed"
            state.usage = control.budget.snapshot()
            self.checkpoints.save(state)
            assert state.report is not None
            return state.report

        except HumanInterruptError as exc:
            state.stage = "awaiting_human"
            state.pending_interrupt = exc.request
            state.error = str(exc)
            state.usage = control.budget.snapshot()
            self.checkpoints.save(state)
            draft = state.draft or _build_fallback_draft(
                state.query,
                _collect_findings(state),
                state.sources,
                str(exc),
            )
            return _build_fallback_report(
                run_id=state.run_id,
                query=state.query,
                mode=state.classification.mode if state.classification else mode,
                draft=draft,
                sources=state.sources,
                usage=state.usage,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                status="awaiting_human",
                error=str(exc),
            )
        except GuardrailViolationError as exc:
            if (
                self.config.guardrails.enabled
                and self.config.guardrails.enable_pii_redaction
            ):
                state.query = redact_pii(state.query)[0]
            state.stage = "blocked"
            state.error = str(exc)
            state.usage = control.budget.snapshot()
            self.checkpoints.save(state)
            draft = state.draft or _build_fallback_draft(
                state.query,
                _collect_findings(state),
                state.sources,
                str(exc),
            )
            return _build_fallback_report(
                run_id=state.run_id,
                query=state.query,
                mode=state.classification.mode if state.classification else mode,
                draft=draft,
                sources=state.sources,
                usage=state.usage,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                status="blocked",
                error=str(exc),
            )
        except KillSwitchError as exc:
            state.stage = "killed"
            state.error = str(exc)
            state.usage = control.budget.snapshot()
            self.checkpoints.save(state)
            draft = state.draft or _build_fallback_draft(
                state.query,
                _collect_findings(state),
                state.sources,
                str(exc),
            )
            return _build_fallback_report(
                run_id=state.run_id,
                query=state.query,
                mode=state.classification.mode if state.classification else mode,
                draft=draft,
                sources=state.sources,
                usage=state.usage,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                status="killed",
                error=str(exc),
            )
        except BudgetExceededError as exc:
            state.usage = control.budget.snapshot()
            state.error = str(exc)
            self.checkpoints.save(state)
            draft = state.draft or _build_fallback_draft(
                state.query,
                _collect_findings(state),
                state.sources,
                str(exc),
            )
            return _build_fallback_report(
                run_id=state.run_id,
                query=state.query,
                mode=state.classification.mode if state.classification else mode,
                draft=draft,
                sources=state.sources,
                usage=state.usage,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                status="partial_budget",
                error=str(exc),
            )
        except Exception as exc:
            state.stage = "failed"
            state.error = str(exc)
            state.usage = control.budget.snapshot()
            self.checkpoints.save(state)
            draft = state.draft or _build_fallback_draft(
                state.query,
                _collect_findings(state),
                state.sources,
                str(exc),
            )
            return _build_fallback_report(
                run_id=state.run_id,
                query=state.query,
                mode=state.classification.mode if state.classification else mode,
                draft=draft,
                sources=state.sources,
                usage=state.usage,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                status="failed",
                error=str(exc),
            )
