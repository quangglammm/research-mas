"""Isolated ReAct search subagent executing scoped SubagentBrief tasks."""

from __future__ import annotations

from research_mas.control.budget import BudgetExceededError
from research_mas.control.controller import ControlLayer
from research_mas.control.kill_switch import KillSwitchError
from research_mas.llm.client import LLMClient
from research_mas.llm.prompts import build_subagent_messages
from research_mas.schemas import (
    AgentAction,
    ExtractedClaim,
    FetchedPage,
    SearchResultItem,
    SourceDocument,
    SubagentBrief,
    SubagentFindings,
)
from research_mas.tools.layer import ToolLayer


def _is_valid_http_url(url: str | None) -> bool:
    if not url:
        return False
    stripped = url.strip()
    return stripped.startswith("http://") or stripped.startswith("https://")


def normalize_briefs(briefs: list[SubagentBrief], prefix: str) -> list[SubagentBrief]:
    """Ensure every SubagentBrief has a non-empty, unique brief_id."""
    seen: set[str] = set()
    normalized: list[SubagentBrief] = []
    for idx, brief in enumerate(briefs, start=1):
        bid = brief.brief_id.strip()
        if not bid or bid in seen:
            candidate = f"{prefix}_{idx}"
            suffix = 1
            while candidate in seen:
                suffix += 1
                candidate = f"{prefix}_{idx}_{suffix}"
            bid = candidate
        seen.add(bid)
        normalized.append(
            brief.model_copy(update={"brief_id": bid})
            if bid != brief.brief_id
            else brief
        )
    return normalized


class SearchSubagent:
    """Executes a scoped search-and-fetch ReAct loop within an isolated context."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolLayer,
        control: ControlLayer,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.control = control

    @staticmethod
    def _resolve_search_query(action: AgentAction, brief: SubagentBrief) -> str:
        """Select action query, falling back to suggested queries or objective."""
        if action.query and action.query.strip():
            return action.query.strip()
        for candidate in brief.suggested_queries:
            if candidate.strip():
                return candidate.strip()
        return brief.objective

    @staticmethod
    def _record_search_results(
        brief_id: str,
        query: str,
        results: list[SearchResultItem],
        cache_hit: bool,
        seen_urls: dict[str, SourceDocument],
        local_sources: list[SourceDocument],
    ) -> str:
        """Register search hits into isolated local sources and format a history step."""
        for item in results:
            url = item.url.strip()
            if not url:
                continue
            existing = seen_urls.get(url)
            if existing is None:
                doc = SourceDocument(
                    source_id=f"{brief_id}_s{len(local_sources) + 1}",
                    url=url,
                    title=item.title.strip() or url,
                    snippet=item.snippet.strip(),
                    retrieved_by=brief_id,
                )
                seen_urls[url] = doc
                local_sources.append(doc)
            else:
                if not existing.title and item.title.strip():
                    existing.title = item.title.strip()
                if not existing.snippet and item.snippet.strip():
                    existing.snippet = item.snippet.strip()

        if not results:
            return (
                f"[search] query={query!r} (cache_hit={cache_hit}) returned 0 results."
            )
        preview = "; ".join(f"{r.title or r.url} ({r.url})" for r in results[:5])
        return f"[search] query={query!r} (cache_hit={cache_hit}) -> {len(results)} results: {preview}"

    @staticmethod
    def _record_fetch_result(
        brief_id: str,
        url: str,
        page: FetchedPage,
        cache_hit: bool,
        seen_urls: dict[str, SourceDocument],
        local_sources: list[SourceDocument],
    ) -> str:
        """Enrich isolated local source text with fetched page content and format history."""
        clean_url = url.strip()
        existing = seen_urls.get(clean_url)
        if existing is None:
            doc = SourceDocument(
                source_id=f"{brief_id}_s{len(local_sources) + 1}",
                url=clean_url,
                title=page.title.strip() or clean_url,
                extracted_text=page.content,
                retrieved_by=brief_id,
            )
            seen_urls[clean_url] = doc
            local_sources.append(doc)
        else:
            if len(page.content) > len(existing.extracted_text):
                existing.extracted_text = page.content
            if (
                not existing.title or existing.title == existing.url
            ) and page.title.strip():
                existing.title = page.title.strip()

        excerpt = " ".join(page.content.split())[:400]
        return (
            f"[fetch] Fetched: {clean_url} (status={page.status_code}, cache_hit={cache_hit}) "
            f"- {page.title or clean_url}: {excerpt}"
        )

    async def run(
        self,
        brief: SubagentBrief,
        *,
        round_idx: int | None = None,
    ) -> SubagentFindings:
        """Run an isolated ReAct loop for the given brief and return SubagentFindings."""
        history_steps: list[str] = []
        local_sources: list[SourceDocument] = []
        seen_urls: dict[str, SourceDocument] = {}
        last_summary = ""
        last_claims: list[ExtractedClaim] = []
        last_open_questions: list[str] = []

        max_steps = min(brief.max_steps, self.control.config.max_subagent_steps)

        try:
            async with self.control.subagent_slot(brief.brief_id):
                for step_idx in range(max_steps):
                    action = await self.control.call_llm_structured(
                        self.llm,
                        "worker",
                        build_subagent_messages(
                            brief, history_steps, step_idx, max_steps
                        ),
                        AgentAction,
                        component="subagent",
                        step_name=f"step_{step_idx + 1}",
                        agent_id=brief.brief_id,
                        round_idx=round_idx,
                    )
                    if action.summary:
                        last_summary = action.summary
                    elif action.thought:
                        last_summary = action.thought
                    if action.claims:
                        last_claims = list(action.claims)
                    if action.open_questions:
                        last_open_questions = list(action.open_questions)

                    if action.action == "search":
                        query = self._resolve_search_query(action, brief)
                        results, cache_hit = await self.tools.search(
                            query,
                            max_results=action.max_results,
                            agent_id=brief.brief_id,
                            round_idx=round_idx,
                        )
                        history_steps.append(
                            self._record_search_results(
                                brief.brief_id,
                                query,
                                results,
                                cache_hit,
                                seen_urls,
                                local_sources,
                            )
                        )
                    elif action.action == "fetch":
                        if _is_valid_http_url(action.url):
                            target_url = action.url.strip()  # type: ignore[union-attr]
                            page, cache_hit = await self.tools.fetch(
                                target_url,
                                agent_id=brief.brief_id,
                                round_idx=round_idx,
                            )
                            history_steps.append(
                                self._record_fetch_result(
                                    brief.brief_id,
                                    target_url,
                                    page,
                                    cache_hit,
                                    seen_urls,
                                    local_sources,
                                )
                            )
                        else:
                            history_steps.append(
                                f"[fetch] Skipped invalid or missing URL: {action.url!r}."
                            )
                    elif action.action == "finish":
                        return SubagentFindings(
                            brief_id=brief.brief_id,
                            objective=brief.objective,
                            summary=action.summary or action.thought,
                            claims=action.claims,
                            sources=list(local_sources),
                            open_questions=action.open_questions,
                            status="ok",
                        )

            fallback_summary = (
                last_summary
                or f"Completed {max_steps} step(s) for '{brief.objective}' with {len(local_sources)} source(s)."
            )
            return SubagentFindings(
                brief_id=brief.brief_id,
                objective=brief.objective,
                summary=fallback_summary,
                claims=last_claims,
                sources=list(local_sources),
                open_questions=last_open_questions,
                status="partial",
            )
        except KillSwitchError:
            raise
        except BudgetExceededError as exc:
            return SubagentFindings(
                brief_id=brief.brief_id,
                objective=brief.objective,
                summary=last_summary
                or f"Stopped by budget limit after collecting {len(local_sources)} source(s).",
                claims=last_claims,
                sources=list(local_sources),
                open_questions=last_open_questions,
                status="budget_stopped",
                error=str(exc),
            )
        except Exception as exc:
            return SubagentFindings(
                brief_id=brief.brief_id,
                objective=brief.objective,
                summary=last_summary
                or f"Subagent failed after collecting {len(local_sources)} source(s).",
                claims=last_claims,
                sources=list(local_sources),
                open_questions=last_open_questions,
                status="failed",
                error=str(exc),
            )
