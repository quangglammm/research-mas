"""Central ToolPool registry and least-privilege per-agent ToolBelt."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from research_mas.schemas import RunState, TraceEvent
from research_mas.tools.base import BaseTool, ToolContext, ToolResult


class ToolAuthorizationError(PermissionError):
    """Raised when an agent attempts to call a tool outside its assigned ToolBelt."""


def _format_schema_fields(tool: BaseTool) -> str:
    schema = tool.args_schema.model_json_schema()
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    if not props:
        return "none"
    parts: list[str] = []
    for field_name, meta in props.items():
        ftype = meta.get("type", "any")
        req_tag = "required" if field_name in required else "optional"
        parts.append(f"{field_name}: {ftype} ({req_tag})")
    return ", ".join(parts)


class ToolBelt:
    """Scoped, least-privilege tool interface bound to a specific agent role."""

    def __init__(
        self,
        agent_role: str,
        tools: dict[str, BaseTool],
        *,
        control: Any = None,
        tracer: Any = None,
        middleware: Any = None,
        hitl: Any = None,
    ) -> None:
        self.agent_role = agent_role
        self._tools: dict[str, BaseTool] = dict(tools)
        self.control = control
        self.tracer = tracer
        self.middleware = middleware
        self.hitl = hitl

    def allowed_names(self) -> list[str]:
        """Return ordered list of tool names permitted on this belt."""
        return list(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        """Return True if the tool is authorized on this belt."""
        return name in self._tools

    def get_tool(self, name: str) -> BaseTool:
        """Return an authorized tool or raise ToolAuthorizationError."""
        if name not in self._tools:
            raise ToolAuthorizationError(
                f"Tool {name!r} is not authorized for role {self.agent_role!r} "
                f"(allowed: {self.allowed_names()})"
            )
        return self._tools[name]

    def subset(self, allowed_tools: Sequence[str]) -> "ToolBelt":
        """Return a narrower ToolBelt intersecting requested names with self._tools."""
        scoped = {
            name: self._tools[name] for name in allowed_tools if name in self._tools
        }
        return ToolBelt(
            self.agent_role,
            scoped,
            control=self.control,
            tracer=self.tracer,
            middleware=self.middleware,
            hitl=self.hitl,
        )

    def prompt_descriptions(self) -> str:
        """Format permitted tools and their argument schemas for agent prompts."""
        if not self._tools:
            return "(no tools assigned)"
        lines: list[str] = []
        for tool in self._tools.values():
            lines.append(
                f"- `{tool.name}` [risk={tool.risk_level}]: {tool.description} "
                f"Args: {_format_schema_fields(tool)}"
            )
        return "\n".join(lines)

    async def call(
        self,
        tool_name: str,
        raw_args: dict[str, Any] | None = None,
        *,
        ctx: ToolContext | None = None,
        state: RunState | None = None,
    ) -> ToolResult:
        """Authorize, validate, guard, HITL-check, and execute a tool call."""
        context = ctx or ToolContext()
        if tool_name not in self._tools:
            if self.tracer is not None:
                self.tracer.log(
                    TraceEvent(
                        run_id=self.tracer.run_id,
                        component="tool",
                        step_name=tool_name,
                        agent_id=context.agent_id,
                        round_idx=context.round_idx,
                        status="blocked",
                        error_type="ToolAuthorizationError",
                        metadata={
                            "agent_role": self.agent_role,
                            "allowed_tools": self.allowed_names(),
                        },
                    )
                )
            raise ToolAuthorizationError(
                f"Tool {tool_name!r} is not authorized for role {self.agent_role!r} "
                f"(allowed: {self.allowed_names()})"
            )

        tool = self._tools[tool_name]
        validated = tool.args_schema.model_validate(raw_args or {})

        if self.middleware is not None:
            guarded_args = await self.middleware.run_before_tool(
                tool_name,
                validated.model_dump(),
                context,
                state=state,
            )
            validated = tool.args_schema.model_validate(guarded_args)

        if (
            tool.risk_level == "high_risk"
            and self.hitl is not None
            and state is not None
        ):
            args_dict = validated.model_dump()
            digest = hashlib.sha256(
                json.dumps(args_dict, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:10]
            interrupt_id = f"tool_{context.agent_id}_{tool_name}_{digest}"
            resp = await self.hitl.request_review(
                state,
                gate="high_risk_tool",
                stage=f"tool:{tool_name}",
                summary=f"Approve high-risk tool {tool_name!r} invoked by {context.agent_id}",
                payload={
                    "tool_name": tool_name,
                    "args": args_dict,
                    "agent_id": context.agent_id,
                    "risk_level": tool.risk_level,
                },
                interrupt_id=interrupt_id,
            )
            if resp is not None:
                if resp.decision == "reject":
                    raise ToolAuthorizationError(
                        f"High-risk tool {tool_name!r} rejected by human reviewer"
                        + (f": {resp.feedback}" if resp.feedback else "")
                    )
                if resp.decision == "modify" and resp.modifications:
                    merged_args = {**args_dict, **resp.modifications}
                    validated = tool.args_schema.model_validate(merged_args)

        result = await tool.execute(validated, context)

        if self.middleware is not None:
            result = await self.middleware.run_after_tool(
                tool_name,
                validated.model_dump(),
                result,
                context,
                state=state,
            )

        return result


class ToolPool:
    """Central registry of tools that binds least-privilege ToolBelts per agent."""

    def __init__(self, tools: Sequence[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        if tools:
            for tool in tools:
                self.register(tool)

    def register(self, tool: BaseTool, *, overwrite: bool = False) -> None:
        """Register a BaseTool instance into the pool."""
        if not overwrite and tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered in ToolPool")
        self._tools[tool.name] = tool

    def has(self, name: str) -> bool:
        """Return True if a tool with `name` is registered."""
        return name in self._tools

    def get(self, name: str) -> BaseTool:
        """Look up a registered tool by name."""
        if name not in self._tools:
            raise KeyError(f"Unknown tool {name!r} in ToolPool")
        return self._tools[name]

    def names(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def list_tools(self) -> list[BaseTool]:
        """Return all registered BaseTool objects."""
        return list(self._tools.values())

    def bind(
        self,
        agent_role: str,
        allowed_tools: Sequence[str] | None = None,
        *,
        control: Any = None,
        tracer: Any = None,
        middleware: Any = None,
        hitl: Any = None,
    ) -> ToolBelt:
        """Bind a scoped ToolBelt for `agent_role` containing only `allowed_tools`."""
        if allowed_tools is None:
            scoped = dict(self._tools)
        else:
            missing = [name for name in allowed_tools if name not in self._tools]
            if missing:
                raise KeyError(
                    f"Cannot bind unknown tools {missing!r} for role {agent_role!r}; "
                    f"registered={self.names()}"
                )
            scoped = {name: self._tools[name] for name in allowed_tools}
        return ToolBelt(
            agent_role,
            scoped,
            control=control,
            tracer=tracer,
            middleware=middleware,
            hitl=hitl,
        )
