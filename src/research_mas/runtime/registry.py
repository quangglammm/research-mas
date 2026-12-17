"""Strategy registry mapping ExecutionModes to ExecutionArm implementations."""

from __future__ import annotations

from research_mas.arms.agentic import AgenticOrchestratorArm
from research_mas.arms.base import ExecutionArm
from research_mas.arms.single import SingleAgentArm
from research_mas.schemas import ExecutionMode


class ArmRegistry:
    """Registry of available execution arms keyed by ExecutionMode."""

    def __init__(self, arms: list[ExecutionArm] | None = None) -> None:
        self._arms: dict[ExecutionMode, ExecutionArm] = {}
        if arms:
            for arm in arms:
                self.register(arm)

    def register(self, arm: ExecutionArm, *, overwrite: bool = True) -> None:
        """Register an ExecutionArm for its `name` mode."""
        if not overwrite and arm.name in self._arms:
            raise ValueError(f"ExecutionArm for mode {arm.name!r} already registered")
        self._arms[arm.name] = arm

    def get(self, mode: ExecutionMode) -> ExecutionArm:
        """Return the registered ExecutionArm for `mode`."""
        if mode not in self._arms:
            raise KeyError(
                f"No ExecutionArm registered for mode {mode!r}; available={self.modes()}"
            )
        return self._arms[mode]

    def modes(self) -> list[ExecutionMode]:
        """Return registered execution modes."""
        return list(self._arms.keys())


def build_default_arm_registry() -> ArmRegistry:
    """Create the default ArmRegistry with standalone single and agentic arms."""
    return ArmRegistry([SingleAgentArm(), AgenticOrchestratorArm()])
