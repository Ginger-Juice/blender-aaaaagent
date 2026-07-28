from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class HookEvent(str, Enum):
    BEFORE_PLAN = "before_plan"
    AFTER_PLAN = "after_plan"
    BEFORE_TOOL_CALL = "before_tool_call"
    AFTER_TOOL_CALL = "after_tool_call"
    BEFORE_RENDER = "before_render"
    AFTER_RENDER = "after_render"
    BEFORE_FIX = "before_fix"
    AFTER_FIX = "after_fix"
    ON_FAILURE = "on_failure"
    ON_SUCCESS = "on_success"
    ON_REPEATED_PATTERN = "on_repeated_pattern"
    ON_RECIPE_PROMOTED = "on_recipe_promoted"


@dataclass(slots=True)
class HookContext:
    run_id: str
    iteration: int = 0
    payload: dict[str, Any] = field(default_factory=dict)


class Hook(Protocol):
    async def __call__(self, context: HookContext) -> None: ...


class HookRegistry:
    def __init__(self) -> None:
        self._hooks: dict[HookEvent, list[Hook]] = {event: [] for event in HookEvent}

    def register(self, event: HookEvent, hook: Hook) -> None:
        self._hooks[event].append(hook)

    async def emit(self, event: HookEvent, context: HookContext) -> None:
        for hook in self._hooks[event]:
            await hook(context)
