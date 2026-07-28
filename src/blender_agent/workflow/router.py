from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from blender_agent.config import Settings

logger = logging.getLogger(__name__)


class TaskMode(str, Enum):
    AUTO = "auto"
    MODEL = "model"
    INSPECT = "inspect"


class RouteDecision(BaseModel):
    """Structured intent from the router LLM."""

    mode: Literal["model", "inspect"]
    reason: str = Field(default="", description="Short rationale")


# Creation/editing cues used in the regex refine / fallback stage.
_MODEL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"建一个",
        r"做一个",
        r"创建一个",
        r"建模",
        r"仿照",
        r"按照.*建",
        r"参考.*建",
        r"\bbuild\b",
        r"\bcreate\b",
        r"\bmake\b",
        r"\bmodel\b",
        r"\badd\b",
    )
)

# Query-intent cues for the regex refine / fallback stage.
_INSPECT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"有哪些",
        r"当前场景",
        r"场景(?:里|中).*(?:有哪些|有什么|什么|哪些|元素|对象|物体)",
        r"(?:有哪些|有什么|什么|哪些).*(?:场景|对象|物体|元素)",
        r"看一下.*场景",
        r"查看.*场景",
        r"列出.*对象",
        r"列出.*物体",
        r"场景元素",
        r"场景信息",
        r"what's in the scene",
        r"what is in the scene",
        r"list (?:the )?objects",
        r"list (?:the )?scene",
        r"inspect (?:the )?scene",
        r"describe (?:the )?scene",
        r"current scene",
        r"scene (?:contents|elements|info|information)",
    )
)

_ROUTER_INSTRUCTIONS = """\
You route Blender-agent user goals to exactly one pipeline.

Modes:
- inspect: read-only questions about the *current* Blender scene
  (list/describe objects, cameras, lights, "what's in the scene").
- model: create, edit, build, duplicate, or modify geometry/materials/
  lighting/camera. Includes "imitate / follow the style of something
  already in the scene, then build a new object".

Rules:
- If the user wants a new object or a change, choose model — even when
  they mention existing scene objects as reference.
- If they only ask what is already there, choose inspect.
- Output only the structured decision.
"""


ClassifyFn = Callable[[str], Awaitable[TaskMode]]


def regex_hint(goal: str) -> TaskMode | None:
    """Return a regex-based hint, or None when no pattern matches.

    Model patterns outrank inspect patterns when both match.
    """
    text = goal.strip()
    if any(pattern.search(text) for pattern in _MODEL_PATTERNS):
        return TaskMode.MODEL
    if any(pattern.search(text) for pattern in _INSPECT_PATTERNS):
        return TaskMode.INSPECT
    return None


def regex_resolve_task_mode(
    goal: str, requested: TaskMode | str = TaskMode.AUTO
) -> TaskMode:
    """Regex-only resolver (tests / offline fallback path)."""
    mode = TaskMode(requested) if not isinstance(requested, TaskMode) else requested
    if mode is TaskMode.MODEL:
        return TaskMode.MODEL
    if mode is TaskMode.INSPECT:
        return TaskMode.INSPECT
    return regex_hint(goal) or TaskMode.MODEL


def _refine_with_regex(llm_mode: TaskMode, hint: TaskMode | None) -> TaskMode:
    """Apply regex after LLM understanding.

    - No regex hit → keep LLM decision.
    - Regex agrees → keep that mode.
    - Conflict → prefer model (safer: false inspect skips real work).
    """
    if hint is None:
        return llm_mode
    if hint is llm_mode:
        return llm_mode
    return TaskMode.MODEL


async def _llm_classify(goal: str, settings: Settings) -> TaskMode:
    model_name = getattr(settings.models, "router", None) or settings.models.planner
    agent: Agent[None, RouteDecision] = Agent(
        model_name,
        output_type=RouteDecision,
        instructions=_ROUTER_INSTRUCTIONS,
    )
    result = await agent.run(f"User goal:\n{goal.strip()}")
    return TaskMode(result.output.mode)


async def resolve_task_mode(
    goal: str,
    requested: TaskMode | str = TaskMode.AUTO,
    *,
    settings: Settings | None = None,
    classify: ClassifyFn | None = None,
) -> TaskMode:
    """Resolve pipeline mode: explicit > LLM understand > regex refine.

    When LLM is unavailable/fails, falls back to regex-only resolution.
    """
    mode = TaskMode(requested) if not isinstance(requested, TaskMode) else requested
    if mode is TaskMode.MODEL:
        return TaskMode.MODEL
    if mode is TaskMode.INSPECT:
        return TaskMode.INSPECT

    hint = regex_hint(goal)
    llm_mode: TaskMode | None = None

    if classify is not None:
        try:
            llm_mode = await classify(goal)
        except Exception as exc:
            logger.warning("Router classify hook failed: %s", exc)
    elif settings is not None:
        try:
            llm_mode = await _llm_classify(goal, settings)
        except Exception as exc:
            logger.warning("Router LLM failed, using regex fallback: %s", exc)

    if llm_mode is not None:
        if llm_mode not in (TaskMode.MODEL, TaskMode.INSPECT):
            llm_mode = TaskMode.MODEL
        resolved = _refine_with_regex(llm_mode, hint)
        logger.info(
            "Route goal=%r llm=%s regex=%s -> %s",
            goal,
            llm_mode.value,
            hint.value if hint else None,
            resolved.value,
        )
        return resolved

    return hint or TaskMode.MODEL
