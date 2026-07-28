from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from blender_agent.hooks.base import HookContext, HookEvent, HookRegistry
from blender_agent.models.specs import RecipeStep, RenderBundle
from blender_agent.skills.loader import Skill, SkillLoader
from blender_agent.tools.blender import BlenderGateway, SceneSnapshot, ToolResult


@dataclass(slots=True)
class TrackedEvent:
    seq: int
    timestamp: float
    kind: str  # "tool" | "hook" | "skill" | "phase" | "llm" | "model_fallback"
    name: str
    detail: str = ""
    ok: bool = True


@dataclass(slots=True)
class RunTracker:
    """Structured per-task activity log consumed by the web UI."""

    events: list[TrackedEvent] = field(default_factory=list)

    def record(self, kind: str, name: str, detail: str = "", ok: bool = True) -> None:
        self.events.append(
            TrackedEvent(
                seq=len(self.events),
                timestamp=time.time(),
                kind=kind,
                name=name,
                detail=detail[:500],
                ok=ok,
            )
        )

    def as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.events]


class TrackedGateway:
    """Wraps a BlenderGateway and records every tool invocation."""

    def __init__(self, inner: BlenderGateway, tracker: RunTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    async def health(self) -> bool:
        return await self._inner.health()

    async def reset_scene(self) -> None:
        await self._inner.reset_scene()
        self._tracker.record("tool", "reset_scene")

    async def checkpoint(self, run_id: str) -> str:
        path = await self._inner.checkpoint(run_id)
        self._tracker.record("tool", "checkpoint", path)
        return path

    async def restore(self, checkpoint: str) -> None:
        await self._inner.restore(checkpoint)
        self._tracker.record("tool", "restore", checkpoint)

    async def execute(self, step: RecipeStep) -> ToolResult:
        try:
            result = await self._inner.execute(step)
        except Exception as exc:
            self._tracker.record("tool", step.tool, str(exc), ok=False)
            raise
        detail = ", ".join(f"{k}={v}" for k, v in list(step.arguments.items())[:4])
        if not result.success:
            detail = f"{detail} | {result.error_code}: {result.message}"
        self._tracker.record("tool", step.tool, detail, ok=result.success)
        return result

    async def inspect_scene(self) -> SceneSnapshot:
        snapshot = await self._inner.inspect_scene()
        self._tracker.record("tool", "inspect_scene", f"{len(snapshot.objects)} objects")
        return snapshot

    async def render_bundle(
        self,
        run_id: str,
        *,
        focus_object_ids: list[str] | None = None,
    ) -> RenderBundle:
        bundle = await self._inner.render_bundle(
            run_id, focus_object_ids=focus_object_ids
        )
        self._tracker.record("tool", "render_bundle", f"beauty + {len(bundle.views)} views")
        return bundle


class TrackingHookRegistry(HookRegistry):
    """HookRegistry that records every hook execution."""

    def __init__(self, tracker: RunTracker) -> None:
        super().__init__()
        self._tracker = tracker

    @classmethod
    def wrap(cls, base: HookRegistry, tracker: RunTracker) -> "TrackingHookRegistry":
        registry = cls(tracker)
        registry._hooks = {event: list(hooks) for event, hooks in base._hooks.items()}
        return registry

    async def emit(self, event: HookEvent, context: HookContext) -> None:
        for hook in self._hooks[event]:
            name = type(hook).__name__
            try:
                await hook(context)
            except Exception as exc:
                self._tracker.record("hook", f"{event.value}:{name}", str(exc), ok=False)
                raise
            self._tracker.record("hook", f"{event.value}:{name}")


class TrackedSkillLoader(SkillLoader):
    """SkillLoader that records which skills were injected into prompts."""

    def __init__(self, inner: SkillLoader, tracker: RunTracker) -> None:
        super().__init__(inner.skills_dir, inner.max_injected)
        self._tracker = tracker

    def match(self, text: str) -> list[Skill]:
        matched = super().match(text)
        for skill in matched:
            self._tracker.record("skill", skill.name, f"matched on: {text[:80]}")
        return matched
