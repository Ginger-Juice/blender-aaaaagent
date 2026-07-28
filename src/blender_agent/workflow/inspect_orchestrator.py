from __future__ import annotations

from blender_agent.hooks.base import HookContext, HookEvent, HookRegistry
from blender_agent.tools.blender import BlenderGateway, SceneSnapshot
from blender_agent.workflow.state import RunStatus, WorkflowState


def summarize_snapshot(snapshot: SceneSnapshot) -> str:
    """Rule-based natural-language summary of a scene snapshot."""
    type_counts: dict[str, int] = {}
    for obj in snapshot.objects:
        kind = str(obj.get("type") or "UNKNOWN")
        type_counts[kind] = type_counts.get(kind, 0) + 1

    names = [str(obj.get("name", "?")) for obj in snapshot.objects]
    type_bits = ", ".join(f"{count} {kind}" for kind, count in sorted(type_counts.items()))
    name_preview = ", ".join(names[:12])
    if len(names) > 12:
        name_preview += f", … (+{len(names) - 12} more)"

    camera_names = [str(c.get("name", "?")) for c in snapshot.cameras]
    light_names = [str(light.get("name", "?")) for light in snapshot.lights]

    parts = [
        f"Scene has {len(snapshot.objects)} object(s)"
        + (f" ({type_bits})" if type_bits else "")
        + ".",
    ]
    if names:
        parts.append(f"Objects: {name_preview}.")
    parts.append(
        f"Cameras: {len(snapshot.cameras)}"
        + (f" ({', '.join(camera_names)})" if camera_names else "")
        + "."
    )
    parts.append(
        f"Lights: {len(snapshot.lights)}"
        + (f" ({', '.join(light_names)})" if light_names else "")
        + "."
    )
    if snapshot.world:
        color = snapshot.world.get("color")
        strength = snapshot.world.get("strength")
        if color is not None or strength is not None:
            parts.append(f"World background: color={color}, strength={strength}.")
    if snapshot.blend_file:
        parts.append(f"Blend file: {snapshot.blend_file}.")
    return " ".join(parts)


class SceneInspectOrchestrator:
    """Read-only pipeline: inspect the live Blender scene without mutating it."""

    def __init__(self, blender: BlenderGateway, hooks: HookRegistry | None = None) -> None:
        self.blender = blender
        self.hooks = hooks or HookRegistry()

    async def run(self, state: WorkflowState) -> WorkflowState:
        try:
            state.status = RunStatus.VERIFYING
            state.events.append("mode: inspect")
            state.snapshot = await self.blender.inspect_scene()
            summary = summarize_snapshot(state.snapshot)
            state.events.append(f"summary: {summary}")
            state.status = RunStatus.SUCCEEDED
            await self.hooks.emit(HookEvent.ON_SUCCESS, self._context(state, summary=summary))
            return state
        except Exception as exc:
            state.status = RunStatus.FAILED
            state.events.append(f"failure: {type(exc).__name__}: {exc}")
            await self.hooks.emit(HookEvent.ON_FAILURE, self._context(state, error=str(exc)))
            return state

    @staticmethod
    def _context(state: WorkflowState, **payload: object) -> HookContext:
        return HookContext(
            run_id=state.run_id,
            iteration=state.iteration,
            payload=dict(payload),
        )
