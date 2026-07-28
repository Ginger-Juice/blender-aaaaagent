from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from blender_agent.models.specs import RenderBundle, RecipeStep


class ToolResult(BaseModel):
    success: bool
    changed_objects: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    message: str = ""


class SceneSnapshot(BaseModel):
    blend_file: str
    objects: list[dict[str, Any]] = Field(default_factory=list)
    scene_hash: str
    cameras: list[dict[str, Any]] = Field(default_factory=list)
    lights: list[dict[str, Any]] = Field(default_factory=list)
    world: dict[str, Any] = Field(default_factory=dict)


class BlenderGateway(Protocol):
    """Boundary implemented by a Blender MCP or direct bpy adapter."""

    async def health(self) -> bool: ...

    async def reset_scene(self) -> None: ...

    async def checkpoint(self, run_id: str) -> str: ...

    async def restore(self, checkpoint: str) -> None: ...

    async def execute(self, step: RecipeStep) -> ToolResult: ...

    async def inspect_scene(self) -> SceneSnapshot: ...

    async def render_bundle(
        self,
        run_id: str,
        *,
        focus_object_ids: list[str] | None = None,
    ) -> RenderBundle: ...
