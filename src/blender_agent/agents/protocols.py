from __future__ import annotations

from typing import Protocol

from blender_agent.models.specs import (
    ActionPlan,
    CritiqueReport,
    EvalSpec,
    FixPlan,
    RenderBundle,
    SceneSpec,
    UserBrief,
)
from blender_agent.tools.blender import SceneSnapshot


class PlannerAgent(Protocol):
    async def create_scene_spec(
        self,
        brief: UserBrief,
        *,
        live_scene: SceneSnapshot | None = None,
    ) -> SceneSpec: ...


class BlenderCodeAgent(Protocol):
    async def create_action_plan(
        self,
        scene: SceneSpec,
        *,
        live_scene: SceneSnapshot | None = None,
        previous_error: str | None = None,
        failed_step: dict | None = None,
    ) -> ActionPlan: ...

    async def create_fix_plan(
        self,
        scene: SceneSpec,
        critique: CritiqueReport,
        *,
        previous_error: str | None = None,
        failed_step: dict | None = None,
    ) -> FixPlan: ...


class VisualCriticAgent(Protocol):
    async def evaluate(
        self,
        scene: SceneSpec,
        renders: RenderBundle,
        eval_spec: EvalSpec,
    ) -> CritiqueReport: ...
