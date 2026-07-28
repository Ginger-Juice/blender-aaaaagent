"""Tool execution failures should be fed back to the model for regeneration."""

from __future__ import annotations

import asyncio
from typing import Any

from blender_agent.hooks.defaults import build_default_hooks
from blender_agent.models.specs import (
    ActionPlan,
    CritiqueReport,
    EvalCheck,
    EvalSpec,
    FixPlan,
    RecipeStep,
    RenderBundle,
    SceneObjectSpec,
    SceneSpec,
    UserBrief,
)
from blender_agent.tools.blender import SceneSnapshot, ToolResult
from blender_agent.workflow.orchestrator import ModelingOrchestrator
from blender_agent.workflow.state import RunStatus, WorkflowState

SCENE = SceneSpec(
    name="cube",
    objects=[SceneObjectSpec(id="hero_cube", kind="cube", parameters={"size": 2.0})],
)


class RetryGateway:
    def __init__(self) -> None:
        self.objects: list[dict[str, Any]] = []
        self.fail_next_modifier = True
        self.restored = 0

    async def health(self) -> bool:
        return True

    async def reset_scene(self) -> None:
        self.objects.clear()

    async def checkpoint(self, run_id: str) -> str:
        return f"/tmp/{run_id}.blend"

    async def restore(self, checkpoint: str) -> None:
        self.restored += 1
        self.objects = [o for o in self.objects if o["name"] == "kept"]

    async def execute(self, step: RecipeStep) -> ToolResult:
        if step.tool == "create_primitive":
            self.objects.append(
                {
                    "name": step.arguments["object_id"],
                    "type": "MESH",
                    "dimensions": [2, 2, 2],
                    "materials": ["m"],
                    "modifiers": [],
                }
            )
            return ToolResult(success=True)
        if step.tool == "add_modifier":
            if self.fail_next_modifier and "kind" not in step.arguments:
                return ToolResult(
                    success=False,
                    error_code="execution_error",
                    message="add_modifier requires kind or type",
                )
            for obj in self.objects:
                if obj["name"] == step.arguments.get("target"):
                    obj["modifiers"].append(step.arguments.get("kind", "SUBSURF"))
            return ToolResult(success=True)
        if step.tool in {"setup_camera", "setup_three_point_lighting"}:
            kind = "CAMERA" if step.tool == "setup_camera" else "LIGHT"
            self.objects.append({"name": step.tool, "type": kind, "dimensions": [0, 0, 0]})
            return ToolResult(success=True)
        if step.tool == "assign_material":
            return ToolResult(success=True)
        return ToolResult(success=False, error_code="unknown", message=step.tool)

    async def inspect_scene(self) -> SceneSnapshot:
        return SceneSnapshot(
            blend_file="/tmp/t.blend",
            objects=list(self.objects),
            scene_hash=str(len(self.objects)),
        )

    async def render_bundle(
        self, run_id: str, *, focus_object_ids: list[str] | None = None
    ) -> RenderBundle:
        return RenderBundle(beauty=f"/tmp/{run_id}.png")


class RetryPlanner:
    async def create_scene_spec(self, brief: UserBrief, *, live_scene=None) -> SceneSpec:
        return SCENE


class RetryCodeExpert:
    def __init__(self) -> None:
        self.plan_errors: list[str | None] = []
        self.fix_errors: list[str | None] = []

    async def create_action_plan(
        self,
        scene: SceneSpec,
        *,
        live_scene=None,
        previous_error=None,
        failed_step=None,
    ) -> ActionPlan:
        self.plan_errors.append(previous_error)
        if previous_error:
            steps = [
                RecipeStep(
                    tool="create_primitive",
                    arguments={"object_id": "hero_cube", "kind": "cube", "size": 2.0},
                ),
                RecipeStep(
                    tool="add_modifier",
                    arguments={"target": "hero_cube", "kind": "SUBSURF"},
                ),
                RecipeStep(tool="setup_camera", arguments={"location": [6, -6, 4]}),
                RecipeStep(tool="setup_three_point_lighting", arguments={}),
            ]
        else:
            # First plan uses bad modifier arg name on purpose.
            steps = [
                RecipeStep(
                    tool="create_primitive",
                    arguments={"object_id": "hero_cube", "kind": "cube", "size": 2.0},
                ),
                RecipeStep(
                    tool="add_modifier",
                    arguments={"target": "hero_cube", "modifier_type": "SUBSURF"},
                ),
                RecipeStep(tool="setup_camera", arguments={"location": [6, -6, 4]}),
                RecipeStep(tool="setup_three_point_lighting", arguments={}),
            ]
        return ActionPlan(scene=scene, steps=steps)

    async def create_fix_plan(
        self,
        scene: SceneSpec,
        critique: CritiqueReport,
        *,
        previous_error=None,
        failed_step=None,
    ) -> FixPlan:
        self.fix_errors.append(previous_error)
        return FixPlan(source_score=0.0, steps=[], rationale="noop")


class AlwaysPassCritic:
    async def evaluate(self, scene, renders, eval_spec) -> CritiqueReport:
        return CritiqueReport(overall_score=1.0, issues=[])


def test_build_retries_after_tool_error_with_model_feedback() -> None:
    gateway = RetryGateway()
    expert = RetryCodeExpert()
    orch = ModelingOrchestrator(
        planner=RetryPlanner(),
        code_expert=expert,
        critic=AlwaysPassCritic(),
        blender=gateway,
        hooks=build_default_hooks(),
    )
    state = WorkflowState(
        run_id="retry_test",
        brief=UserBrief(goal="a simple cube"),
        eval_spec=EvalSpec(checks=[EvalCheck(type="composition")], minimum_score=0.5),
        max_iterations=0,
    )

    final = asyncio.run(orch.run(state))

    assert final.status is RunStatus.SUCCEEDED
    assert gateway.restored >= 1
    assert any(err and "add_modifier" in err for err in expert.plan_errors)
    assert any(
        "retrying with model feedback" in event for event in final.events
    )
