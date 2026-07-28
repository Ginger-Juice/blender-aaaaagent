"""Continue / follow-up repair on an existing modeling task."""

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
    objects=[
        SceneObjectSpec(
            id="hero_cube",
            kind="cube",
            parameters={"size": 2.0},
            material="hero_mat",
        )
    ],
    acceptance_criteria=["cube exists"],
)


class Gateway:
    def __init__(self) -> None:
        self.objects: list[dict[str, Any]] = [
            {
                "name": "hero_cube",
                "type": "MESH",
                "dimensions": [2, 2, 2],
                "materials": ["hero_mat"],
            },
            {"name": "Camera", "type": "CAMERA", "dimensions": [0, 0, 0]},
            {"name": "KeyLight", "type": "LIGHT", "dimensions": [0, 0, 0]},
        ]
        self.restored = 0

    async def health(self) -> bool:
        return True

    async def reset_scene(self) -> None:
        return None

    async def checkpoint(self, run_id: str) -> str:
        return f"/tmp/{run_id}/cp.blend"

    async def restore(self, checkpoint: str) -> None:
        self.restored += 1

    async def execute(self, step: RecipeStep) -> ToolResult:
        if step.tool == "set_transform":
            return ToolResult(success=True, changed_objects=[step.arguments.get("target")])
        return ToolResult(success=True, changed_objects=[])

    async def inspect_scene(self) -> SceneSnapshot:
        return SceneSnapshot(
            blend_file="/tmp/t.blend",
            objects=list(self.objects),
            scene_hash="1",
        )

    async def render_bundle(self, run_id: str, *, focus_object_ids=None) -> RenderBundle:
        return RenderBundle(beauty=f"/tmp/{run_id}.png")


class Planner:
    async def create_scene_spec(self, brief, *, live_scene=None) -> SceneSpec:
        return SCENE


class CodeExpert:
    last_model = "fake:code"
    last_reasoning_source = "structured"

    def __init__(self) -> None:
        self.fix_rationales: list[str] = []

    async def create_action_plan(self, scene, *, live_scene=None, previous_error=None, failed_step=None):
        return ActionPlan(scene=scene, steps=[], reasoning="noop")

    async def create_fix_plan(self, scene, critique, *, previous_error=None, failed_step=None):
        self.fix_rationales.append(critique.issues[0].evidence if critique.issues else "")
        return FixPlan(
            source_score=critique.overall_score,
            steps=[
                RecipeStep(
                    tool="set_transform",
                    arguments={"target": "hero_cube", "location": [1, 0, 0]},
                )
            ],
            rationale="apply user follow-up",
        )


class Critic:
    last_model = "fake:critic"
    last_reasoning_source = "structured"

    async def evaluate(self, scene, renders, eval_spec) -> CritiqueReport:
        return CritiqueReport(overall_score=0.9, issues=[], reasoning="looks fine")


def test_continue_run_applies_user_followup() -> None:
    expert = CodeExpert()
    orch = ModelingOrchestrator(
        planner=Planner(),
        code_expert=expert,
        critic=Critic(),
        blender=Gateway(),
        hooks=build_default_hooks(),
    )
    state = WorkflowState(
        run_id="cont1",
        brief=UserBrief(goal="a cube"),
        eval_spec=EvalSpec(checks=[EvalCheck(type="composition")], minimum_score=0.75),
        status=RunStatus.NEEDS_REVIEW,
        scene=SCENE,
        action_plan=ActionPlan(scene=SCENE, steps=[]),
        snapshot=SceneSnapshot(blend_file="/tmp/t.blend", objects=[], scene_hash="0"),
        max_iterations=1,
        iteration=1,
    )

    final = asyncio.run(orch.continue_run(state, "把立方体往右挪一点", max_iterations=3))

    assert "把立方体往右挪一点" in final.follow_ups
    assert any("user_followup" in e for e in final.events)
    assert expert.fix_rationales and "往右" in expert.fix_rationales[0]
    assert final.iteration == 0 or final.max_iterations == 3
    assert final.max_iterations == 3
    assert final.status in {RunStatus.SUCCEEDED, RunStatus.NEEDS_REVIEW}
