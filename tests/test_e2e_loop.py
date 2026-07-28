"""End-to-end workflow test with in-memory fakes.

Exercises the full cross-validation loop:
build -> deterministic verify (fails: no camera/light) -> fix ->
verify passes -> render -> visual critique (low score) -> fix ->
critique passes -> succeeded.
"""

from __future__ import annotations

import asyncio
from typing import Any

from blender_agent.hooks.defaults import build_default_hooks
from blender_agent.models.specs import (
    ActionPlan,
    CritiqueIssue,
    CritiqueReport,
    EvalCheck,
    EvalSpec,
    FixPlan,
    RecipeStep,
    RenderBundle,
    SceneObjectSpec,
    SceneSpec,
    Severity,
    UserBrief,
)
from blender_agent.tools.blender import SceneSnapshot, ToolResult
from blender_agent.workflow.orchestrator import ModelingOrchestrator
from blender_agent.workflow.state import RunStatus, WorkflowState

SCENE = SceneSpec(
    name="cube-study",
    objects=[
        SceneObjectSpec(
            id="hero_cube",
            kind="cube",
            parameters={"size": 2.0},
            material="hero_mat",
        )
    ],
    acceptance_criteria=["hero cube exists and is lit"],
    reasoning="plan a lit hero cube",
)


class FakeGateway:
    """In-memory BlenderGateway; mimics scene mutations per tool call."""

    def __init__(self) -> None:
        self.objects: list[dict[str, Any]] = []
        self.render_count = 0
        self.restored = 0

    async def health(self) -> bool:
        return True

    async def reset_scene(self) -> None:
        self.objects.clear()

    async def checkpoint(self, run_id: str) -> str:
        return f"/tmp/{run_id}/checkpoint.blend"

    async def restore(self, checkpoint: str) -> None:
        self.restored += 1

    async def execute(self, step: RecipeStep) -> ToolResult:
        if step.tool == "create_primitive":
            self.objects.append(
                {
                    "name": step.arguments["object_id"],
                    "type": "MESH",
                    "dimensions": [step.arguments.get("size", 2.0)] * 3,
                    "materials": ["hero_mat"],
                }
            )
        elif step.tool == "setup_camera":
            self.objects.append({"name": "Camera", "type": "CAMERA", "dimensions": [0, 0, 0]})
        elif step.tool == "setup_three_point_lighting":
            self.objects.append({"name": "KeyLight", "type": "LIGHT", "dimensions": [0, 0, 0]})
        elif step.tool == "assign_material":
            pass
        else:
            return ToolResult(success=False, error_code="unknown_tool", message=step.tool)
        return ToolResult(success=True, changed_objects=[step.arguments.get("object_id", step.tool)])

    async def inspect_scene(self) -> SceneSnapshot:
        return SceneSnapshot(
            blend_file="/tmp/test.blend",
            objects=list(self.objects),
            scene_hash=str(len(self.objects)),
        )

    async def render_bundle(
        self, run_id: str, *, focus_object_ids: list[str] | None = None
    ) -> RenderBundle:
        self.render_count += 1
        return RenderBundle(beauty=f"/tmp/{run_id}/beauty_{self.render_count}.png")


class FakePlanner:
    last_model = "fake:planner"
    last_reasoning_source = "structured"

    async def create_scene_spec(self, brief: UserBrief, *, live_scene=None) -> SceneSpec:
        return SCENE


class FakeCodeExpert:
    """First plan forgets camera and lighting on purpose, so the
    deterministic verifier must catch it and trigger the fix loop."""

    last_model = "fake:code"
    last_reasoning_source = "structured"

    def __init__(self) -> None:
        self.fix_calls = 0

    async def create_action_plan(
        self,
        scene: SceneSpec,
        *,
        live_scene=None,
        previous_error=None,
        failed_step=None,
    ) -> ActionPlan:
        return ActionPlan(
            scene=scene,
            steps=[
                RecipeStep(
                    tool="create_primitive",
                    arguments={"object_id": "hero_cube", "kind": "cube", "size": 2.0},
                )
            ],
            reasoning="create hero cube only",
        )

    async def create_fix_plan(
        self,
        scene: SceneSpec,
        critique: CritiqueReport,
        *,
        previous_error=None,
        failed_step=None,
    ) -> FixPlan:
        self.fix_calls += 1
        if any(issue.category.startswith("deterministic:") for issue in critique.issues):
            steps = [
                RecipeStep(tool="setup_camera", arguments={"location": [6, -6, 4]}),
                RecipeStep(tool="setup_three_point_lighting", arguments={}),
            ]
        else:
            steps = [
                RecipeStep(
                    tool="assign_material",
                    arguments={"target": "hero_cube", "roughness": 0.3},
                )
            ]
        return FixPlan(
            source_score=critique.overall_score,
            steps=steps,
            rationale="test fix",
        )


class FakeCritic:
    """Scores 0.6 on the first visual pass, 0.85 on the second."""

    last_model = "fake:critic"
    last_reasoning_source = "structured"

    def __init__(self) -> None:
        self.scores = [0.6, 0.85]
        self.calls = 0

    async def evaluate(
        self, scene: SceneSpec, renders: RenderBundle, eval_spec: EvalSpec
    ) -> CritiqueReport:
        score = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1
        issues = []
        if score < eval_spec.minimum_score:
            issues.append(
                CritiqueIssue(
                    category="material",
                    severity=Severity.MEDIUM,
                    target="hero_cube",
                    evidence="Surface looks flat and unlit",
                    suggestion="Lower roughness",
                    confidence=0.9,
                )
            )
        return CritiqueReport(
            overall_score=score,
            issues=issues,
            reasoning=f"visual score {score}",
        )


def test_full_loop_reaches_success() -> None:
    gateway = FakeGateway()
    code_expert = FakeCodeExpert()
    critic = FakeCritic()
    orchestrator = ModelingOrchestrator(
        planner=FakePlanner(),
        code_expert=code_expert,
        critic=critic,
        blender=gateway,
        hooks=build_default_hooks(),
    )
    state = WorkflowState(
        run_id="test_run",
        brief=UserBrief(goal="a simple cube"),
        eval_spec=EvalSpec(checks=[EvalCheck(type="composition")], minimum_score=0.75),
        max_iterations=3,
    )

    final = asyncio.run(orchestrator.run(state))

    assert final.status == RunStatus.SUCCEEDED
    # Round 1 fixed deterministic failures, round 2 fixed the visual issue.
    assert code_expert.fix_calls == 2
    assert final.iteration == 2
    # Visual model was only called after deterministic checks passed.
    assert critic.calls == 2
    assert gateway.render_count == 2
    assert final.critique is not None and final.critique.overall_score == 0.85
    roles = {entry.role for entry in final.reasoning}
    assert "planner" in roles
    assert "code_expert" in roles
    assert "critic" in roles
    assert final.model_choice.get("planner") == "fake:planner"
    assert final.fix_plan is not None


def test_deterministic_failure_blocks_visual_critique() -> None:
    gateway = FakeGateway()
    critic = FakeCritic()
    orchestrator = ModelingOrchestrator(
        planner=FakePlanner(),
        code_expert=FakeCodeExpert(),
        critic=critic,
        blender=gateway,
        hooks=build_default_hooks(),
    )
    state = WorkflowState(
        run_id="test_run_2",
        brief=UserBrief(goal="a simple cube"),
        eval_spec=EvalSpec(checks=[], minimum_score=0.75),
        max_iterations=0,  # no fixes allowed
    )

    final = asyncio.run(orchestrator.run(state))

    assert final.status == RunStatus.NEEDS_REVIEW
    assert critic.calls == 0
    assert gateway.render_count == 0
    assert final.critique is not None
    assert all(i.category.startswith("deterministic:") for i in final.critique.issues)


class _CompleteBuildCodeExpert:
    """One-shot plan that already satisfies deterministic checks."""

    async def create_action_plan(
        self,
        scene: SceneSpec,
        *,
        live_scene=None,
        previous_error=None,
        failed_step=None,
    ) -> ActionPlan:
        return ActionPlan(
            scene=scene,
            steps=[
                RecipeStep(
                    tool="create_primitive",
                    arguments={"object_id": "hero_cube", "kind": "cube", "size": 2.0},
                ),
                RecipeStep(
                    tool="assign_material",
                    arguments={"target": "hero_cube", "color": "#88AA66"},
                ),
                RecipeStep(tool="setup_camera", arguments={"location": [6, -6, 4]}),
                RecipeStep(tool="setup_three_point_lighting", arguments={}),
            ],
        )

    async def create_fix_plan(
        self,
        scene: SceneSpec,
        critique: CritiqueReport,
        *,
        previous_error=None,
        failed_step=None,
    ) -> FixPlan:
        raise AssertionError("critic outage must not enter the fix loop")


class _FailingCritic:
    async def evaluate(self, scene, renders, eval_spec) -> CritiqueReport:
        raise RuntimeError(
            "status_code: 503, model_name: gemini-3.5-flash, "
            "This model is currently experiencing high demand"
        )


def test_critic_outage_keeps_build_and_needs_review() -> None:
    """Vision API 503 must not restore checkpoint / wipe a finished build."""
    gateway = FakeGateway()
    orchestrator = ModelingOrchestrator(
        planner=FakePlanner(),
        code_expert=_CompleteBuildCodeExpert(),
        critic=_FailingCritic(),
        blender=gateway,
        hooks=build_default_hooks(),
    )
    state = WorkflowState(
        run_id="critic_outage",
        brief=UserBrief(goal="a simple cube"),
        eval_spec=EvalSpec(checks=[EvalCheck(type="composition")], minimum_score=0.75),
        max_iterations=3,
    )

    final = asyncio.run(orchestrator.run(state))

    assert final.status == RunStatus.NEEDS_REVIEW
    assert gateway.restored == 0
    assert gateway.render_count == 1
    assert any(o["name"] == "hero_cube" for o in gateway.objects)
    assert final.critique is not None
    assert final.critique.issues[0].category == "critic_unavailable"
    assert any("visual critique unavailable" in e for e in final.events)
