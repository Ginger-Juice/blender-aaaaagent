"""Tests for scene-inspect routing and the read-only inspect orchestrator."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from blender_agent.models.specs import EvalCheck, EvalSpec, RecipeStep, RenderBundle, UserBrief
from blender_agent.tools.blender import SceneSnapshot, ToolResult
from blender_agent.workflow.inspect_orchestrator import (
    SceneInspectOrchestrator,
    summarize_snapshot,
)
from blender_agent.workflow.router import (
    TaskMode,
    regex_hint,
    regex_resolve_task_mode,
    resolve_task_mode,
)
from blender_agent.workflow.state import RunStatus, WorkflowState


@pytest.mark.parametrize(
    ("goal", "requested", "expected"),
    [
        ("看一下当前场景有哪些元素", TaskMode.AUTO, TaskMode.INSPECT),
        ("list the objects in the scene", TaskMode.AUTO, TaskMode.INSPECT),
        ("what's in the scene", TaskMode.AUTO, TaskMode.INSPECT),
        ("inspect the scene", TaskMode.AUTO, TaskMode.INSPECT),
        ("做一个赛博朋克立方体", TaskMode.AUTO, TaskMode.MODEL),
        ("仿照场景中花瓣建模方式，建一个竹蜻蜓叶子", TaskMode.AUTO, TaskMode.MODEL),
        ("看一下当前场景有哪些元素", TaskMode.MODEL, TaskMode.MODEL),
        ("做一个赛博朋克立方体", TaskMode.INSPECT, TaskMode.INSPECT),
    ],
)
def test_regex_resolve_task_mode(goal: str, requested: TaskMode, expected: TaskMode) -> None:
    assert regex_resolve_task_mode(goal, requested) is expected


def test_regex_hint_none_when_no_patterns() -> None:
    assert regex_hint("调整一下渲染采样") is None


@pytest.mark.parametrize(
    ("goal", "llm_mode", "expected"),
    [
        # LLM inspect + regex model → prefer model
        ("仿照场景中花瓣建模方式，建一个竹蜻蜓叶子", TaskMode.INSPECT, TaskMode.MODEL),
        # LLM inspect + regex inspect → inspect
        ("看一下当前场景有哪些元素", TaskMode.INSPECT, TaskMode.INSPECT),
        # LLM model + regex inspect conflict → model
        ("看一下当前场景有哪些元素", TaskMode.MODEL, TaskMode.MODEL),
        # LLM model, no strong regex → model
        ("调整一下材质颜色偏暖", TaskMode.MODEL, TaskMode.MODEL),
        # LLM inspect, no regex → inspect
        ("场景里现在是什么情况", TaskMode.INSPECT, TaskMode.INSPECT),
    ],
)
def test_resolve_task_mode_llm_then_regex(
    goal: str, llm_mode: TaskMode, expected: TaskMode
) -> None:
    async def classify(_goal: str) -> TaskMode:
        return llm_mode

    resolved = asyncio.run(resolve_task_mode(goal, TaskMode.AUTO, classify=classify))
    assert resolved is expected


def test_resolve_task_mode_falls_back_to_regex_when_llm_fails() -> None:
    async def classify(_goal: str) -> TaskMode:
        raise RuntimeError("llm down")

    resolved = asyncio.run(
        resolve_task_mode("看一下当前场景有哪些元素", TaskMode.AUTO, classify=classify)
    )
    assert resolved is TaskMode.INSPECT


def test_summarize_snapshot_includes_counts() -> None:
    snapshot = SceneSnapshot(
        blend_file="/tmp/demo.blend",
        objects=[
            {"name": "Cube", "type": "MESH"},
            {"name": "Camera", "type": "CAMERA"},
            {"name": "Light", "type": "LIGHT"},
        ],
        cameras=[{"name": "Camera", "location": [0, 0, 5], "lens": 50.0}],
        lights=[{"name": "Light", "type": "AREA", "energy": 100.0, "location": [2, 2, 2]}],
        world={"color": [0.05, 0.05, 0.05], "strength": 1.0},
        scene_hash="abc",
    )
    summary = summarize_snapshot(snapshot)
    assert "3 object" in summary
    assert "Cube" in summary
    assert "Cameras: 1" in summary
    assert "Lights: 1" in summary
    assert "World background" in summary


class _InspectFakeGateway:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.objects: list[dict[str, Any]] = [
            {
                "name": "Cube",
                "type": "MESH",
                "location": [0, 0, 0],
                "dimensions": [2, 2, 2],
                "materials": [],
                "modifiers": [],
            },
            {
                "name": "Camera",
                "type": "CAMERA",
                "location": [0, -5, 2],
                "dimensions": [0, 0, 0],
                "materials": [],
                "modifiers": [],
            },
        ]

    async def health(self) -> bool:
        return True

    async def reset_scene(self) -> None:
        self.reset_calls += 1
        self.objects.clear()

    async def checkpoint(self, run_id: str) -> str:
        return f"/tmp/{run_id}/checkpoint.blend"

    async def restore(self, checkpoint: str) -> None:
        return None

    async def execute(self, step: RecipeStep) -> ToolResult:
        return ToolResult(success=False, error_code="forbidden", message=step.tool)

    async def inspect_scene(self) -> SceneSnapshot:
        cameras = [
            {"name": obj["name"], "location": obj["location"], "lens": 50.0}
            for obj in self.objects
            if obj["type"] == "CAMERA"
        ]
        lights = [
            {
                "name": obj["name"],
                "type": "POINT",
                "energy": 10.0,
                "location": obj["location"],
            }
            for obj in self.objects
            if obj["type"] == "LIGHT"
        ]
        return SceneSnapshot(
            blend_file="/tmp/live.blend",
            objects=list(self.objects),
            cameras=cameras,
            lights=lights,
            world={"color": [0.1, 0.1, 0.1], "strength": 0.5},
            scene_hash=str(len(self.objects)),
        )

    async def render_bundle(
        self, run_id: str, *, focus_object_ids: list[str] | None = None
    ) -> RenderBundle:
        raise AssertionError("inspect pipeline must not render")


def test_scene_inspect_orchestrator_is_read_only() -> None:
    gateway = _InspectFakeGateway()
    orchestrator = SceneInspectOrchestrator(blender=gateway)
    state = WorkflowState(
        run_id="inspect_test",
        brief=UserBrief(goal="看一下当前场景有哪些元素"),
        eval_spec=EvalSpec(
            checks=[EvalCheck(type="noop", description="n/a")],
            minimum_score=0.0,
        ),
        mode="inspect",
    )

    final = asyncio.run(orchestrator.run(state))

    assert final.status is RunStatus.SUCCEEDED
    assert gateway.reset_calls == 0
    assert final.snapshot is not None
    assert len(final.snapshot.objects) == 2
    assert any(event.startswith("summary:") for event in final.events)
    assert "mode: inspect" in final.events
