"""PlanSafetyHook must block unapproved destructive tools."""

from __future__ import annotations

import asyncio

import pytest

from blender_agent.hooks.base import HookContext, HookEvent
from blender_agent.hooks.defaults import PlanSafetyHook, build_default_hooks
from blender_agent.models.specs import ActionPlan, RecipeStep, SceneSpec


def test_delete_object_requires_approval() -> None:
    hook = PlanSafetyHook()
    plan = ActionPlan(
        scene=SceneSpec(name="t", objects=[]),
        steps=[
            RecipeStep(tool="delete_object", arguments={"target": "花瓣"}),
        ],
    )
    context = HookContext(run_id="r", iteration=0, payload={"plan": plan.model_dump()})
    with pytest.raises(PermissionError, match="delete_object"):
        asyncio.run(hook(context))


def test_delete_object_allowed_with_approval() -> None:
    hooks = build_default_hooks()
    plan = ActionPlan(
        scene=SceneSpec(name="t", objects=[]),
        steps=[
            RecipeStep(
                tool="delete_object",
                arguments={"target": "花瓣"},
                requires_approval=True,
            ),
        ],
    )
    context = HookContext(run_id="r", iteration=0, payload={"plan": plan.model_dump()})
    asyncio.run(hooks.emit(HookEvent.AFTER_PLAN, context))
