from __future__ import annotations

from pathlib import Path

from blender_agent.hooks.base import HookContext, HookEvent, HookRegistry
from blender_agent.models.specs import ActionPlan, CritiqueReport


class PlanSafetyHook:
    async def __call__(self, context: HookContext) -> None:
        plan = ActionPlan.model_validate(context.payload["plan"])
        if not plan.steps:
            raise ValueError("ActionPlan must contain at least one step")

        destructive = {
            "delete_all",
            "delete_object",
            "run_arbitrary_python",
            "system_command",
        }
        for step in plan.steps:
            if step.tool in destructive and not step.requires_approval:
                raise PermissionError(f"{step.tool} requires explicit approval")


class CheckpointRequiredHook:
    async def __call__(self, context: HookContext) -> None:
        checkpoint = context.payload.get("checkpoint")
        if not checkpoint or not Path(checkpoint).suffix == ".blend":
            raise ValueError("A .blend checkpoint is required before applying fixes")


class ImprovementHook:
    def __init__(self, minimum_improvement: float = 0.02) -> None:
        self.minimum_improvement = minimum_improvement

    async def __call__(self, context: HookContext) -> None:
        before = float(context.payload["before_score"])
        report = CritiqueReport.model_validate(context.payload["report"])
        context.payload["improved"] = report.overall_score - before >= self.minimum_improvement


def build_default_hooks(minimum_improvement: float = 0.02) -> HookRegistry:
    hooks = HookRegistry()
    hooks.register(HookEvent.AFTER_PLAN, PlanSafetyHook())
    hooks.register(HookEvent.BEFORE_FIX, CheckpointRequiredHook())
    hooks.register(HookEvent.AFTER_FIX, ImprovementHook(minimum_improvement))
    return hooks
