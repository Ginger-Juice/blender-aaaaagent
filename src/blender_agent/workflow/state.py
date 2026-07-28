from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from blender_agent.models.specs import (
    ActionPlan,
    CritiqueReport,
    EvalSpec,
    FixPlan,
    ReasoningEntry,
    RenderBundle,
    SceneSpec,
    UserBrief,
)
from blender_agent.tools.blender import SceneSnapshot


class RunStatus(str, Enum):
    CREATED = "created"
    PLANNING = "planning"
    BUILDING = "building"
    VERIFYING = "verifying"
    RENDERING = "rendering"
    CRITIQUING = "critiquing"
    FIXING = "fixing"
    SUCCEEDED = "succeeded"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkflowState(BaseModel):
    run_id: str
    brief: UserBrief
    eval_spec: EvalSpec
    status: RunStatus = RunStatus.CREATED
    mode: str = "auto"
    scene: SceneSpec | None = None
    action_plan: ActionPlan | None = None
    snapshot: SceneSnapshot | None = None
    renders: RenderBundle | None = None
    critique: CritiqueReport | None = None
    fix_plan: FixPlan | None = None
    checkpoint: str | None = None
    iteration: int = 0
    max_iterations: int = 3
    events: list[str] = Field(default_factory=list)
    reasoning: list[ReasoningEntry] = Field(default_factory=list)
    # Preferred + finally-used model ids for this run (planner/code_expert/critic).
    model_choice: dict[str, str] = Field(default_factory=dict)
    # User follow-up messages for continue/repair on this same task.
    follow_ups: list[str] = Field(default_factory=list)
