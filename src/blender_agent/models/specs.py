from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class UserBrief(BaseModel):
    goal: str
    references: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    preferred_style: str | None = None


class SceneObjectSpec(BaseModel):
    id: str
    kind: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    material: str | None = None


class ReasoningEntry(BaseModel):
    """Captured model thinking / structured rationale for UI and run_record."""

    role: str  # planner | code_expert | critic | fix
    text: str
    source: str = "structured"  # thinking_part | structured | merged
    iteration: int = 0
    model: str | None = None


class SceneSpec(BaseModel):
    name: str
    objects: list[SceneObjectSpec]
    camera: dict[str, Any] = Field(default_factory=dict)
    lighting: dict[str, Any] = Field(default_factory=dict)
    render: dict[str, Any] = Field(default_factory=dict)
    acceptance_criteria: list[str] = Field(default_factory=list)
    # Ordered modeling guidance for the code expert (especially when no skill matched).
    build_guide: list[str] = Field(default_factory=list)
    # Short decision rationale (not fed into downstream tool prompts as CoT).
    reasoning: str = ""


class RecipeParameter(BaseModel):
    type: str
    default: Any = None
    description: str | None = None


class RecipeStep(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    requires_approval: bool = False


class RecipeSpec(BaseModel):
    name: str
    version: str = "0.1.0"
    description: str = ""
    parameters: dict[str, RecipeParameter] = Field(default_factory=dict)
    steps: list[RecipeStep]
    successful_runs: int = 0
    verified: bool = False


class EvalCheck(BaseModel):
    type: str
    target: str | None = None
    threshold: float | None = None
    description: str | None = None


class EvalSpec(BaseModel):
    checks: list[EvalCheck]
    minimum_score: float = Field(default=0.75, ge=0, le=1)


class ActionPlan(BaseModel):
    scene: SceneSpec
    steps: list[RecipeStep]
    reasoning: str = ""


class RenderBundle(BaseModel):
    beauty: str
    views: list[str] = Field(default_factory=list)
    clay: str | None = None
    depth: str | None = None
    normal: str | None = None
    object_id: str | None = None


class CritiqueIssue(BaseModel):
    category: str
    severity: Severity
    target: str | None = None
    evidence: str
    suggestion: str
    confidence: float = Field(ge=0, le=1)


class CritiqueReport(BaseModel):
    overall_score: float = Field(ge=0, le=1)
    issues: list[CritiqueIssue] = Field(default_factory=list)
    reasoning: str = ""


class FixPlan(BaseModel):
    source_score: float = Field(ge=0, le=1)
    steps: list[RecipeStep] = Field(default_factory=list)
    rationale: str
