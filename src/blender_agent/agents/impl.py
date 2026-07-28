from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from pydantic_ai import Agent, AgentRetries, BinaryContent

from blender_agent.agents.model_router import resolve_role_chain, run_with_model_fallback
from blender_agent.agents.reasoning import apply_merged_reasoning
from blender_agent.config import Settings
from blender_agent.models.specs import (
    ActionPlan,
    CritiqueReport,
    EvalSpec,
    FixPlan,
    RecipeStep,
    RenderBundle,
    SceneSpec,
    UserBrief,
)
from blender_agent.skills.loader import Skill, SkillLoader
from blender_agent.tools.blender import SceneSnapshot
from blender_agent.tools.socket_gateway import AVAILABLE_TOOLS

ModelEventCallback = Callable[[str, str, int, BaseException | None], None]

# Structured-output validation often needs a few repair attempts; default is 1.
_OUTPUT_RETRIES = AgentRetries(output=3)


class ActionPlanDraft(BaseModel):
    """Lighter code-expert output: avoid re-emitting the full nested SceneSpec."""

    steps: list[RecipeStep] = Field(default_factory=list)
    reasoning: str = ""


_REASONING_HINT = (
    "Also fill the `reasoning` field with a short decision rationale "
    "(key choices and why). Keep it concise; do not repeat full step lists."
)

_PLANNER_INSTRUCTIONS = f"""\
You are the scene planner of a Blender modeling team.
Turn the user's brief into a SceneSpec describing ONLY the NEW objects /
changes requested — never recreate or delete the whole existing scene.

Rules:
- Give every NEW object a stable, snake_case ASCII `id` that does not collide
  with names already present in the live scene snapshot (e.g. bamboo_leaf_002,
  not Chinese characters — tool plans are more reliable with ASCII ids).
- `kind` is one of: cube, sphere, cylinder, plane, cone, torus, block,
  monkey, suzanne, blade.
- Express sizes in meters via parameters (size, radius, width/depth/height,
  or length/width for blade).
- When imitating an existing object, study the live scene snapshot (name,
  dimensions, materials, modifiers) and reflect the approach in
  acceptance_criteria and build_guide.
- Place new objects at an offset so they do not bury into existing geometry.
- Do NOT plan deletion of existing objects unless the user explicitly asks.
- Camera/lighting: if the live scene already has CAMERA and LIGHT, prefer
  "keep existing camera/lights".
- acceptance_criteria must be concrete and checkable.
- build_guide: ordered modeling steps for the code expert using ONLY the
  available tool names (create_primitive, create_blade_surface,
  assign_material, add_modifier, set_transform, setup_camera,
  setup_three_point_lighting, …). Always fill this when no team skill
  matched; also fill it when the procedure is non-obvious.
- Do NOT put Edit Mode / proportional editing / Loop Cut / sculpt UI steps
  in build_guide — those require run_arbitrary_python and will be rejected.
  Express organic thin shapes via create_blade_surface + modifiers instead.
- {_REASONING_HINT}

Never refuse a task. If unsure, decompose into the best feasible SceneSpec
plus a clear build_guide — do not fail empty-handed.
Do not write Blender Python. Output only the SceneSpec.
"""

_CODE_EXPERT_INSTRUCTIONS = f"""\
You are the Blender build expert. Convert a SceneSpec (+ build_guide) into
an ActionPlanDraft of tool steps (steps + short reasoning only — do NOT
re-emit the full SceneSpec).
Available tools (use exactly these names): {", ".join(AVAILABLE_TOOLS)}.
Rules (argument names are exact):
- create_primitive/create_block: object_id, kind, location [x,y,z], and
  size or width/depth/height/radius. Cylinder/cone: radius + height.
- create_blade_surface: object_id, length, width, optional tip_sharpness,
  location. Use for elongated thin blade/leaf outlines (kind=blade).
- assign_material / set_transform / add_modifier / delete_object: use `target`
  (not object_name).
- add_modifier: target, kind (SUBSURF, SOLIDIFY, BEVEL, …), optional options.
- setup_instance_on_points: target, instance, optional scale, align_to_normal.
- setup_camera / setup_three_point_lighting / set_world_background: only if
  the live scene lacks camera/lights or the user asked to change them.
- Follow SceneSpec.build_guide when present — it is the planner's procedure.
- NEVER use run_arbitrary_python unless requires_approval=true.
- Keep plans minimal; do not delete existing scene content unless approved.
- Prefer ASCII snake_case object_id values when the SceneSpec id is non-ASCII
  only if you must rename — otherwise copy SceneSpec object ids exactly.
- {_REASONING_HINT}
"""

_FIX_INSTRUCTIONS = f"""\
You are the Blender fix expert. Given a SceneSpec and a CritiqueReport,
produce the smallest FixPlan that addresses the highest-severity issues first.
Available tools: {", ".join(AVAILABLE_TOOLS)}.
- Prefer set_transform / assign_material / add_modifier over rebuilds.
- delete_object needs requires_approval=true.
- Address objects with `target` (not object_name).
- add_modifier uses `kind` (not modifier_type).
- If previous_error is provided, fix that exact tool-call mistake and retry.
- Put a short decision rationale in `rationale`.
- If CritiqueReport has category=user_feedback, treat evidence/suggestion as
  the user's explicit revision request and prioritize it.
"""

_CRITIC_INSTRUCTIONS = f"""\
You are a strict but fair visual critic for 3D renders.
You receive the SceneSpec, the evaluation checks, and render images
(beauty first, then alternative views).
Score overall_score in [0,1]: 1.0 flawless, 0.75 acceptable, below 0.5 has
serious problems. For every issue give: category (geometry, proportion,
material, lighting, composition, spec_mismatch), severity, the target object
id when identifiable, concrete visual evidence, an actionable suggestion,
and your confidence. Judge only what is visible; do not invent issues.
- {_REASONING_HINT}
"""


def _format_live_scene(live_scene: SceneSnapshot | None) -> str:
    if live_scene is None:
        return "Live scene: (unavailable)"
    return (
        "Live Blender scene snapshot (DO NOT delete these objects):\n"
        f"{live_scene.model_dump_json(indent=2)}"
    )


def _format_skills(skills: list[Skill]) -> str:
    if not skills:
        return (
            "Matched team skills: NONE.\n"
            "Because no skill matched, you MUST decompose the task:\n"
            "- Produce a complete SceneSpec for the NEW work.\n"
            "- Fill build_guide with an ordered, actionable modeling procedure\n"
            "  the code expert can follow (tools, order, modifiers, materials,\n"
            "  whether to keep existing camera/lights).\n"
            "Do not fail or refuse."
        )
    blocks = ["Matched team skills (follow when applicable):"]
    for skill in skills:
        blocks.append(f"### Skill: {skill.name}\n{skill.content}")
    return "\n\n".join(blocks)


def _scene_json_for_prompt(scene: SceneSpec) -> str:
    return scene.model_dump_json(indent=2, exclude={"reasoning"})


def _critique_json_for_prompt(critique: CritiqueReport) -> str:
    return critique.model_dump_json(indent=2, exclude={"reasoning"})


class PydanticAIPlanner:
    def __init__(
        self,
        settings: Settings,
        skills: SkillLoader | None = None,
        *,
        preferred_model: str | None = None,
        fallback_chain: list[str] | None = None,
        on_model_event: ModelEventCallback | None = None,
    ) -> None:
        self._skills = skills
        self._settings = settings
        self._chain = fallback_chain or resolve_role_chain(
            settings, "planner", preferred_model
        )
        self._retries = settings.models.retries_per_model
        self._on_model_event = on_model_event
        self.last_model: str | None = None
        self.last_reasoning_source: str = "structured"

    async def create_scene_spec(
        self,
        brief: UserBrief,
        *,
        live_scene: SceneSnapshot | None = None,
    ) -> SceneSpec:
        matched = self._skills.match(brief.goal) if self._skills else []
        prompt = (
            f"Goal: {brief.goal}\n"
            f"Style: {brief.preferred_style or 'unspecified'}\n"
            f"Constraints: {brief.constraints or 'none'}\n"
            f"References: {brief.references or 'none'}\n\n"
            f"{_format_live_scene(live_scene)}\n\n"
            f"{_format_skills(matched)}"
        )

        async def run_once(model_id: str) -> Any:
            agent = Agent(
                model_id,
                output_type=SceneSpec,
                instructions=_PLANNER_INSTRUCTIONS,
                retries=_OUTPUT_RETRIES,
            )
            return await agent.run(prompt)

        result, used = await run_with_model_fallback(
            run_once,
            chain=self._chain,
            retries_per_model=self._retries,
            on_attempt=lambda model, attempt, err: self._emit(
                "planner", model, attempt, err
            ),
        )
        self.last_model = used
        scene = result.output
        _, source = apply_merged_reasoning(scene, result)
        self.last_reasoning_source = source
        if not matched and not scene.build_guide and scene.acceptance_criteria:
            scene.build_guide = [
                "Follow acceptance_criteria in order using available tools.",
                *scene.acceptance_criteria,
            ]
        return scene

    def _emit(
        self, role: str, model: str, attempt: int, err: BaseException | None
    ) -> None:
        if self._on_model_event is not None:
            self._on_model_event(role, model, attempt, err)


class PydanticAICodeExpert:
    def __init__(
        self,
        settings: Settings,
        skills: SkillLoader | None = None,
        *,
        preferred_model: str | None = None,
        fallback_chain: list[str] | None = None,
        on_model_event: ModelEventCallback | None = None,
    ) -> None:
        self._skills = skills
        self._settings = settings
        self._chain = fallback_chain or resolve_role_chain(
            settings, "code_expert", preferred_model
        )
        self._retries = settings.models.retries_per_model
        self._on_model_event = on_model_event
        self.last_model: str | None = None
        self.last_reasoning_source: str = "structured"

    async def create_action_plan(
        self,
        scene: SceneSpec,
        *,
        live_scene: SceneSnapshot | None = None,
        previous_error: str | None = None,
        failed_step: dict | None = None,
    ) -> ActionPlan:
        guide = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(scene.build_guide))
        prompt = (
            f"SceneSpec (objects to CREATE/CHANGE):\n{_scene_json_for_prompt(scene)}\n\n"
            f"Planner build_guide:\n{guide or '(none — derive steps from SceneSpec)'}\n\n"
            f"{_format_live_scene(live_scene)}"
        )
        if previous_error:
            prompt += (
                "\n\n## Previous execution failed — regenerate a corrected plan\n"
                f"Failed step: {failed_step}\n"
                f"Error: {previous_error}\n"
                "Use exact argument names: target= (not object_name), "
                "kind= for add_modifier (not modifier_type)."
            )
        if self._skills:
            match_text = " ".join(
                [
                    scene.name,
                    *scene.acceptance_criteria,
                    *scene.build_guide,
                    *(obj.kind for obj in scene.objects),
                ]
            )
            prompt = self._skills.augment_prompt(match_text, prompt)

        async def run_once(model_id: str) -> Any:
            agent = Agent(
                model_id,
                output_type=ActionPlanDraft,
                instructions=_CODE_EXPERT_INSTRUCTIONS,
                retries=_OUTPUT_RETRIES,
            )
            return await agent.run(prompt)

        result, used = await run_with_model_fallback(
            run_once,
            chain=self._chain,
            retries_per_model=self._retries,
            on_attempt=lambda model, attempt, err: self._emit(
                "code_expert", model, attempt, err
            ),
        )
        self.last_model = used
        raw = result.output
        _, source = apply_merged_reasoning(raw, result)
        self.last_reasoning_source = source
        return ActionPlan(scene=scene, steps=raw.steps, reasoning=raw.reasoning)

    async def create_fix_plan(
        self,
        scene: SceneSpec,
        critique: CritiqueReport,
        *,
        previous_error: str | None = None,
        failed_step: dict | None = None,
    ) -> FixPlan:
        prompt = (
            f"SceneSpec:\n{_scene_json_for_prompt(scene)}\n\n"
            f"CritiqueReport:\n{_critique_json_for_prompt(critique)}"
        )
        if previous_error:
            prompt += (
                "\n\n## Previous fix execution failed — regenerate a corrected FixPlan\n"
                f"Failed step: {failed_step}\n"
                f"Error: {previous_error}\n"
                "Use target= (not object_name); add_modifier kind= (not modifier_type)."
            )

        async def run_once(model_id: str) -> Any:
            agent = Agent(
                model_id,
                output_type=FixPlan,
                instructions=_FIX_INSTRUCTIONS,
                retries=_OUTPUT_RETRIES,
            )
            return await agent.run(prompt)

        result, used = await run_with_model_fallback(
            run_once,
            chain=self._chain,
            retries_per_model=self._retries,
            on_attempt=lambda model, attempt, err: self._emit(
                "fix", model, attempt, err
            ),
        )
        self.last_model = used
        fix = result.output
        _, source = apply_merged_reasoning(fix, result, field="rationale")
        self.last_reasoning_source = source
        return fix

    def _emit(
        self, role: str, model: str, attempt: int, err: BaseException | None
    ) -> None:
        if self._on_model_event is not None:
            self._on_model_event(role, model, attempt, err)


class PydanticAIVisualCritic:
    def __init__(
        self,
        settings: Settings,
        *,
        preferred_model: str | None = None,
        fallback_chain: list[str] | None = None,
        on_model_event: ModelEventCallback | None = None,
    ) -> None:
        self._settings = settings
        self._chain = fallback_chain or resolve_role_chain(
            settings, "critic", preferred_model
        )
        self._retries = settings.models.retries_per_model
        self._on_model_event = on_model_event
        self.last_model: str | None = None
        self.last_reasoning_source: str = "structured"

    async def evaluate(
        self,
        scene: SceneSpec,
        renders: RenderBundle,
        eval_spec: EvalSpec,
    ) -> CritiqueReport:
        parts: list[object] = [
            "Evaluate these renders.\n"
            f"SceneSpec:\n{_scene_json_for_prompt(scene)}\n\n"
            f"Checks:\n{eval_spec.model_dump_json(indent=2)}\n\n"
            "Images follow in order: beauty, then extra views."
        ]
        for path_str in [renders.beauty, *renders.views]:
            path = Path(path_str)
            if path.is_file():
                parts.append(BinaryContent(data=path.read_bytes(), media_type="image/png"))

        async def run_once(model_id: str) -> Any:
            agent = Agent(
                model_id,
                output_type=CritiqueReport,
                instructions=_CRITIC_INSTRUCTIONS,
                retries=_OUTPUT_RETRIES,
            )
            return await agent.run(parts)

        result, used = await run_with_model_fallback(
            run_once,
            chain=self._chain,
            retries_per_model=self._retries,
            on_attempt=lambda model, attempt, err: self._emit(
                "critic", model, attempt, err
            ),
        )
        self.last_model = used
        report = result.output
        _, source = apply_merged_reasoning(report, result)
        self.last_reasoning_source = source
        return report

    def _emit(
        self, role: str, model: str, attempt: int, err: BaseException | None
    ) -> None:
        if self._on_model_event is not None:
            self._on_model_event(role, model, attempt, err)
