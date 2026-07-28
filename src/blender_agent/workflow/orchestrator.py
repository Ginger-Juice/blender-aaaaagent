from __future__ import annotations

from blender_agent.agents.protocols import BlenderCodeAgent, PlannerAgent, VisualCriticAgent
from blender_agent.agents.reasoning import make_reasoning_entry
from blender_agent.hooks.base import HookContext, HookEvent, HookRegistry
from blender_agent.models.specs import CritiqueIssue, CritiqueReport, RecipeStep, Severity
from blender_agent.tools.blender import BlenderGateway
from blender_agent.verify.deterministic import CheckFailure, verify
from blender_agent.workflow.state import RunStatus, WorkflowState

_EXEC_RETRIES = 3


class ModelingOrchestrator:
    """A small explicit state machine; replace it only when workflow complexity requires it."""

    def __init__(
        self,
        planner: PlannerAgent,
        code_expert: BlenderCodeAgent,
        critic: VisualCriticAgent,
        blender: BlenderGateway,
        hooks: HookRegistry,
    ) -> None:
        self.planner = planner
        self.code_expert = code_expert
        self.critic = critic
        self.blender = blender
        self.hooks = hooks

    async def run(self, state: WorkflowState) -> WorkflowState:
        try:
            await self._build(state)
            return await self._validate_and_improve(state, before_score=None)
        except Exception as exc:
            return await self._fail(state, exc)

    async def continue_run(
        self,
        state: WorkflowState,
        message: str,
        *,
        max_iterations: int | None = None,
    ) -> WorkflowState:
        """Apply a user follow-up on an existing task without starting a new run_id.

        Each follow-up resets the fix budget so the run can do a full cycle:
        model/apply → score → fix → score → … up to ``max_iterations`` 修正 rounds
        (same meaning as a fresh task's ``max_iterations``).
        """
        text = message.strip()
        if not text:
            raise ValueError("follow-up message is empty")

        state.follow_ups.append(text)
        state.events.append(f"user_followup: {text[:300]}")
        # Fresh correction budget for this user input (not "current + N").
        state.iteration = 0
        if max_iterations is not None:
            state.max_iterations = max(1, max_iterations)

        try:
            if state.scene is None:
                # Planning never finished — fold feedback into the brief and rebuild.
                state.brief.goal = (
                    f"{state.brief.goal}\n\n## 用户补充/修正\n{text}"
                )
                state.status = RunStatus.CREATED
                await self._build(state)
                return await self._validate_and_improve(state, before_score=None)

            # Scene exists: apply the user's request as this round's modeling step,
            # then enter score → fix → score … for up to max_iterations 修正.
            state.snapshot = await self.blender.inspect_scene()
            if not state.checkpoint:
                state.checkpoint = await self.blender.checkpoint(state.run_id)

            state.critique = CritiqueReport(
                overall_score=0.0,
                issues=[
                    CritiqueIssue(
                        category="user_feedback",
                        severity=Severity.HIGH,
                        evidence=text,
                        suggestion=text,
                        confidence=1.0,
                    )
                ],
                reasoning=f"User follow-up: {text[:200]}",
            )
            await self._apply_fix(state)
            # iteration stays 0: user apply is the 建模 step; subsequent
            # auto-fixes count toward max_iterations 修正 rounds.
            return await self._validate_and_improve(state, before_score=None)
        except Exception as exc:
            return await self._fail(state, exc)

    async def _validate_and_improve(
        self,
        state: WorkflowState,
        *,
        before_score: float | None,
    ) -> WorkflowState:
        while True:
            assert state.scene is not None and state.snapshot is not None
            failures = verify(state.scene, state.snapshot)
            if failures:
                state.critique = self._report_from_failures(failures)
                state.events.append(
                    f"deterministic checks failed: {[f.check for f in failures]}"
                )
            else:
                try:
                    await self._render_and_critique(state)
                except Exception as exc:
                    state.events.append(
                        f"visual critique unavailable: {type(exc).__name__}: {exc}"
                    )
                    state.critique = CritiqueReport(
                        overall_score=0.0,
                        issues=[
                            CritiqueIssue(
                                category="critic_unavailable",
                                severity=Severity.HIGH,
                                evidence=str(exc)[:500],
                                suggestion=(
                                    "Geometry was built and rendered; retry "
                                    "critique when the vision model is available"
                                ),
                                confidence=1.0,
                            )
                        ],
                    )
                    state.status = RunStatus.NEEDS_REVIEW
                    await self.hooks.emit(
                        HookEvent.ON_FAILURE,
                        self._context(state, error=str(exc)),
                    )
                    return state
            assert state.critique is not None

            if before_score is not None:
                context = self._context(
                    state,
                    before_score=before_score,
                    report=state.critique.model_dump(),
                )
                await self.hooks.emit(HookEvent.AFTER_FIX, context)
                if not context.payload.get("improved", True):
                    assert state.checkpoint is not None
                    await self.blender.restore(state.checkpoint)
                    state.events.append("fix rejected: minimum improvement not reached")
                    state.status = RunStatus.NEEDS_REVIEW
                    return state

            # Fresh user_feedback critiques must go through a fix round before
            # they can count as a visual success.
            user_driven = any(
                i.category == "user_feedback" for i in state.critique.issues
            )
            passed = (
                not failures
                and not user_driven
                and state.critique.overall_score >= state.eval_spec.minimum_score
            )
            if passed:
                state.status = RunStatus.SUCCEEDED
                await self.hooks.emit(HookEvent.ON_SUCCESS, self._context(state))
                return state

            if state.iteration >= state.max_iterations:
                state.status = RunStatus.NEEDS_REVIEW
                return state

            before_score = state.critique.overall_score
            await self._apply_fix(state)
            state.iteration += 1

    async def _fail(self, state: WorkflowState, exc: Exception) -> WorkflowState:
        # Only roll back while still planning/building. After a successful
        # build, keep the scene and ask for review instead of wiping work.
        preserve_scene = state.status not in {
            RunStatus.CREATED,
            RunStatus.PLANNING,
            RunStatus.BUILDING,
        }
        if state.checkpoint and not preserve_scene:
            await self.blender.restore(state.checkpoint)
            state.status = RunStatus.FAILED
        else:
            state.status = RunStatus.NEEDS_REVIEW
        state.events.append(f"failure: {type(exc).__name__}: {exc}")
        await self.hooks.emit(HookEvent.ON_FAILURE, self._context(state, error=str(exc)))
        return state

    async def _build(self, state: WorkflowState) -> None:
        state.status = RunStatus.PLANNING
        # Inspect first so planner/code expert can imitate live objects and
        # avoid planning a destructive rebuild of existing content.
        state.snapshot = await self.blender.inspect_scene()
        state.events.append(
            f"live_scene_before_plan: {len(state.snapshot.objects)} objects"
        )
        await self.hooks.emit(HookEvent.BEFORE_PLAN, self._context(state))
        state.scene = await self.planner.create_scene_spec(
            state.brief, live_scene=state.snapshot
        )
        self._record_agent_reasoning(
            state,
            role="planner",
            text=state.scene.reasoning,
            agent=self.planner,
        )
        if state.scene.build_guide:
            state.events.append(
                f"planner_build_guide: {len(state.scene.build_guide)} steps"
            )

        # Plan validation with regeneration: LLMs occasionally violate plan
        # rules; give the code expert a bounded number of fresh attempts.
        last_error: Exception | None = None
        for _attempt in range(3):
            state.action_plan = await self.code_expert.create_action_plan(
                state.scene, live_scene=state.snapshot
            )
            self._record_agent_reasoning(
                state,
                role="code_expert",
                text=state.action_plan.reasoning,
                agent=self.code_expert,
            )
            try:
                await self.hooks.emit(
                    HookEvent.AFTER_PLAN,
                    self._context(state, plan=state.action_plan.model_dump()),
                )
                last_error = None
                break
            except (PermissionError, ValueError) as exc:
                last_error = exc
                state.events.append(f"plan rejected, regenerating: {exc}")
        if last_error is not None:
            raise last_error

        # No-op unless workflow.reset_scene_per_task is explicitly enabled.
        await self.blender.reset_scene()
        state.checkpoint = await self.blender.checkpoint(state.run_id)
        state.status = RunStatus.BUILDING
        await self._execute_steps_with_retry(state, phase="build")

        state.status = RunStatus.VERIFYING
        state.snapshot = await self.blender.inspect_scene()

    async def _render_and_critique(self, state: WorkflowState) -> None:
        assert state.scene is not None
        state.status = RunStatus.RENDERING
        await self.hooks.emit(HookEvent.BEFORE_RENDER, self._context(state))
        focus_ids = [obj.id for obj in state.scene.objects]
        state.renders = await self.blender.render_bundle(
            state.run_id, focus_object_ids=focus_ids
        )
        await self.hooks.emit(HookEvent.AFTER_RENDER, self._context(state))

        state.status = RunStatus.CRITIQUING
        state.critique = await self.critic.evaluate(
            state.scene,
            state.renders,
            state.eval_spec,
        )
        self._record_agent_reasoning(
            state,
            role="critic",
            text=state.critique.reasoning,
            agent=self.critic,
        )

    async def _apply_fix(self, state: WorkflowState) -> None:
        assert state.scene is not None
        assert state.critique is not None
        assert state.checkpoint is not None
        state.status = RunStatus.FIXING
        fix_plan = await self.code_expert.create_fix_plan(state.scene, state.critique)
        state.fix_plan = fix_plan
        self._record_agent_reasoning(
            state,
            role="fix",
            text=fix_plan.rationale,
            agent=self.code_expert,
        )

        await self.hooks.emit(
            HookEvent.BEFORE_FIX,
            self._context(state, checkpoint=state.checkpoint, fix_plan=fix_plan.model_dump()),
        )
        state.checkpoint = await self.blender.checkpoint(state.run_id)

        previous_error: str | None = None
        failed_step: dict | None = None
        for attempt in range(_EXEC_RETRIES):
            if attempt > 0:
                await self.blender.restore(state.checkpoint)
                assert state.critique is not None
                fix_plan = await self.code_expert.create_fix_plan(
                    state.scene,
                    state.critique,
                    previous_error=previous_error,
                    failed_step=failed_step,
                )
                state.fix_plan = fix_plan
                self._record_agent_reasoning(
                    state,
                    role="fix",
                    text=fix_plan.rationale,
                    agent=self.code_expert,
                )
                state.events.append(
                    f"fix regenerated after tool error (attempt {attempt + 1}): "
                    f"{previous_error}"
                )
                await self.hooks.emit(
                    HookEvent.BEFORE_FIX,
                    self._context(
                        state,
                        checkpoint=state.checkpoint,
                        fix_plan=fix_plan.model_dump(),
                    ),
                )

            failed = await self._run_steps(state, fix_plan.steps)
            if failed is None:
                state.snapshot = await self.blender.inspect_scene()
                return
            previous_error = failed[1]
            failed_step = failed[0].model_dump()
            state.events.append(
                f"fix step failed, retrying with model feedback: {previous_error}"
            )

        raise RuntimeError(
            f"fix failed after {_EXEC_RETRIES} attempts: {previous_error}"
        )

    async def _execute_steps_with_retry(self, state: WorkflowState, *, phase: str) -> None:
        """Run action_plan steps; on tool failure, restore + ask model to regenerate."""
        assert state.scene is not None
        assert state.action_plan is not None
        assert state.checkpoint is not None

        previous_error: str | None = None
        failed_step: dict | None = None
        for attempt in range(_EXEC_RETRIES):
            if attempt > 0:
                await self.blender.restore(state.checkpoint)
                state.action_plan = await self.code_expert.create_action_plan(
                    state.scene,
                    live_scene=state.snapshot,
                    previous_error=previous_error,
                    failed_step=failed_step,
                )
                self._record_agent_reasoning(
                    state,
                    role="code_expert",
                    text=state.action_plan.reasoning,
                    agent=self.code_expert,
                )
                try:
                    await self.hooks.emit(
                        HookEvent.AFTER_PLAN,
                        self._context(state, plan=state.action_plan.model_dump()),
                    )
                except (PermissionError, ValueError) as exc:
                    previous_error = str(exc)
                    failed_step = None
                    state.events.append(f"{phase} regenerated plan rejected: {exc}")
                    continue
                state.events.append(
                    f"{phase} plan regenerated after tool error "
                    f"(attempt {attempt + 1}): {previous_error}"
                )

            failed = await self._run_steps(state, state.action_plan.steps)
            if failed is None:
                return
            previous_error = failed[1]
            failed_step = failed[0].model_dump()
            state.events.append(
                f"{phase} step failed, retrying with model feedback: {previous_error}"
            )

        raise RuntimeError(
            f"{phase} failed after {_EXEC_RETRIES} attempts: {previous_error}"
        )

    async def _run_steps(
        self, state: WorkflowState, steps: list[RecipeStep]
    ) -> tuple[RecipeStep, str] | None:
        """Execute steps. Returns (failed_step, error) or None on full success."""
        for step in steps:
            await self.hooks.emit(
                HookEvent.BEFORE_TOOL_CALL,
                self._context(state, step=step.model_dump()),
            )
            result = await self.blender.execute(step)
            if not result.success:
                message = f"{result.error_code or 'tool_error'}: {result.message}"
                await self.hooks.emit(
                    HookEvent.AFTER_TOOL_CALL,
                    self._context(state, result=result.model_dump()),
                )
                return step, message
            await self.hooks.emit(
                HookEvent.AFTER_TOOL_CALL,
                self._context(state, result=result.model_dump()),
            )
        return None

    def _record_agent_reasoning(
        self,
        state: WorkflowState,
        *,
        role: str,
        text: str,
        agent: object,
    ) -> None:
        model = getattr(agent, "last_model", None)
        source = getattr(agent, "last_reasoning_source", "structured")
        if model:
            key = "code_expert" if role in {"code_expert", "fix"} else role
            state.model_choice[key] = str(model)
            if role == "fix":
                state.model_choice["fix"] = str(model)
        entry = make_reasoning_entry(
            role=role,
            text=text or "",
            source=source,
            iteration=state.iteration,
            model=str(model) if model else None,
        )
        if entry is not None:
            state.reasoning.append(entry)
            state.events.append(f"reasoning:{role}:{entry.source}")

    @staticmethod
    def _report_from_failures(failures: list[CheckFailure]) -> CritiqueReport:
        """Deterministic failures are expressed in CritiqueReport form so the
        FixPlan path is identical for both validation legs."""
        return CritiqueReport(
            overall_score=0.0,
            issues=[
                CritiqueIssue(
                    category=f"deterministic:{failure.check}",
                    severity=Severity.CRITICAL,
                    target=failure.target,
                    evidence=failure.detail,
                    suggestion="Fix the scene so the deterministic check passes",
                    confidence=1.0,
                )
                for failure in failures
            ],
        )

    @staticmethod
    def _context(state: WorkflowState, **payload: object) -> HookContext:
        return HookContext(
            run_id=state.run_id,
            iteration=state.iteration,
            payload=dict(payload),
        )
