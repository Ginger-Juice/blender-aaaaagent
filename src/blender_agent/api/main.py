from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from blender_agent import __version__
from blender_agent.agents.impl import (
    PydanticAICodeExpert,
    PydanticAIPlanner,
    PydanticAIVisualCritic,
)
from blender_agent.agents.model_router import apply_default_model, catalog_allows
from blender_agent.api.tracking import (
    RunTracker,
    TrackedEvent,
    TrackedGateway,
    TrackedSkillLoader,
    TrackingHookRegistry,
)
from blender_agent.config import load_settings
from blender_agent.hooks.base import HookEvent
from blender_agent.hooks.loading import load_hooks
from blender_agent.models.specs import EvalCheck, EvalSpec, UserBrief
from blender_agent.skills.loader import SkillLoader
from blender_agent.tools.socket_gateway import AVAILABLE_TOOLS, BlenderSocketGateway
from blender_agent.workflow.inspect_orchestrator import SceneInspectOrchestrator
from blender_agent.workflow.orchestrator import ModelingOrchestrator
from blender_agent.workflow.router import TaskMode, resolve_task_mode
from blender_agent.workflow.state import RunStatus, WorkflowState

settings = load_settings()
app = FastAPI(title="Blender Agent", version=__version__)

# One Blender instance -> run tasks one at a time.
_run_slot = asyncio.Semaphore(1)


@dataclass(slots=True)
class Task:
    id: str
    goal: str
    created_at: float
    state: WorkflowState
    tracker: RunTracker
    queued: bool = True
    error: str | None = None
    aio_task: asyncio.Task | None = field(default=None, compare=False)
    planner_model: str | None = None
    code_expert_model: str | None = None
    critic_model: str | None = None


_tasks: dict[str, Task] = {}


class CreateTaskRequest(BaseModel):
    goal: str = Field(min_length=2)
    style: str | None = None
    constraints: list[str] = Field(default_factory=list)
    max_iterations: int | None = Field(default=None, ge=0, le=10)
    minimum_score: float | None = Field(default=None, ge=0, le=1)
    mode: TaskMode = TaskMode.AUTO
    planner_model: str | None = None
    code_expert_model: str | None = None
    critic_model: str | None = None


def _validate_model_choice(model_id: str | None, role: str) -> str | None:
    if model_id is None or not model_id.strip():
        return None
    model_id = model_id.strip()
    if not catalog_allows(settings, model_id, role):
        raise HTTPException(
            status_code=400,
            detail=f"model '{model_id}' is not allowed for role '{role}'",
        )
    return model_id


def _model_event_recorder(tracker: RunTracker):
    last_model: dict[str, str] = {}

    def on_event(
        role: str, model: str, attempt: int, err: BaseException | None
    ) -> None:
        prev = last_model.get(role)
        if err is None:
            if prev and prev != model:
                tracker.record(
                    "model_fallback",
                    role,
                    f"{prev} -> {model}",
                )
            last_model[role] = model
            tracker.record("llm", role, f"{model} attempt {attempt + 1}")
            return
        last_model[role] = model
        tracker.record(
            "llm",
            role,
            f"{model} attempt {attempt + 1} failed: {type(err).__name__}: {err}",
            ok=False,
        )

    return on_event


def _persist_task(task: Task) -> Path:
    run_dir = settings.output_dir / task.id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_record.json").write_text(
        task.state.model_dump_json(indent=2), encoding="utf-8"
    )
    payload = {
        "id": task.id,
        "goal": task.goal,
        "created_at": task.created_at,
        "error": task.error,
        "activity": task.tracker.as_dicts(),
    }
    (run_dir / "activity.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_dir


def _load_persisted_tasks() -> None:
    """Restore finished tasks from disk so the UI survives server restarts."""
    if not settings.output_dir.is_dir():
        return
    for run_dir in sorted(settings.output_dir.iterdir(), reverse=True):
        record_path = run_dir / "run_record.json"
        if not record_path.is_file():
            continue
        try:
            state = WorkflowState.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
            activity_path = run_dir / "activity.json"
            goal = state.brief.goal
            created_at = run_dir.stat().st_mtime
            error = None
            tracker = RunTracker()
            if activity_path.is_file():
                meta = json.loads(activity_path.read_text(encoding="utf-8"))
                goal = meta.get("goal", goal)
                created_at = float(meta.get("created_at", created_at))
                error = meta.get("error")
                for event in meta.get("activity", []):
                    tracker.events.append(TrackedEvent(**event))
            _tasks[run_dir.name] = Task(
                id=run_dir.name,
                goal=goal,
                created_at=created_at,
                state=state,
                tracker=tracker,
                queued=False,
                error=error,
            )
        except Exception:
            continue


async def _run_task(task: Task) -> None:
    tracker = task.tracker
    try:
        async with _run_slot:
            task.queued = False
            tracker.record("phase", "started")
            mode = await resolve_task_mode(
                task.goal, task.state.mode, settings=settings
            )
            task.state.mode = mode.value
            tracker.record("phase", f"mode:{mode.value}")
            orchestrator = _build_orchestrator(task, tracker, mode)
            final = await orchestrator.run(task.state)
            tracker.record("phase", f"finished:{final.status.value}")
            _persist_task(task)
    except asyncio.CancelledError:
        task.queued = False
        task.state.status = RunStatus.CANCELLED
        task.state.events.append("cancelled by user")
        tracker.record("phase", "cancelled", "user requested stop")
        _persist_task(task)
        raise
    except Exception as exc:  # orchestrator already handles rollback
        task.error = f"{type(exc).__name__}: {exc}"
        tracker.record("phase", "crashed", task.error, ok=False)
        _persist_task(task)


async def _continue_task(task: Task, message: str) -> None:
    tracker = task.tracker
    try:
        async with _run_slot:
            task.queued = False
            task.error = None
            tracker.record("phase", "continue", message[:200])
            # Continue always uses the modeling pipeline on the existing task.
            orchestrator = _build_orchestrator(task, tracker, TaskMode.MODEL)
            final = await orchestrator.continue_run(
                task.state,
                message,
                max_iterations=settings.workflow.max_iterations,
            )
            tracker.record("phase", f"finished:{final.status.value}")
            _persist_task(task)
    except asyncio.CancelledError:
        task.queued = False
        task.state.status = RunStatus.CANCELLED
        task.state.events.append("cancelled by user")
        tracker.record("phase", "cancelled", "user requested stop")
        _persist_task(task)
        raise
    except Exception as exc:
        task.error = f"{type(exc).__name__}: {exc}"
        tracker.record("phase", "crashed", task.error, ok=False)
        _persist_task(task)


def _task_is_running(task: Task) -> bool:
    return task.queued or (
        task.aio_task is not None and not task.aio_task.done()
    )


def _build_orchestrator(
    task: Task,
    tracker: RunTracker,
    mode: TaskMode,
) -> ModelingOrchestrator | SceneInspectOrchestrator:
    gateway = TrackedGateway(BlenderSocketGateway(settings), tracker)
    hooks = TrackingHookRegistry.wrap(load_hooks(settings), tracker)
    if mode is TaskMode.INSPECT:
        return SceneInspectOrchestrator(blender=gateway, hooks=hooks)

    skills = TrackedSkillLoader(SkillLoader(settings.skills_dir), tracker)
    on_model = _model_event_recorder(tracker)
    preferred = {
        "planner": task.planner_model or settings.models.planner,
        "code_expert": task.code_expert_model or settings.models.code_expert,
        "critic": task.critic_model or settings.models.critic,
    }
    # Preserve prior used models; refresh preferred keys for this segment.
    task.state.model_choice.update(
        {
            "planner_preferred": preferred["planner"],
            "code_expert_preferred": preferred["code_expert"],
            "critic_preferred": preferred["critic"],
        }
    )
    return ModelingOrchestrator(
        planner=PydanticAIPlanner(
            settings,
            skills,
            preferred_model=preferred["planner"],
            on_model_event=on_model,
        ),
        code_expert=PydanticAICodeExpert(
            settings,
            skills,
            preferred_model=preferred["code_expert"],
            on_model_event=on_model,
        ),
        critic=PydanticAIVisualCritic(
            settings,
            preferred_model=preferred["critic"],
            on_model_event=on_model,
        ),
        blender=gateway,
        hooks=hooks,
    )


def _render_urls(task: Task) -> dict[str, Any]:
    renders = task.state.renders
    if renders is None:
        return {"beauty": None, "views": []}

    def to_url(path_str: str) -> str | None:
        try:
            relative = Path(path_str).resolve().relative_to(settings.output_dir.resolve())
        except ValueError:
            return None
        return "/outputs/" + str(relative).replace("\\", "/")

    return {
        "beauty": to_url(renders.beauty),
        "views": [url for url in (to_url(v) for v in renders.views) if url],
    }


def _activity_summary(task: Task) -> dict[str, int]:
    counts = {
        "tool": 0,
        "hook": 0,
        "skill": 0,
        "phase": 0,
        "llm": 0,
        "model_fallback": 0,
    }
    for event in task.tracker.events:
        if event.kind in counts:
            counts[event.kind] += 1
    return counts


def _task_summary(task: Task) -> dict[str, Any]:
    critique = task.state.critique
    return {
        "id": task.id,
        "goal": task.goal,
        "mode": task.state.mode,
        "status": "queued" if task.queued else task.state.status.value,
        "iteration": task.state.iteration,
        "max_iterations": task.state.max_iterations,
        "score": critique.overall_score if critique else None,
        "created_at": task.created_at,
        "error": task.error,
        "counts": _activity_summary(task),
        "model_choice": task.state.model_choice,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    blender_ok = await BlenderSocketGateway(settings).health()
    return {"status": "ok", "version": __version__, "blender": blender_ok}


@app.get("/api/meta")
async def meta() -> dict[str, Any]:
    return _meta_payload()


class UpdateDefaultModelsRequest(BaseModel):
    planner: str | None = None
    code_expert: str | None = None
    critic: str | None = None


@app.put("/api/meta/models")
async def update_default_models(request: UpdateDefaultModelsRequest) -> dict[str, Any]:
    """Update runtime default preferred models; reorder each role's fallback list."""
    updates = {
        "planner": request.planner,
        "code_expert": request.code_expert,
        "critic": request.critic,
    }
    if not any(updates.values()):
        raise HTTPException(status_code=400, detail="no model fields provided")
    try:
        for role, model_id in updates.items():
            if model_id:
                apply_default_model(settings, role, model_id.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _meta_payload()


def _meta_payload() -> dict[str, Any]:
    skills = SkillLoader(settings.skills_dir).load()
    registry = load_hooks(settings)
    hooks = {
        event.value: [type(h).__name__ for h in registry._hooks[event]]
        for event in HookEvent
        if registry._hooks[event]
    }
    models = settings.models
    return {
        "models": {
            "planner": models.planner,
            "code_expert": models.code_expert,
            "critic": models.critic,
            "router": models.router,
        },
        "catalog": [entry.model_dump() for entry in models.catalog],
        "planner_fallback": models.planner_fallback,
        "code_expert_fallback": models.code_expert_fallback,
        "critic_fallback": models.critic_fallback,
        "retries_per_model": models.retries_per_model,
        "tools": AVAILABLE_TOOLS,
        "skills": [{"name": s.name, "keywords": s.keywords} for s in skills],
        "hooks": hooks,
        "workflow": settings.workflow.model_dump(),
    }


@app.post("/api/tasks")
async def create_task(request: CreateTaskRequest) -> dict[str, Any]:
    planner_model = _validate_model_choice(request.planner_model, "planner")
    code_expert_model = _validate_model_choice(request.code_expert_model, "code_expert")
    critic_model = _validate_model_choice(request.critic_model, "critic")
    task_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    # Keep requested mode (often "auto"); LLM+regex resolve happens in _run_task.
    state = WorkflowState(
        run_id=task_id,
        brief=UserBrief(
            goal=request.goal,
            constraints=request.constraints,
            preferred_style=request.style,
        ),
        eval_spec=EvalSpec(
            checks=[
                EvalCheck(type="spec_conformance", description="Scene matches the SceneSpec"),
                EvalCheck(type="lighting_readability", description="Subject clearly lit"),
                EvalCheck(type="composition", description="Subject well framed"),
            ],
            minimum_score=request.minimum_score or settings.workflow.minimum_score,
        ),
        max_iterations=(
            request.max_iterations
            if request.max_iterations is not None
            else settings.workflow.max_iterations
        ),
        mode=request.mode.value,
        model_choice={
            k: v
            for k, v in {
                "planner_preferred": planner_model or settings.models.planner,
                "code_expert_preferred": code_expert_model or settings.models.code_expert,
                "critic_preferred": critic_model or settings.models.critic,
            }.items()
        },
    )
    task = Task(
        id=task_id,
        goal=request.goal,
        created_at=time.time(),
        state=state,
        tracker=RunTracker(),
        planner_model=planner_model,
        code_expert_model=code_expert_model,
        critic_model=critic_model,
    )
    task.tracker.record("phase", "created", request.goal)
    _tasks[task_id] = task
    task.aio_task = asyncio.create_task(_run_task(task))
    return _task_summary(task)


@app.get("/api/tasks")
async def list_tasks() -> list[dict[str, Any]]:
    return [
        _task_summary(task)
        for task in sorted(_tasks.values(), key=lambda t: t.created_at, reverse=True)
    ]


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    state = task.state
    critique = state.critique
    snapshot = state.snapshot
    return {
        **_task_summary(task),
        "scene": state.scene.model_dump() if state.scene else None,
        "action_plan": state.action_plan.model_dump() if state.action_plan else None,
        "fix_plan": state.fix_plan.model_dump() if state.fix_plan else None,
        "reasoning": [entry.model_dump() for entry in state.reasoning],
        "model_choice": state.model_choice,
        "follow_ups": list(state.follow_ups),
        "snapshot": snapshot.model_dump() if snapshot else None,
        "renders": _render_urls(task),
        "critique": critique.model_dump() if critique else None,
        "checkpoint": state.checkpoint,
        "state_events": state.events,
        "activity": task.tracker.as_dicts(),
        "final": {
            "status": "queued" if task.queued else state.status.value,
            "score": critique.overall_score if critique else None,
            "minimum_score": state.eval_spec.minimum_score,
            "issue_count": len(critique.issues) if critique else 0,
            "has_renders": state.renders is not None,
            "object_count": (
                len(snapshot.objects)
                if snapshot is not None
                else (len(state.scene.objects) if state.scene else 0)
            ),
        },
    }


class ContinueTaskRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@app.post("/api/tasks/{task_id}/continue")
async def continue_task(task_id: str, request: ContinueTaskRequest) -> dict[str, Any]:
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    if task.queued or (task.aio_task is not None and not task.aio_task.done()):
        raise HTTPException(status_code=409, detail="task is still running")
    status = task.state.status
    if status not in {
        RunStatus.SUCCEEDED,
        RunStatus.NEEDS_REVIEW,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
    }:
        raise HTTPException(
            status_code=409,
            detail=f"task status '{status.value}' cannot accept follow-ups yet",
        )
    if task.state.mode == TaskMode.INSPECT.value:
        raise HTTPException(
            status_code=400,
            detail="inspect tasks do not support modeling follow-ups",
        )

    task.queued = True
    task.state.status = RunStatus.FIXING if task.state.scene else RunStatus.PLANNING
    task.aio_task = asyncio.create_task(
        _continue_task(task, request.message.strip())
    )
    return _task_summary(task)


@app.post("/api/tasks/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict[str, Any]:
    """Stop a queued or running task; keep its record for review/continue."""
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    if not _task_is_running(task):
        raise HTTPException(status_code=409, detail="task is not running")

    aio = task.aio_task
    if aio is not None and not aio.done():
        aio.cancel()
        try:
            await aio
        except asyncio.CancelledError:
            pass
    else:
        # Queued but coroutine not started / already unwinding.
        task.queued = False
        task.state.status = RunStatus.CANCELLED
        task.state.events.append("cancelled by user")
        task.tracker.record("phase", "cancelled", "user requested stop")
        _persist_task(task)

    return _task_summary(task)


@app.delete("/api/tasks/{task_id}")
async def delete_task(task_id: str) -> dict[str, Any]:
    """Remove a finished task from memory and delete its output directory."""
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    if _task_is_running(task):
        raise HTTPException(
            status_code=409,
            detail="task is still running; cancel it before deleting",
        )

    _tasks.pop(task_id, None)
    run_dir = settings.output_dir / task_id
    if run_dir.is_dir():
        shutil.rmtree(run_dir, ignore_errors=True)
    return {"ok": True, "id": task_id}


settings.output_dir.mkdir(parents=True, exist_ok=True)
_load_persisted_tasks()
app.mount("/outputs", StaticFiles(directory=settings.output_dir), name="outputs")
