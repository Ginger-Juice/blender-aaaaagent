from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from datetime import datetime, timezone

from blender_agent.agents.impl import (
    PydanticAICodeExpert,
    PydanticAIPlanner,
    PydanticAIVisualCritic,
)
from blender_agent.config import Settings, load_settings
from blender_agent.hooks.loading import load_hooks
from blender_agent.models.specs import EvalCheck, EvalSpec, UserBrief
from blender_agent.skills.loader import SkillLoader
from blender_agent.storage.recipe_store import FileRecipeStore
from blender_agent.tools.socket_gateway import BlenderSocketGateway
from blender_agent.workflow.inspect_orchestrator import SceneInspectOrchestrator
from blender_agent.workflow.orchestrator import ModelingOrchestrator
from blender_agent.workflow.router import TaskMode, resolve_task_mode
from blender_agent.workflow.state import WorkflowState


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blender-agent",
        description="Multi-agent Blender modeling expert",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a modeling or scene-inspect task")
    run.add_argument("goal", help="Natural-language goal")
    run.add_argument("--style", default=None, help="Preferred style")
    run.add_argument("--constraint", action="append", default=[], help="Hard constraint (repeatable)")
    run.add_argument("--max-iterations", type=int, default=None, help="Override fix-loop limit")
    run.add_argument("--minimum-score", type=float, default=None, help="Override passing score")
    run.add_argument(
        "--mode",
        choices=[m.value for m in TaskMode],
        default=TaskMode.AUTO.value,
        help="Pipeline mode: auto (default), model, or inspect",
    )

    sub.add_parser("health", help="Check Blender connection and configuration")

    sub.add_parser("recipes", help="List available recipes")

    serve = sub.add_parser("serve", help="Start the interactive web UI")
    serve.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes")

    return parser


def main(argv: list[str] | None = None) -> int:
    # Windows consoles often default to GBK; recipe/skill text is UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    settings = load_settings()
    if args.command == "health":
        return asyncio.run(_health(settings))
    if args.command == "recipes":
        return _recipes(settings)
    if args.command == "run":
        return asyncio.run(_run(settings, args))
    if args.command == "serve":
        return _serve(args)
    return 2


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    print(f"Blender Agent UI → http://{args.host}:{args.port}")
    print("Keep Blender open with the blender-mcp addon socket enabled.")
    uvicorn.run(
        "blender_agent.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


async def _health(settings: Settings) -> int:
    gateway = BlenderSocketGateway(settings)
    ok = await gateway.health()
    print(f"Blender socket {settings.blender.host}:{settings.blender.port}: "
          f"{'OK' if ok else 'UNREACHABLE'}")
    print(f"Models: planner={settings.models.planner}, "
          f"code_expert={settings.models.code_expert}, critic={settings.models.critic}")
    print(f"Output dir: {settings.output_dir}")
    skills = SkillLoader(settings.skills_dir).load()
    print(f"Skills loaded: {len(skills)} ({', '.join(s.name for s in skills) or 'none'})")
    return 0 if ok else 1


def _recipes(settings: Settings) -> int:
    store = FileRecipeStore(settings.recipes_dir)
    paths = sorted(settings.recipes_dir.glob("*.yaml"))
    if not paths:
        print("No recipes found.")
        return 0
    for path in paths:
        recipe = store.load(path.stem)
        status = "verified" if recipe.verified else f"{recipe.successful_runs} successful runs"
        print(f"- {recipe.name} v{recipe.version} [{status}]: {recipe.description}")
    return 0


async def _run(settings: Settings, args: argparse.Namespace) -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    skills = SkillLoader(settings.skills_dir)
    gateway = BlenderSocketGateway(settings)
    if not await gateway.health():
        print("Blender is unreachable. Open Blender and enable the blender-mcp addon socket.")
        return 1

    mode = await resolve_task_mode(args.goal, args.mode, settings=settings)
    hooks = load_hooks(settings)
    if mode is TaskMode.INSPECT:
        orchestrator: ModelingOrchestrator | SceneInspectOrchestrator = SceneInspectOrchestrator(
            blender=gateway,
            hooks=hooks,
        )
    else:
        orchestrator = ModelingOrchestrator(
            planner=PydanticAIPlanner(settings, skills),
            code_expert=PydanticAICodeExpert(settings, skills),
            critic=PydanticAIVisualCritic(settings),
            blender=gateway,
            hooks=hooks,
        )

    state = WorkflowState(
        run_id=run_id,
        brief=UserBrief(
            goal=args.goal,
            constraints=args.constraint,
            preferred_style=args.style,
        ),
        eval_spec=EvalSpec(
            checks=[
                EvalCheck(type="spec_conformance", description="Scene matches the SceneSpec"),
                EvalCheck(type="lighting_readability", description="Subject clearly lit and readable"),
                EvalCheck(type="composition", description="Subject well framed by the camera"),
            ],
            minimum_score=args.minimum_score or settings.workflow.minimum_score,
        ),
        max_iterations=(
            args.max_iterations
            if args.max_iterations is not None
            else settings.workflow.max_iterations
        ),
        mode=mode.value,
    )

    print(f"Run {run_id} [{mode.value}]: {args.goal}")
    final = await orchestrator.run(state)

    run_dir = settings.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    record = run_dir / "run_record.json"
    record.write_text(final.model_dump_json(indent=2), encoding="utf-8")

    print(f"Status: {final.status.value} (iterations: {final.iteration})")
    if final.snapshot is not None:
        obj_count = len(final.snapshot.objects)
        print(
            f"Snapshot: {obj_count} objects, "
            f"{len(final.snapshot.cameras)} cameras, "
            f"{len(final.snapshot.lights)} lights"
        )
        for event in final.events:
            if event.startswith("summary:"):
                print(event.removeprefix("summary:").strip())
                break
    if final.critique is not None:
        print(f"Final score: {final.critique.overall_score:.2f} "
              f"(required {final.eval_spec.minimum_score})")
        for issue in final.critique.issues:
            print(f"  [{issue.severity.value}] {issue.category}: {issue.suggestion}")
    if final.renders is not None:
        print(f"Beauty render: {final.renders.beauty}")
    print(f"Run record: {record}")
    return 0 if final.status.value == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
