from __future__ import annotations

import importlib

from blender_agent.config import Settings
from blender_agent.hooks.base import Hook, HookEvent, HookRegistry
from blender_agent.hooks.defaults import build_default_hooks


def load_hooks(settings: Settings) -> HookRegistry:
    """Default hooks plus user hooks declared in config.yaml:

    hooks:
      - event: before_render
        target: "my_hooks:RenderBudgetHook"
    """
    registry = build_default_hooks(
        minimum_improvement=settings.workflow.minimum_improvement,
    )
    for entry in settings.hooks:
        event = HookEvent(entry["event"])
        registry.register(event, _import_hook(entry["target"]))
    return registry


def _import_hook(target: str) -> Hook:
    module_name, _, attribute = target.partition(":")
    if not attribute:
        raise ValueError(
            f"Invalid hook target '{target}', expected 'module.path:ClassName'"
        )
    module = importlib.import_module(module_name)
    obj = getattr(module, attribute)
    return obj() if isinstance(obj, type) else obj
