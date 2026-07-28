"""Live smoke: cube + monkey + Geometry Nodes Instance on Points."""

from __future__ import annotations

import asyncio
import sys

sys.path.insert(0, "src")

from blender_agent.config import load_settings
from blender_agent.models.specs import RecipeStep
from blender_agent.tools.socket_gateway import BlenderSocketGateway


async def main() -> int:
    gateway = BlenderSocketGateway(load_settings())
    if not await gateway.health():
        print("Blender unreachable")
        return 1

    await gateway.reset_scene()
    steps = [
        RecipeStep(
            tool="create_primitive",
            arguments={"object_id": "base_cube", "kind": "cube", "size": 2.0},
        ),
        RecipeStep(
            tool="create_primitive",
            arguments={
                "object_id": "monkey_head",
                "kind": "monkey",
                "size": 0.4,
                "location": [5, 5, 5],
            },
        ),
        RecipeStep(
            tool="setup_instance_on_points",
            arguments={
                "target": "base_cube",
                "instance": "monkey_head",
                "scale": 0.35,
            },
        ),
        RecipeStep(tool="setup_camera", arguments={"location": [5, -5, 3.5], "look_at": [0, 0, 0]}),
        RecipeStep(tool="setup_three_point_lighting", arguments={"energy": 800}),
    ]
    for step in steps:
        result = await gateway.execute(step)
        print(f"{step.tool}: ok={result.success} {result.message or result.data}")
        if not result.success:
            return 1

    bundle = await gateway.render_bundle("smoke_instance")
    print("beauty:", bundle.beauty)
    print("SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
