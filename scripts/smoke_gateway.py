"""Live smoke test for the Blender socket gateway.

Requires Blender running with the blender-mcp addon socket enabled.
Creates a temporary cube, snapshots, checkpoints, then removes the cube.
"""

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
    print("health: OK")

    result = await gateway.execute(
        RecipeStep(
            tool="create_primitive",
            arguments={"object_id": "ba_smoke_cube", "kind": "cube", "size": 1.5,
                       "location": [50, 50, 0]},
        )
    )
    print(f"create_primitive: success={result.success} changed={result.changed_objects} "
          f"{result.message}")

    snapshot = await gateway.inspect_scene()
    cube = next((o for o in snapshot.objects if o["name"] == "ba_smoke_cube"), None)
    print(f"inspect_scene: {len(snapshot.objects)} objects, "
          f"smoke cube dims={cube['dimensions'] if cube else 'NOT FOUND'}")

    checkpoint = await gateway.checkpoint("smoke_test")
    print(f"checkpoint: {checkpoint}")

    cleanup = await gateway.execute(
        RecipeStep(tool="delete_object", arguments={"target": "ba_smoke_cube"})
    )
    print(f"cleanup: success={cleanup.success}")

    ok = result.success and cube is not None and cleanup.success
    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
