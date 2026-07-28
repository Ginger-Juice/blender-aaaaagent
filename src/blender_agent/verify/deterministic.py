from __future__ import annotations

from pydantic import BaseModel

from blender_agent.models.specs import SceneSpec
from blender_agent.tools.blender import SceneSnapshot

# Object kinds that must exist as a MESH object in the scene.
_MESH_KINDS = {
    "cube",
    "sphere",
    "cylinder",
    "plane",
    "cone",
    "torus",
    "block",
    "mesh",
    "blade",
    "leaf",
}


class CheckFailure(BaseModel):
    check: str
    target: str | None = None
    detail: str


def verify(scene: SceneSpec, snapshot: SceneSnapshot) -> list[CheckFailure]:
    """Deterministic cross-validation: compare the actual scene snapshot
    against the SceneSpec before spending any visual-model budget."""
    failures: list[CheckFailure] = []
    by_name = {obj["name"]: obj for obj in snapshot.objects}

    for spec_obj in scene.objects:
        actual = by_name.get(spec_obj.id)
        if actual is None:
            failures.append(
                CheckFailure(
                    check="object_exists",
                    target=spec_obj.id,
                    detail=f"Object '{spec_obj.id}' from SceneSpec not found in scene",
                )
            )
            continue

        if spec_obj.kind.lower() in _MESH_KINDS and actual.get("type") != "MESH":
            failures.append(
                CheckFailure(
                    check="object_type",
                    target=spec_obj.id,
                    detail=f"Expected MESH for '{spec_obj.id}', got {actual.get('type')}",
                )
            )

        expected_dims = _expected_dimensions(spec_obj.kind, spec_obj.parameters)
        if expected_dims is not None:
            actual_dims = actual.get("dimensions", [0, 0, 0])
            kind_l = spec_obj.kind.lower()
            # Organic blades: only check that length/width appear among XY extents
            # (order may vary; SUBSURF can inflate slightly).
            if kind_l in {"blade", "leaf"}:
                wanted = sorted(
                    float(v) for v in expected_dims if v is not None and v > 0
                )
                got_xy = sorted(float(v) for v in actual_dims[:2] if v is not None)
                if len(wanted) == 2 and len(got_xy) == 2:
                    for expected, got in zip(wanted, got_xy):
                        if abs(got - expected) / expected > 0.25:
                            failures.append(
                                CheckFailure(
                                    check="dimensions",
                                    target=spec_obj.id,
                                    detail=(
                                        f"Blade '{spec_obj.id}' size mismatch: "
                                        f"expected ~{wanted[0]:.3f}x{wanted[1]:.3f}, "
                                        f"got {got_xy[0]:.3f}x{got_xy[1]:.3f}"
                                    ),
                                )
                            )
                            break
            else:
                for axis, (expected, got) in enumerate(zip(expected_dims, actual_dims)):
                    if expected is None:
                        continue
                    # 15% tolerance: catch order-of-magnitude scale errors,
                    # not sub-centimeter noise.
                    if expected > 0 and abs(got - expected) / expected > 0.15:
                        failures.append(
                            CheckFailure(
                                check="dimensions",
                                target=spec_obj.id,
                                detail=(
                                    f"Axis {'XYZ'[axis]} of '{spec_obj.id}': "
                                    f"expected ~{expected}, got {got:.3f}"
                                ),
                            )
                        )
                        break

        if spec_obj.material and not actual.get("materials"):
            failures.append(
                CheckFailure(
                    check="material_assigned",
                    target=spec_obj.id,
                    detail=f"'{spec_obj.id}' should have material '{spec_obj.material}'",
                )
            )

    mesh_count = sum(1 for obj in snapshot.objects if obj.get("type") == "MESH")
    if scene.objects and mesh_count == 0:
        failures.append(
            CheckFailure(check="scene_not_empty", detail="Scene contains no mesh objects")
        )

    has_camera = any(obj.get("type") == "CAMERA" for obj in snapshot.objects)
    if not has_camera:
        failures.append(
            CheckFailure(check="camera_exists", detail="Scene has no camera for rendering")
        )

    has_light = any(obj.get("type") == "LIGHT" for obj in snapshot.objects)
    if not has_light:
        failures.append(
            CheckFailure(check="light_exists", detail="Scene has no lights; render would be black")
        )

    return failures


def _expected_dimensions(kind: str, parameters: dict) -> list[float | None] | None:
    kind_l = kind.lower()
    if kind_l in {"blade", "leaf"}:
        length = parameters.get("length", parameters.get("depth"))
        width = parameters.get("width")
        if length is None or width is None:
            return None
        # Blade lies in XY; Z stays ~0 until SOLIDIFY — ignore Z.
        return [float(width), float(length), None]
    if kind_l in {"cylinder", "cone"} and "radius" in parameters:
        radius = float(parameters["radius"])
        height = parameters.get("height", parameters.get("depth"))
        if height is None:
            return [radius * 2, radius * 2, None]
        return [radius * 2, radius * 2, float(height)]
    if "size" in parameters:
        size = float(parameters["size"])
        # A plane is flat: its Z dimension is always ~0, never `size`.
        if kind_l == "plane":
            return [size, size, None]
        return [size, size, size]
    dims = [
        float(parameters["width"]) if "width" in parameters else None,
        float(parameters["depth"]) if "depth" in parameters else None,
        float(parameters["height"]) if "height" in parameters else None,
    ]
    if all(d is None for d in dims):
        return None
    return dims
