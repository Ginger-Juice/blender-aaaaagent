from __future__ import annotations

import asyncio
import json
import math
import textwrap
from typing import Any

from blender_agent.config import Settings
from blender_agent.models.specs import RecipeStep, RenderBundle
from blender_agent.tools.blender import SceneSnapshot, ToolResult

RESULT_MARKER = "##BA_RESULT##"


class BlenderConnectionError(RuntimeError):
    pass


def _py(value: Any) -> str:
    """Embed a Python value into generated code via JSON."""
    return f"json.loads({json.dumps(json.dumps(value))})"


class BlenderSocketGateway:
    """BlenderGateway implementation that talks directly to the blender-mcp
    addon socket (default localhost:9876), no MCP bridge required."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # low-level transport
    # ------------------------------------------------------------------

    async def _send_command(self, command_type: str, params: dict[str, Any] | None = None) -> Any:
        cfg = self.settings.blender
        async with self._lock:
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(cfg.host, cfg.port),
                    timeout=10,
                )
            except (OSError, asyncio.TimeoutError) as exc:
                raise BlenderConnectionError(
                    f"Cannot reach Blender at {cfg.host}:{cfg.port}. "
                    "Open Blender and enable the blender-mcp addon socket."
                ) from exc

            try:
                writer.write(json.dumps({"type": command_type, "params": params or {}}).encode())
                await writer.drain()

                chunks = b""
                while True:
                    chunk = await asyncio.wait_for(reader.read(65536), timeout=cfg.timeout_seconds)
                    if not chunk:
                        break
                    chunks += chunk
                    try:
                        response = json.loads(chunks.decode())
                        break
                    except json.JSONDecodeError:
                        continue
                else:  # pragma: no cover - defensive
                    raise BlenderConnectionError("Empty response from Blender")
            finally:
                writer.close()

        if response.get("status") == "error":
            raise RuntimeError(response.get("message", "Blender returned an error"))
        return response.get("result", {})

    async def _run_python(self, code: str) -> dict[str, Any]:
        """Execute code in Blender; the code must print RESULT_MARKER + JSON."""
        wrapped = "import json\nimport bpy\n" + textwrap.dedent(code)
        result = await self._send_command("execute_code", {"code": wrapped})
        stdout = result.get("result", "") if isinstance(result, dict) else str(result)
        for line in reversed(str(stdout).splitlines()):
            if line.startswith(RESULT_MARKER):
                return json.loads(line[len(RESULT_MARKER):])
        return {}

    # ------------------------------------------------------------------
    # BlenderGateway interface
    # ------------------------------------------------------------------

    async def health(self) -> bool:
        try:
            await self._send_command("get_scene_info")
            return True
        except Exception:
            return False

    async def reset_scene(self) -> None:
        if not self.settings.workflow.reset_scene_per_task:
            return
        await self._run_python(
            f"""
            for obj in list(bpy.data.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                               bpy.data.cameras):
                for block in list(collection):
                    if block.users == 0:
                        collection.remove(block)
            print({RESULT_MARKER!r} + json.dumps({{"reset": True}}))
            """
        )

    async def checkpoint(self, run_id: str) -> str:
        directory = self.settings.output_dir / run_id / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        existing = len(list(directory.glob("*.blend")))
        path = directory / f"checkpoint_{existing:03d}.blend"
        await self._run_python(
            f"""
            path = {_py(str(path))}
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            print({RESULT_MARKER!r} + json.dumps({{"saved": path}}))
            """
        )
        return str(path)

    async def restore(self, checkpoint: str) -> None:
        await self._run_python(
            f"""
            bpy.ops.wm.open_mainfile(filepath={_py(checkpoint)})
            print({RESULT_MARKER!r} + json.dumps({{"restored": True}}))
            """
        )

    async def execute(self, step: RecipeStep) -> ToolResult:
        builder = _TOOL_TEMPLATES.get(step.tool)
        if builder is None:
            return ToolResult(
                success=False,
                error_code="unknown_tool",
                message=f"Tool '{step.tool}' is not registered",
            )
        try:
            code = builder(_normalize_args(step.tool, step.arguments))
            payload = await self._run_python(code)
        except Exception as exc:
            return ToolResult(success=False, error_code="execution_error", message=str(exc))
        return ToolResult(
            success=bool(payload.get("ok", True)),
            changed_objects=list(payload.get("changed", [])),
            data=payload,
            message=str(payload.get("message", "")),
        )

    async def inspect_scene(self) -> SceneSnapshot:
        payload = await self._run_python(
            f"""
            import hashlib
            objects = []
            cameras = []
            lights = []
            for obj in bpy.context.scene.objects:
                objects.append({{
                    "name": obj.name,
                    "type": obj.type,
                    "location": list(obj.location),
                    "dimensions": list(obj.dimensions),
                    "materials": [s.material.name for s in obj.material_slots if s.material],
                    "modifiers": [m.type for m in obj.modifiers] if hasattr(obj, "modifiers") else [],
                }})
                if obj.type == "CAMERA":
                    cameras.append({{
                        "name": obj.name,
                        "location": list(obj.location),
                        "lens": float(obj.data.lens) if obj.data else None,
                    }})
                elif obj.type == "LIGHT":
                    lights.append({{
                        "name": obj.name,
                        "type": obj.data.type if obj.data else None,
                        "energy": float(obj.data.energy) if obj.data else None,
                        "location": list(obj.location),
                    }})
            world = {{}}
            if bpy.context.scene.world and bpy.context.scene.world.use_nodes:
                bg = bpy.context.scene.world.node_tree.nodes.get("Background")
                if bg is not None:
                    color = bg.inputs["Color"].default_value
                    world = {{
                        "color": [float(color[0]), float(color[1]), float(color[2])],
                        "strength": float(bg.inputs["Strength"].default_value),
                    }}
            digest = hashlib.sha256(json.dumps(objects, sort_keys=True).encode()).hexdigest()
            print({RESULT_MARKER!r} + json.dumps({{
                "blend_file": bpy.data.filepath,
                "objects": objects,
                "cameras": cameras,
                "lights": lights,
                "world": world,
                "scene_hash": digest,
            }}))
            """
        )
        return SceneSnapshot.model_validate(payload)

    async def render_bundle(
        self,
        run_id: str,
        *,
        focus_object_ids: list[str] | None = None,
    ) -> RenderBundle:
        directory = self.settings.output_dir / run_id / "renders"
        directory.mkdir(parents=True, exist_ok=True)
        iteration = len(list(directory.glob("beauty_*.png")))
        render = self.settings.render
        focus = list(focus_object_ids or [])
        payload = await self._run_python(
            f"""
            import math
            import mathutils

            scene = bpy.context.scene
            directory = {_py(str(directory))}
            iteration = {iteration}
            focus_ids = set({_py(focus)})
            engines = scene.render.bl_rna.properties["engine"].enum_items.keys()
            wanted = {_py(render.engine)}
            if wanted not in engines:
                # Blender < 4.2 calls EEVEE "BLENDER_EEVEE"; 4.2+ "BLENDER_EEVEE_NEXT"
                fallbacks = {{"BLENDER_EEVEE_NEXT": "BLENDER_EEVEE",
                             "BLENDER_EEVEE": "BLENDER_EEVEE_NEXT"}}
                wanted = fallbacks.get(wanted, "CYCLES")
                if wanted not in engines:
                    wanted = "CYCLES"
            scene.render.engine = wanted
            scene.render.resolution_x = {render.resolution_x}
            scene.render.resolution_y = {render.resolution_y}
            if scene.render.engine == "CYCLES":
                scene.cycles.samples = {render.samples}
            elif hasattr(scene, "eevee"):
                scene.eevee.taa_render_samples = {render.samples}

            if scene.camera is None:
                cam_data = bpy.data.cameras.new("AutoCamera")
                cam = bpy.data.objects.new("AutoCamera", cam_data)
                scene.collection.objects.link(cam)
                scene.camera = cam

            all_meshes = [o for o in scene.objects if o.type == "MESH"]
            focus_meshes = [o for o in all_meshes if o.name in focus_ids]
            # Prefer newly created subjects; fall back to all meshes.
            meshes = focus_meshes or all_meshes
            if meshes:
                points = []
                for o in meshes:
                    for corner in o.bound_box:
                        points.append(o.matrix_world @ mathutils.Vector(corner))
                center = sum(points, mathutils.Vector()) / len(points)
                radius = max((p - center).length for p in points) or 1.0
            else:
                center = mathutils.Vector((0, 0, 0))
                radius = 5.0

            def aim(cam, target):
                direction = target - cam.location
                if direction.length < 1e-6:
                    return
                cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

            def frame_subject(cam):
                distance = max(radius * 2.8, 1.5)
                cam.location = center + mathutils.Vector((distance * 0.7, -distance, distance * 0.45))
                aim(cam, center)

            def shoot(path):
                scene.render.filepath = path
                bpy.ops.render.render(write_still=True)

            cam = scene.camera
            original = (cam.location.copy(), cam.rotation_euler.copy())

            # Beauty: always frame the focus subject so huge scene props (e.g. 枯木)
            # do not dominate the shot when we only added a small new object.
            frame_subject(cam)
            beauty = directory + "/beauty_%03d.png" % iteration
            shoot(beauty)

            views = []
            distance = max(radius * 2.5, 1.5)
            for index in range({render.extra_views}):
                angle = index * (2 * math.pi / max({render.extra_views}, 1)) + 0.6
                cam.location = center + mathutils.Vector((
                    distance * math.cos(angle),
                    distance * math.sin(angle),
                    radius * 1.2 + 0.5,
                ))
                aim(cam, center)
                view_path = directory + "/view%d_%03d.png" % (index, iteration)
                shoot(view_path)
                views.append(view_path)

            cam.location, cam.rotation_euler = original
            print({RESULT_MARKER!r} + json.dumps({{"beauty": beauty, "views": views}}))
            """
        )
        return RenderBundle(beauty=payload["beauty"], views=payload.get("views", []))


_TARGET_TOOLS = {"assign_material", "set_transform", "add_modifier", "delete_object"}


def _hex_to_rgba(value: str) -> list[float]:
    """'#FF8C00' -> [1.0, 0.549, 0.0, 1.0] (sRGB, no gamma conversion)."""
    text = value.lstrip("#")
    if len(text) == 6:
        text += "FF"
    try:
        return [int(text[i:i + 2], 16) / 255 for i in range(0, 8, 2)]
    except ValueError:
        return [0.8, 0.8, 0.8, 1.0]


def _normalize_args(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Tolerate common argument aliases produced by LLMs."""
    args = dict(arguments)
    # Flatten SceneSpec-style nesting: {"id": ..., "parameters": {...}}
    if isinstance(args.get("parameters"), dict):
        nested = args.pop("parameters")
        args = {**nested, **args}
    if tool in {"create_primitive", "create_block", "create_blade_surface"} and (
        "object_id" not in args
    ):
        for alias in ("id", "name", "target"):
            if alias in args:
                args["object_id"] = args.pop(alias)
                break
    if tool in _TARGET_TOOLS and "target" not in args:
        for alias in ("object_id", "object", "name_of_object", "object_name", "name"):
            if alias in args:
                args["target"] = args.pop(alias)
                break
    if tool == "assign_material" and "name" not in args:
        for alias in ("material_name", "material"):
            if alias in args and alias != "material":
                args["name"] = args.pop(alias)
                break
    if tool == "add_modifier":
        if "kind" not in args and "type" not in args:
            for alias in ("modifier_type", "modifier", "mod_type"):
                if alias in args:
                    args["kind"] = args.pop(alias)
                    break
        # LLMs often put modifier settings at top level or under parameters
        # (already flattened above); fold common keys into options=.
        options = dict(args.get("options") or {})
        for key in (
            "levels",
            "render_levels",
            "thickness",
            "offset",
            "factor",
            "width",
            "segments",
        ):
            if key in args:
                options[key] = args.pop(key)
        if options:
            args["options"] = options
    if tool == "assign_material":
        if "name" not in args and "material" in args:
            args["name"] = args.pop("material")
        if "base_color" not in args and "color" in args:
            args["base_color"] = args.pop("color")
        color = args.get("base_color")
        if isinstance(color, str):
            args["base_color"] = _hex_to_rgba(color)
        elif isinstance(color, (list, tuple)):
            values = [float(c) for c in color[:4]]
            args["base_color"] = values + [1.0] * (4 - len(values))
    if tool == "setup_camera":
        if "location" not in args and "position" in args:
            args["location"] = args.pop("position")
        if "look_at" not in args and "target" in args:
            args["look_at"] = args.pop("target")
        if "lens" not in args and "fov_degrees" in args:
            fov = math.radians(float(args.pop("fov_degrees")))
            # 36mm full-frame horizontal FOV -> focal length
            args["lens"] = 18.0 / math.tan(fov / 2)
    if tool == "setup_instance_on_points":
        if "target" not in args:
            for alias in ("points_source", "base", "mesh"):
                if alias in args:
                    args["target"] = args.pop(alias)
                    break
        if "instance" not in args:
            for alias in ("instance_object", "prototype", "source"):
                if alias in args:
                    args["instance"] = args.pop(alias)
                    break
    if tool == "create_primitive":
        kind = str(args.get("kind", "cube")).lower()
        # Cylinder/cone: LLMs often pass depth as height; never treat it as block depth.
        if kind in {"cylinder", "cone"} and "height" not in args and "depth" in args:
            args["height"] = args.pop("depth")
    return args


# ----------------------------------------------------------------------
# Controlled bpy code templates: tool name -> code builder
# ----------------------------------------------------------------------


def _template_create_primitive(args: dict[str, Any]) -> str:
    kind = str(args.get("kind", "cube")).lower()
    operators = {
        "cube": "bpy.ops.mesh.primitive_cube_add",
        "sphere": "bpy.ops.mesh.primitive_uv_sphere_add",
        "cylinder": "bpy.ops.mesh.primitive_cylinder_add",
        "plane": "bpy.ops.mesh.primitive_plane_add",
        "cone": "bpy.ops.mesh.primitive_cone_add",
        "torus": "bpy.ops.mesh.primitive_torus_add",
        "monkey": "bpy.ops.mesh.primitive_monkey_add",
        "suzanne": "bpy.ops.mesh.primitive_monkey_add",
    }
    op = operators.get(kind, operators["cube"])
    return f"""
    args = {_py(args)}
    kind = str(args.get("kind", {kind!r})).lower()
    location = args.get("location", [0, 0, 0])
    # Same-name object would silently become "<name>.001"; replace it instead.
    existing = bpy.data.objects.get(args.get("object_id", ""))
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    {op}(location=location)
    obj = bpy.context.active_object
    obj.name = args.get("object_id", obj.name)
    if "scale" in args:
        obj.scale = args["scale"]
    if "rotation" in args:
        obj.rotation_euler = args["rotation"]
    # Cylinder/cone defaults: radius=1, depth=2. Map radius + height carefully.
    # Never apply block-style width/depth/height scaling here — LLMs often pass
    # depth meaning cylinder height, which previously blew objects up to ~2m.
    if kind in ("cylinder", "cone"):
        radius = float(args.get("radius", 1.0))
        height = float(args.get("height", args.get("depth", 2.0)))
        obj.scale = [radius, radius, height / 2.0]
    elif "size" in args:
        # Cube default edge is 2; Suzanne default is ~2 across — treat size as edge length.
        obj.scale = [args["size"] / 2] * 3
    elif "radius" in args:
        obj.scale = [args["radius"]] * 3
    elif "width" in args or "depth" in args or "height" in args:
        obj.scale = [
            args.get("width", 2.0) / 2,
            args.get("depth", 2.0) / 2,
            args.get("height", 2.0) / 2,
        ]
        if "height" in args and "location" not in args:
            obj.location[2] = float(args["height"]) / 2
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [obj.name]}}))
    """


def _template_set_transform(args: dict[str, Any]) -> str:
    return f"""
    args = {_py(args)}
    obj = bpy.data.objects[args["target"]]
    if "location" in args:
        obj.location = args["location"]
    if "rotation" in args:
        obj.rotation_euler = args["rotation"]
    if "scale" in args:
        obj.scale = args["scale"]
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [obj.name]}}))
    """


def _template_assign_material(args: dict[str, Any]) -> str:
    return f"""
    args = {_py(args)}
    obj = bpy.data.objects[args["target"]]
    name = args.get("name", args["target"] + "_mat")
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    # Look up by node type: the node *name* is localized in non-English Blender
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        color = args.get("base_color", [0.8, 0.8, 0.8, 1.0])
        if len(color) == 3:
            color = list(color) + [1.0]
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = args.get("metallic", 0.0)
        bsdf.inputs["Roughness"].default_value = args.get("roughness", 0.5)
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [obj.name]}}))
    """


def _template_add_modifier(args: dict[str, Any]) -> str:
    return f"""
    args = {_py(args)}
    obj = bpy.data.objects[args["target"]]
    # Accept either "kind" or "type" (LLMs use both).
    mod_type = str(args.get("kind") or args.get("type") or "").upper()
    if not mod_type:
        raise ValueError("add_modifier requires kind or type (e.g. SUBSURF, NODES)")
    modifier = obj.modifiers.new(name=args.get("name", mod_type), type=mod_type)
    for key, value in args.get("options", {{}}).items():
        if hasattr(modifier, key):
            setattr(modifier, key, value)
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [obj.name]}}))
    """


def _template_delete_object(args: dict[str, Any]) -> str:
    return f"""
    args = {_py(args)}
    obj = bpy.data.objects.get(args["target"])
    if obj is not None:
        bpy.data.objects.remove(obj, do_unlink=True)
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [args["target"]]}}))
    """


def _template_create_blade_surface(args: dict[str, Any]) -> str:
    """Thin elongated leaf/blade mesh (XY plane) for petal-style + SOLIDIFY workflows."""
    return f"""
    import bmesh
    import math
    args = {_py(args)}
    name = args.get("object_id", "blade")
    length = float(args.get("length", 0.22))
    width = float(args.get("width", 0.055))
    location = args.get("location", [0, 0, 0])
    tip = float(args.get("tip_sharpness", 0.7))  # 0=round tip, 1=pointy
    existing = bpy.data.objects.get(name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)

    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    # Closed silhouette in XY: stem at -Y, tip at +Y.
    # Build in unit space first, then scale so bounding box == (width, length).
    n = 24
    unit = []
    for i in range(n):
        ang = (i / n) * math.pi * 2.0
        y = math.cos(ang)  # -1 stem .. +1 tip
        x_raw = math.sin(ang)
        along = (y + 1.0) * 0.5
        profile = (0.35 + 0.65 * math.sin(along * math.pi)) * (1.0 - tip * along * along)
        unit.append((x_raw * profile, y, 0.0))
    max_x = max(abs(c[0]) for c in unit) or 1.0
    max_y = max(abs(c[1]) for c in unit) or 1.0
    coords = [
        (c[0] / max_x * width * 0.5, c[1] / max_y * length * 0.5, 0.0)
        for c in unit
    ]
    verts = [bm.verts.new(c) for c in coords]
    bm.verts.ensure_lookup_table()
    bm.faces.new(verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = location
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [obj.name]}}))
    """


def _template_setup_camera(args: dict[str, Any]) -> str:
    return f"""
    import mathutils
    args = {_py(args)}
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam_data = bpy.data.cameras.new("Camera")
        cam = bpy.data.objects.new("Camera", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam
    cam.location = args.get("location", [8, -8, 6])
    if "lens" in args:
        cam.data.lens = args["lens"]
    target = mathutils.Vector(args.get("look_at", [0, 0, 0]))
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [cam.name]}}))
    """


def _template_setup_three_point_lighting(args: dict[str, Any]) -> str:
    return f"""
    args = {_py(args)}
    scene = bpy.context.scene
    energy = args.get("energy", 1000)
    created = []
    presets = [
        ("KeyLight", (6, -6, 8), energy),
        ("FillLight", (-6, -4, 4), energy * 0.4),
        ("RimLight", (0, 8, 6), energy * 0.6),
    ]
    for name, location, power in presets:
        existing = bpy.data.objects.get(name)
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = power
        data.size = args.get("size", 5)
        light = bpy.data.objects.new(name, data)
        light.location = location
        scene.collection.objects.link(light)
        created.append(name)
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": created}}))
    """


def _template_set_world_background(args: dict[str, Any]) -> str:
    return f"""
    args = {_py(args)}
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        color = args.get("color", [0.05, 0.05, 0.08])
        if len(color) == 3:
            color = list(color) + [1.0]
        bg.inputs["Color"].default_value = color
        bg.inputs["Strength"].default_value = args.get("strength", 1.0)
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": ["World"]}}))
    """


def _template_setup_instance_on_points(args: dict[str, Any]) -> str:
    """Build a Geometry Nodes graph: Mesh → Points → Instance on Points."""
    return f"""
    args = {_py(args)}
    target_name = args.get("target") or args.get("points_source")
    instance_name = args.get("instance") or args.get("instance_object")
    if not target_name or not instance_name:
        raise ValueError("setup_instance_on_points requires target and instance")
    obj = bpy.data.objects[target_name]
    instance_obj = bpy.data.objects[instance_name]
    if obj.type != "MESH":
        raise ValueError(f"target '{{target_name}}' must be a MESH, got {{obj.type}}")

    group_name = args.get("group_name", f"{{target_name}}_InstanceOnPoints")
    # Replace prior group with the same name so re-runs are idempotent.
    existing_group = bpy.data.node_groups.get(group_name)
    if existing_group is not None:
        bpy.data.node_groups.remove(existing_group)

    ng = bpy.data.node_groups.new(group_name, "GeometryNodeTree")
    if hasattr(ng, "interface"):
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    else:
        ng.inputs.new("NodeSocketGeometry", "Geometry")
        ng.outputs.new("NodeSocketGeometry", "Geometry")

    nodes = ng.nodes
    links = ng.links
    group_in = nodes.new("NodeGroupInput")
    group_in.location = (-600, 0)
    group_out = nodes.new("NodeGroupOutput")
    group_out.location = (400, 0)

    mesh_to_points = nodes.new("GeometryNodeMeshToPoints")
    mesh_to_points.location = (-350, 0)
    mesh_to_points.mode = "VERTICES"

    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.location = (-350, -220)
    obj_info.transform_space = "ORIGINAL"
    obj_info.inputs["Object"].default_value = instance_obj
    # Do NOT use As Instance: hiding the prototype would also hide instances.
    if "As Instance" in obj_info.inputs:
        obj_info.inputs["As Instance"].default_value = False

    instance_on = nodes.new("GeometryNodeInstanceOnPoints")
    instance_on.location = (50, 0)
    scale = float(args.get("scale", 1.0))
    instance_on.inputs["Scale"].default_value = (scale, scale, scale)

    # Prefer named sockets; fall back to index for localized Blender builds.
    gin_geom = group_in.outputs.get("Geometry") or group_in.outputs[0]
    m2p_mesh = mesh_to_points.inputs.get("Mesh") or mesh_to_points.inputs[0]
    m2p_pts = mesh_to_points.outputs.get("Points") or mesh_to_points.outputs[0]
    iop_pts = instance_on.inputs.get("Points") or instance_on.inputs[0]
    iop_inst = instance_on.inputs.get("Instance") or instance_on.inputs[2]
    iop_out = instance_on.outputs.get("Instances") or instance_on.outputs[0]
    gout_geom = group_out.inputs.get("Geometry") or group_out.inputs[0]
    geom_socket = obj_info.outputs.get("Geometry") or obj_info.outputs[0]

    links.new(gin_geom, m2p_mesh)
    links.new(m2p_pts, iop_pts)
    links.new(geom_socket, iop_inst)

    # Optional: rotate instances to face along vertex normals.
    if args.get("align_to_normal", False):
        normal_in = nodes.new("GeometryNodeInputNormal")
        normal_in.location = (-350, 200)
        align = None
        for type_name in ("FunctionNodeAlignRotationToVector", "FunctionNodeAlignEulerToVector"):
            try:
                align = nodes.new(type_name)
                break
            except RuntimeError:
                continue
        if align is not None:
            align.location = (-100, 180)
            if "Vector" in align.inputs:
                links.new(normal_in.outputs["Normal"], align.inputs["Vector"])
            rot_out = align.outputs.get("Rotation") or align.outputs[0]
            if "Rotation" in instance_on.inputs:
                links.new(rot_out, instance_on.inputs["Rotation"])

    links.new(iop_out, gout_geom)

    # Attach / replace Geometry Nodes modifier on the points source.
    for mod in list(obj.modifiers):
        if mod.type == "NODES" and (
            mod.name == group_name or (mod.node_group and mod.node_group.name == group_name)
        ):
            obj.modifiers.remove(mod)
    modifier = obj.modifiers.new(group_name, "NODES")
    modifier.node_group = ng

    # Geometry is copied (As Instance=False), so hiding the prototype is safe
    # and avoids a stray Suzanne floating in the scene.
    if args.get("hide_instance", True):
        instance_obj.location = (0.0, 0.0, 0.0)
        instance_obj.hide_set(True)
        instance_obj.hide_render = True

    if args.get("realize_instances", False):
        realize = nodes.new("GeometryNodeRealizeInstances")
        realize.location = (250, 0)
        # Rewire: Instance on Points -> Realize -> Group Output
        for link in list(group_out.inputs["Geometry"].links):
            ng.links.remove(link)
        links.new(instance_on.outputs["Instances"], realize.inputs["Geometry"])
        links.new(realize.outputs["Geometry"], group_out.inputs["Geometry"])

    print({RESULT_MARKER!r} + json.dumps({{
        "ok": True,
        "changed": [obj.name, instance_obj.name],
        "node_group": group_name,
        "point_mode": "VERTICES",
    }}))
    """


def _template_run_arbitrary_python(args: dict[str, Any]) -> str:
    # Gated by PlanSafetyHook: reaches here only with requires_approval=True.
    code = str(args.get("code", ""))
    return f"""
    exec(compile({_py(code)}, "<agent_code>", "exec"))
    print({RESULT_MARKER!r} + json.dumps({{"ok": True, "changed": [], "message": "arbitrary code executed"}}))
    """


_TOOL_TEMPLATES = {
    "create_primitive": _template_create_primitive,
    "create_block": _template_create_primitive,
    "create_blade_surface": _template_create_blade_surface,
    "set_transform": _template_set_transform,
    "assign_material": _template_assign_material,
    "add_modifier": _template_add_modifier,
    "delete_object": _template_delete_object,
    "setup_camera": _template_setup_camera,
    "setup_three_point_lighting": _template_setup_three_point_lighting,
    "set_world_background": _template_set_world_background,
    "setup_instance_on_points": _template_setup_instance_on_points,
    "run_arbitrary_python": _template_run_arbitrary_python,
}

AVAILABLE_TOOLS = sorted(_TOOL_TEMPLATES)
