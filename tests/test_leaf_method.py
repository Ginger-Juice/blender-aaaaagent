"""General modeling helpers: arg aliases and planner build_guide soft path."""

from __future__ import annotations

from blender_agent.models.specs import SceneObjectSpec, SceneSpec
from blender_agent.tools.socket_gateway import _normalize_args


def test_cylinder_depth_normalized_to_height() -> None:
    args = _normalize_args(
        "create_primitive",
        {
            "object_id": "central_hub",
            "kind": "cylinder",
            "radius": 0.02,
            "depth": 0.12,
            "location": [0, 0, 0],
        },
    )
    assert args["height"] == 0.12
    assert "depth" not in args


def test_add_modifier_accepts_modifier_type_alias() -> None:
    args = _normalize_args(
        "add_modifier",
        {
            "object_id": "bamboo_dragonfly_leaf",
            "modifier_type": "SUBSURF",
            "parameters": {"levels": 2, "render_levels": 2},
        },
    )
    assert args["target"] == "bamboo_dragonfly_leaf"
    assert args["kind"] == "SUBSURF"
    assert args["options"]["levels"] == 2
    assert args["options"]["render_levels"] == 2


def test_target_tools_accept_object_name_alias() -> None:
    for tool in ("add_modifier", "assign_material", "delete_object", "set_transform"):
        args = _normalize_args(
            tool,
            {"object_name": "bamboo_dragonfly_leaf", "kind": "SUBSURF"},
        )
        assert args["target"] == "bamboo_dragonfly_leaf"


def test_scene_spec_supports_build_guide() -> None:
    scene = SceneSpec(
        name="demo",
        objects=[SceneObjectSpec(id="leaf", kind="blade", parameters={"length": 1, "width": 0.2})],
        build_guide=[
            "create_blade_surface for leaf",
            "add_modifier SUBSURF then SOLIDIFY",
        ],
    )
    assert len(scene.build_guide) == 2
