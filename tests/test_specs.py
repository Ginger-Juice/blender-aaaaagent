from blender_agent.models.specs import RecipeSpec, SceneObjectSpec, SceneSpec


def test_scene_spec_round_trip() -> None:
    scene = SceneSpec(
        name="cube-study",
        objects=[
            SceneObjectSpec(
                id="hero",
                kind="cube",
                parameters={"size": 2.0},
            )
        ],
        acceptance_criteria=["hero object exists"],
    )

    assert SceneSpec.model_validate_json(scene.model_dump_json()) == scene


def test_recipe_requires_steps() -> None:
    recipe = RecipeSpec(name="cube", steps=[])

    assert recipe.verified is False
    assert recipe.successful_runs == 0
