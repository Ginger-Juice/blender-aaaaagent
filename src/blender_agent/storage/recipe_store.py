from __future__ import annotations

from pathlib import Path

import yaml

from blender_agent.models.specs import RecipeSpec


class FileRecipeStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def load(self, name: str) -> RecipeSpec:
        path = self.root / f"{name}.yaml"
        return RecipeSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def save(self, recipe: RecipeSpec) -> Path:
        path = self.root / f"{recipe.name}.yaml"
        payload = recipe.model_dump(mode="json", exclude_none=True)
        path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    def record_success(self, name: str, promotion_threshold: int = 3) -> RecipeSpec:
        recipe = self.load(name)
        recipe.successful_runs += 1
        if recipe.successful_runs >= promotion_threshold:
            recipe.verified = True
        self.save(recipe)
        return recipe
