from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelCatalogEntry(BaseModel):
    id: str
    label: str
    roles: list[str] = Field(default_factory=list)
    vision: bool = False


class ModelSettings(BaseModel):
    """Model name per expert, in pydantic-ai format, e.g. `openai:gpt-4o`."""

    planner: str = "openai:gpt-4o"
    code_expert: str = "openai:gpt-4o"
    # Critic must be a vision-capable model: it receives render images.
    critic: str = "openai:gpt-4o"
    # Task router (intent: model vs inspect). Empty/omitted → reuse planner.
    router: str | None = None
    # Same-model attempts before advancing to the next fallback entry.
    retries_per_model: int = Field(default=3, ge=1, le=8)
    planner_fallback: list[str] = Field(default_factory=list)
    code_expert_fallback: list[str] = Field(default_factory=list)
    critic_fallback: list[str] = Field(default_factory=list)
    catalog: list[ModelCatalogEntry] = Field(default_factory=list)


class BlenderSettings(BaseModel):
    host: str = "localhost"
    port: int = 9876
    timeout_seconds: float = 90.0


class RenderSettings(BaseModel):
    resolution_x: int = 1280
    resolution_y: int = 720
    engine: str = "BLENDER_EEVEE_NEXT"
    samples: int = 32
    extra_views: int = 3


class WorkflowSettings(BaseModel):
    max_iterations: int = 3
    minimum_score: float = Field(default=0.75, ge=0, le=1)
    minimum_improvement: float = Field(default=0.02, ge=0, le=1)
    # Wipe the live Blender scene before each modeling task.
    # Default False: never delete existing content unless explicitly enabled.
    reset_scene_per_task: bool = False


class Settings(BaseSettings):
    """Central configuration.

    Priority: environment variables > .env > config.yaml > code defaults.
    Environment variables use the BLENDER_AGENT_ prefix with __ as nesting
    delimiter, e.g. BLENDER_AGENT_BLENDER__PORT=9999.
    """

    model_config = SettingsConfigDict(
        env_prefix="BLENDER_AGENT_",
        env_nested_delimiter="__",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        yaml_file=PROJECT_ROOT / "config.yaml",
        yaml_file_encoding="utf-8",
        extra="ignore",
    )

    models: ModelSettings = ModelSettings()
    blender: BlenderSettings = BlenderSettings()
    render: RenderSettings = RenderSettings()
    workflow: WorkflowSettings = WorkflowSettings()
    output_dir: Path = PROJECT_ROOT / "outputs"
    recipes_dir: Path = PROJECT_ROOT / "recipes"
    skills_dir: Path = PROJECT_ROOT / "skills"

    @field_validator("output_dir", "recipes_dir", "skills_dir", mode="after")
    @classmethod
    def _anchor_to_project_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value
    # Import paths of extra hooks, e.g. "my_hooks:RenderBudgetHook" with
    # optional event, e.g. {event: before_render, target: my_hooks:RenderBudgetHook}
    hooks: list[dict[str, str]] = Field(default_factory=list)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings() -> Settings:
    # Export .env into os.environ as well: pydantic-ai reads provider API keys
    # (OPENAI_API_KEY, DEEPSEEK_API_KEY, ...) directly from the environment.
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings()
