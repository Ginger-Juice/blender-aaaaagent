from pathlib import Path

from blender_agent.config import load_settings
from blender_agent.skills.loader import SkillLoader


def test_settings_load_from_yaml() -> None:
    settings = load_settings()

    assert settings.blender.port == 9876
    assert 0 <= settings.workflow.minimum_score <= 1
    assert settings.models.critic
    assert settings.workflow.reset_scene_per_task is False
    assert settings.models.retries_per_model >= 1
    assert any(e.id == "zai:glm-5.2" for e in settings.models.catalog)


def test_general_skills_exist_and_are_not_task_specific() -> None:
    settings = load_settings()
    loader = SkillLoader(settings.skills_dir)
    skills = loader.load()
    names = {s.name for s in skills}
    # Specific one-off task skills should not live here.
    assert not any("bamboo" in n.lower() or "竹蜻蜓" in n for n in names)
    assert any("thin surface" in n for n in names)
    assert any("geometry nodes" in n or "instance" in n for n in names)


def test_thin_surface_skill_matches_leaf_style_goals() -> None:
    settings = load_settings()
    loader = SkillLoader(settings.skills_dir)
    matched = loader.match("仿照场景中花瓣建模方式，建一个竹蜻蜓叶子")
    assert any("thin surface" in s.name for s in matched)


def test_skill_loader_matches_keywords(tmp_path: Path) -> None:
    (tmp_path / "night-lighting.md").write_text(
        "---\nname: night lighting\nkeywords: 夜景, night, neon\n---\n"
        "Use cold rim light.",
        encoding="utf-8",
    )
    loader = SkillLoader(tmp_path)

    matched = loader.match("建一个赛博朋克夜景城市")
    assert len(matched) == 1
    assert matched[0].name == "night lighting"

    prompt = loader.augment_prompt("night city", "base prompt")
    assert "Use cold rim light." in prompt
    assert loader.match("a daylight park scene") == []
