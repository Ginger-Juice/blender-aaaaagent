"""Unit tests for model fallback chains and reasoning extraction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from blender_agent.agents.model_router import (
    build_role_chain,
    is_retryable_model_error,
    run_with_model_fallback,
)
from blender_agent.agents.reasoning import extract_thinking_text, merge_reasoning
from blender_agent.config import load_settings
from blender_agent.models.specs import SceneSpec


def test_build_role_chain_prefers_and_dedupes() -> None:
    chain = build_role_chain(
        preferred="zai:glm-5.2",
        fallback=["deepseek:deepseek-v4-pro", "zai:glm-5.2", "moonshotai:kimi-k3"],
        default="deepseek:deepseek-v4-pro",
    )
    assert chain[0] == "zai:glm-5.2"
    assert chain == [
        "zai:glm-5.2",
        "deepseek:deepseek-v4-pro",
        "moonshotai:kimi-k3",
    ]


def test_settings_catalog_includes_glm_and_kimi() -> None:
    settings = load_settings()
    ids = {entry.id for entry in settings.models.catalog}
    assert "zai:glm-5.2" in ids
    assert "moonshotai:kimi-k3" in ids
    assert settings.models.planner_fallback
    assert settings.models.critic_fallback


def test_is_retryable_model_error() -> None:
    assert is_retryable_model_error(RuntimeError("status_code: 503 high demand"))
    assert is_retryable_model_error(TimeoutError("timed out"))
    assert is_retryable_model_error(
        RuntimeError("UnexpectedModelBehavior: Exceeded maximum output retries (1)")
    )


def test_unexpected_model_behavior_name_is_retryable() -> None:
    class UnexpectedModelBehavior(Exception):
        pass

    assert is_retryable_model_error(
        UnexpectedModelBehavior("Exceeded maximum output retries (1)")
    )


def test_run_with_model_fallback_advances_after_retries() -> None:
    calls: list[str] = []

    async def run_once(model_id: str):
        calls.append(model_id)
        if model_id == "model-a":
            raise RuntimeError("503 unavailable")
        return f"ok:{model_id}"

    result, used = asyncio.run(
        run_with_model_fallback(
            run_once,
            chain=["model-a", "model-b"],
            retries_per_model=3,
        )
    )
    assert result == "ok:model-b"
    assert used == "model-b"
    assert calls == ["model-a", "model-a", "model-a", "model-b"]


def test_run_with_model_fallback_non_retryable_raises_immediately() -> None:
    async def run_once(model_id: str):
        raise ValueError("permanent")

    with pytest.raises(ValueError):
        asyncio.run(
            run_with_model_fallback(
                run_once,
                chain=["model-a", "model-b"],
                retries_per_model=3,
            )
        )


def test_extract_and_merge_thinking() -> None:
    thinking = SimpleNamespace(part_kind="thinking", content="native chain")
    message = SimpleNamespace(parts=[thinking])
    result = SimpleNamespace(all_messages=lambda: [message])
    assert extract_thinking_text(result) == "native chain"
    text, source = merge_reasoning("native chain", "structured note")
    assert source == "merged"
    assert "native chain" in text and "structured note" in text


def test_promote_preferred_reorders_list() -> None:
    from blender_agent.agents.model_router import promote_preferred

    assert promote_preferred(
        "zai:glm-5.2",
        ["deepseek:deepseek-v4-pro", "zai:glm-5.2", "moonshotai:kimi-k3"],
    ) == ["zai:glm-5.2", "deepseek:deepseek-v4-pro", "moonshotai:kimi-k3"]


def test_apply_default_model_updates_settings() -> None:
    from blender_agent.agents.model_router import apply_default_model
    from blender_agent.config import load_settings

    settings = load_settings()
    apply_default_model(settings, "planner", "zai:glm-5.2")
    assert settings.models.planner == "zai:glm-5.2"
    assert settings.models.planner_fallback[0] == "zai:glm-5.2"

