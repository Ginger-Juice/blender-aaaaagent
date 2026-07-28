from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")

_RETRYABLE_TOKENS = (
    "503",
    "429",
    "unavailable",
    "high demand",
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "overloaded",
    "resource_exhausted",
)


def is_retryable_model_error(exc: BaseException) -> bool:
    """True for transient / output-schema failures that warrant retry/fallback."""
    text = str(exc).lower()
    name = type(exc).__name__.lower()
    # Structured-output validation failures: retry same model or fall over.
    if "unexpectedmodel" in name or "output retries" in text:
        return True
    if "validation" in name and "model" in name:
        return True
    if any(token in text for token in _RETRYABLE_TOKENS):
        return True
    # pydantic-ai ModelHTTPError / ModelAPIError without matching body text
    return "modelhttp" in name or "modelapi" in name


def build_role_chain(
    *,
    preferred: str | None,
    fallback: list[str],
    default: str,
) -> list[str]:
    """Preferred first, then fallback list (deduped). Default fills an empty chain."""
    chain: list[str] = []
    for model_id in [preferred, *fallback, default]:
        if model_id and model_id not in chain:
            chain.append(model_id)
    return chain


def role_fallback_list(settings: Any, role: str) -> list[str]:
    models = settings.models
    if role == "planner":
        return list(models.planner_fallback or [models.planner])
    if role == "code_expert":
        return list(models.code_expert_fallback or [models.code_expert])
    if role == "critic":
        return list(models.critic_fallback or [models.critic])
    raise ValueError(f"unknown role: {role}")


def resolve_role_chain(
    settings: Any,
    role: str,
    preferred: str | None = None,
) -> list[str]:
    default = {
        "planner": settings.models.planner,
        "code_expert": settings.models.code_expert,
        "critic": settings.models.critic,
    }[role]
    return build_role_chain(
        preferred=preferred or default,
        fallback=role_fallback_list(settings, role),
        default=default,
    )


def catalog_allows(settings: Any, model_id: str, role: str) -> bool:
    catalog = settings.models.catalog or []
    if not catalog:
        return True
    for entry in catalog:
        if entry.id == model_id and role in entry.roles:
            return True
    return False


def promote_preferred(preferred: str, fallback: list[str]) -> list[str]:
    """Put preferred first; keep remaining entries in their previous order."""
    rest = [model_id for model_id in fallback if model_id and model_id != preferred]
    if preferred:
        return [preferred, *rest]
    return rest


def apply_default_model(settings: Any, role: str, model_id: str) -> None:
    """Update runtime preferred model and reorder that role's fallback list."""
    if not catalog_allows(settings, model_id, role):
        raise ValueError(f"model '{model_id}' is not allowed for role '{role}'")
    models = settings.models
    if role == "planner":
        models.planner = model_id
        models.planner_fallback = promote_preferred(model_id, list(models.planner_fallback))
    elif role == "code_expert":
        models.code_expert = model_id
        models.code_expert_fallback = promote_preferred(
            model_id, list(models.code_expert_fallback)
        )
    elif role == "critic":
        models.critic = model_id
        models.critic_fallback = promote_preferred(model_id, list(models.critic_fallback))
    else:
        raise ValueError(f"unknown role: {role}")


async def run_with_model_fallback(
    run_once: Callable[[str], Awaitable[T]],
    *,
    chain: list[str],
    retries_per_model: int = 3,
    on_attempt: Callable[[str, int, BaseException | None], None] | None = None,
) -> tuple[T, str]:
    """Try each model in chain; retry the same model on transient errors, then advance."""
    if not chain:
        raise ValueError("model chain is empty")

    last_error: BaseException | None = None
    for index, model_id in enumerate(chain):
        for attempt in range(retries_per_model):
            try:
                result = await run_once(model_id)
                if on_attempt is not None:
                    on_attempt(model_id, attempt, None)
                return result, model_id
            except BaseException as exc:
                last_error = exc
                if on_attempt is not None:
                    on_attempt(model_id, attempt, exc)
                retryable = is_retryable_model_error(exc)
                if not retryable:
                    raise
                more_attempts = attempt + 1 < retries_per_model
                more_models = index + 1 < len(chain)
                if more_attempts:
                    await asyncio.sleep(min(2**attempt, 8))
                    continue
                if more_models:
                    break  # advance to next model
                raise
    assert last_error is not None
    raise last_error
