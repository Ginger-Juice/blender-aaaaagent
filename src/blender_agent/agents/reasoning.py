from __future__ import annotations

from typing import Any

from blender_agent.models.specs import ReasoningEntry


def extract_thinking_text(result: Any) -> str:
    """Collect ThinkingPart content from a pydantic-ai run result."""
    chunks: list[str] = []
    messages = []
    if hasattr(result, "all_messages"):
        try:
            messages = list(result.all_messages())
        except Exception:
            messages = []
    for message in messages:
        parts = getattr(message, "parts", None) or []
        for part in parts:
            kind = getattr(part, "part_kind", None) or getattr(part, "kind", None)
            if kind == "thinking" or type(part).__name__ == "ThinkingPart":
                content = getattr(part, "content", None)
                if content:
                    chunks.append(str(content).strip())
    return "\n\n".join(c for c in chunks if c)


def merge_reasoning(thinking: str, structured: str) -> tuple[str, str]:
    """Prefer native thinking; append structured rationale when both exist."""
    thinking = (thinking or "").strip()
    structured = (structured or "").strip()
    if thinking and structured:
        if structured in thinking:
            return thinking, "thinking_part"
        return f"{thinking}\n---\n{structured}", "merged"
    if thinking:
        return thinking, "thinking_part"
    if structured:
        return structured, "structured"
    return "", "structured"


def apply_merged_reasoning(output: Any, result: Any, *, field: str = "reasoning") -> tuple[str, str]:
    """Merge thinking into output.<field> and return (text, source)."""
    structured = str(getattr(output, field, "") or "")
    text, source = merge_reasoning(extract_thinking_text(result), structured)
    if text and hasattr(output, field):
        setattr(output, field, text)
    return text, source


def make_reasoning_entry(
    *,
    role: str,
    text: str,
    source: str,
    iteration: int = 0,
    model: str | None = None,
) -> ReasoningEntry | None:
    if not text.strip():
        return None
    return ReasoningEntry(
        role=role,
        text=text.strip(),
        source=source,
        iteration=iteration,
        model=model,
    )
