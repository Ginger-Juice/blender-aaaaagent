"""Cancel and delete task API helpers (unit-level status helpers)."""

from __future__ import annotations

from blender_agent.workflow.state import RunStatus


def test_cancelled_status_exists() -> None:
    assert RunStatus.CANCELLED.value == "cancelled"
    assert RunStatus.CANCELLED in RunStatus
