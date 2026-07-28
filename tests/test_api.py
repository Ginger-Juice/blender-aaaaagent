from fastapi.testclient import TestClient

from blender_agent.api.main import app

client = TestClient(app)


def test_index_serves_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Blender Agent" in response.text


def test_meta_exposes_tools_skills_hooks() -> None:
    response = client.get("/api/meta")
    assert response.status_code == 200
    payload = response.json()
    assert "create_primitive" in payload["tools"]
    assert "after_plan" in payload["hooks"]
    assert payload["models"]["critic"]


def test_unknown_task_returns_404() -> None:
    assert client.get("/api/tasks/nope").status_code == 404


def test_list_tasks_returns_array() -> None:
    response = client.get("/api/tasks")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
