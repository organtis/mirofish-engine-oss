"""Finding a project by name. Added 2026-11-29 (Mirai app fork); see MODIFICATIONS.md.

The calling service names each run's project after the run and, after a crash or a lost
response, finds it again with GET /api/graph/project/list?name=<name>. The name filter is
applied before the limit, so a project is found however many newer ones exist.
"""

from datetime import datetime, timedelta

import pytest
from flask import Flask

from app.api import graph as graph_api
from app.models.project import ProjectManager


@pytest.fixture
def projects(tmp_path, monkeypatch):
    folder = tmp_path / "projects"
    folder.mkdir()
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(folder))
    return folder


def _list(query=""):
    app = Flask(__name__)
    with app.test_request_context(f"/api/graph/project/list{query}"):
        response = graph_api.list_projects()
    return response.get_json()


def _aged(name, minutes):
    project = ProjectManager.create_project(name)
    project.created_at = (datetime.now() - timedelta(minutes=minutes)).isoformat()
    ProjectManager.save_project(project)
    return project


def test_name_filter_finds_a_project_behind_the_limit(projects):
    wanted = _aged("mirofish-run-1", minutes=60)
    for i in range(3):
        _aged(f"mirofish-newer-{i}", minutes=i)

    unfiltered = _list("?limit=2")
    assert wanted.project_id not in [p["project_id"] for p in unfiltered["data"]]

    found = _list("?name=mirofish-run-1&limit=2")
    assert [p["project_id"] for p in found["data"]] == [wanted.project_id]
    assert found["count"] == 1


def test_name_filter_is_exact_and_lists_every_match_newest_first(projects):
    older = _aged("mirofish-run-1", minutes=30)
    newer = _aged("mirofish-run-1", minutes=1)
    _aged("mirofish-run-10", minutes=0)

    found = _list("?name=mirofish-run-1")
    assert [p["project_id"] for p in found["data"]] == [newer.project_id, older.project_id]


def test_no_match_is_an_empty_list(projects):
    _aged("mirofish-run-1", minutes=0)
    assert _list("?name=mirofish-run-2")["data"] == []


def test_without_a_name_the_list_is_unchanged(projects):
    for i in range(3):
        _aged(f"p{i}", minutes=i)
    data = _list("?limit=2")["data"]
    assert [p["name"] for p in data] == ["p0", "p1"]
