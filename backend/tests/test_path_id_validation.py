"""Ids from requests never reach a filesystem path unchecked. Added 2026-11-20 (Mirai
app fork, security); see MODIFICATIONS.md.

Ids are validated before they become paths (path traversal). Every route and manager
that joins a request id to a path checks it against `[A-Za-z0-9_-]{1,128}` (the
project-delete cascade's rule), never removes through a symlink, and removes by
rename-then-delete.
"""

import json
import os

import pytest

from app import create_app
from app.models.project import ProjectManager
from app.models.task import TaskManager
from app.services.report_agent import ReportManager
from app.services.simulation_manager import SimulationManager
from app.services.simulation_runner import SimulationRunner

TOKEN = "t" * 40
BAD_IDS = ["..", ".", "../projects", "a/b", "x" * 129, "", "sim id", "sim\x00"]


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    root = tmp_path / "uploads"
    for name in ("projects", "simulations", "reports"):
        (root / name).mkdir(parents=True)
    # Something the traversal would destroy.
    (root / "projects" / "proj_keep").mkdir()
    (root / "projects" / "proj_keep" / "project.json").write_text("{}")
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(root / "projects"))
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(root / "simulations"))
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(root / "simulations"))
    monkeypatch.setattr(SimulationRunner, "_run_states", {})
    monkeypatch.setattr(ReportManager, "REPORTS_DIR", str(root / "reports"))
    monkeypatch.setattr(TaskManager(), "_tasks", {})
    return root


@pytest.fixture
def client():
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=TOKEN)
    return app.test_client()


def _auth():
    return {"Authorization": f"Bearer {TOKEN}"}


# --- the reported bug -----------------------------------------------------------------

def test_delete_report_dotdot_route_keeps_uploads(uploads, client):
    response = client.delete("/api/report/..", headers=_auth())
    assert response.status_code == 400
    assert (uploads / "projects" / "proj_keep" / "project.json").exists()
    assert (uploads / "reports").is_dir()


@pytest.mark.parametrize("report_id", BAD_IDS)
def test_report_manager_delete_rejects_unsafe_ids(uploads, report_id):
    assert ReportManager.delete_report(report_id) is False
    assert (uploads / "projects" / "proj_keep" / "project.json").exists()
    assert (uploads / "reports").is_dir()


def test_report_delete_never_follows_a_symlink(uploads, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    os.symlink(outside, uploads / "reports" / "report_link")
    assert ReportManager.delete_report("report_link") is False
    assert (outside / "keep.txt").exists()


def test_report_delete_removes_folder_and_legacy_files(uploads):
    folder = uploads / "reports" / "report_abc"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"report_id": "report_abc"}))
    (folder / "agent_log.jsonl").write_text("{}\n")
    assert ReportManager.delete_report("report_abc") is True
    assert sorted(os.listdir(uploads / "reports")) == []

    (uploads / "reports" / "report_old.json").write_text("{}")
    (uploads / "reports" / "report_old.md").write_text("# r")
    assert ReportManager.delete_report("report_old") is True
    assert sorted(os.listdir(uploads / "reports")) == []


# --- every route: ids in the URL, the query and the JSON body -------------------------

@pytest.mark.parametrize("method,path", [
    ("delete", "/api/report/.."),
    ("get", "/api/report/.."),
    ("get", "/api/report/../progress"),
    ("get", "/api/report/../agent-log"),
    ("get", "/api/report/../console-log"),
    ("get", "/api/report/by-simulation/.."),
    ("get", "/api/report/check/.."),
    ("get", "/api/simulation/.."),
    ("get", "/api/simulation/../config"),
    ("get", "/api/simulation/../config/realtime"),
    ("get", "/api/simulation/../profiles/realtime"),
    ("get", "/api/simulation/../posts"),
    ("get", "/api/simulation/../run-status"),
    ("get", "/api/graph/project/.."),
    ("delete", "/api/graph/project/.."),
    ("get", "/api/graph/task/.."),
    ("get", "/api/graph/snapshot/.."),
    ("get", "/api/graph/data/.."),
    ("delete", "/api/graph/delete/.."),
    ("get", "/api/simulation/entities/.."),
])
def test_unsafe_url_ids_are_rejected(uploads, client, method, path):
    response = getattr(client, method)(path, headers=_auth())
    assert response.status_code == 400, response.get_json()


@pytest.mark.parametrize("path,field", [
    ("/api/simulation/start", "simulation_id"),
    ("/api/simulation/stop", "simulation_id"),
    ("/api/simulation/prepare", "simulation_id"),
    ("/api/simulation/prepare/status", "simulation_id"),
    ("/api/simulation/create", "project_id"),
    ("/api/simulation/env-status", "simulation_id"),
    ("/api/simulation/interview", "simulation_id"),
    ("/api/report/generate", "simulation_id"),
    ("/api/report/generate/status", "report_id"),
    ("/api/report/chat", "simulation_id"),
    ("/api/graph/build", "project_id"),
])
@pytest.mark.parametrize("bad", ["..", "../projects/proj_keep", 5])
def test_unsafe_body_ids_are_rejected(uploads, client, path, field, bad):
    response = client.post(path, json={field: bad}, headers=_auth())
    assert response.status_code == 400, response.get_json()
    assert (uploads / "projects" / "proj_keep" / "project.json").exists()


def test_unsafe_query_ids_are_rejected(uploads, client):
    response = client.get("/api/report/list?simulation_id=..", headers=_auth())
    assert response.status_code == 400


def test_safe_ids_pass_through(uploads, client):
    response = client.get("/api/report/report_missing", headers=_auth())
    assert response.status_code == 404
    # Task ids are uuid4 strings (hyphens).
    response = client.get("/api/graph/task/0b9e2c1e-6a51-4c43-9d8e-2f7d1d8b9a10",
                          headers=_auth())
    assert response.status_code == 404
    # A null id is "not given", left to the route.
    response = client.post("/api/report/generate/status",
                           json={"report_id": None, "task_id": None}, headers=_auth())
    assert response.get_json().get("error") != "invalid report_id"


@pytest.mark.parametrize("platform", ["../../projects/proj_keep/x", "x"])
def test_posts_and_comments_reject_unknown_platform(uploads, client, platform):
    for route in ("posts", "comments"):
        response = client.get(f"/api/simulation/sim_abc/{route}?platform={platform}",
                              headers=_auth())
        assert response.status_code == 400


# --- managers (defence in depth for internal callers) ---------------------------------

@pytest.mark.parametrize("bad", BAD_IDS)
def test_project_manager_rejects_unsafe_ids(uploads, bad):
    assert ProjectManager.get_project(bad) is None
    assert ProjectManager.delete_project(bad) is False
    assert (uploads / "projects" / "proj_keep" / "project.json").exists()


def test_project_delete_does_not_follow_symlink(uploads, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    os.symlink(outside, uploads / "projects" / "proj_link")
    assert ProjectManager.delete_project("proj_link") is False
    assert (outside / "keep.txt").exists()


@pytest.mark.parametrize("bad", BAD_IDS)
def test_simulation_manager_rejects_unsafe_ids(uploads, bad):
    manager = SimulationManager()
    with pytest.raises(ValueError):
        manager._get_simulation_dir(bad)
    assert manager.get_simulation(bad) is None
    assert sorted(os.listdir(uploads / "simulations")) == []


@pytest.mark.parametrize("bad", BAD_IDS)
def test_simulation_runner_rejects_unsafe_ids(uploads, bad):
    assert SimulationRunner.get_run_state(bad) is None
    with pytest.raises(ValueError):
        SimulationRunner.cleanup_simulation_logs(bad)
    assert (uploads / "projects" / "proj_keep" / "project.json").exists()


@pytest.mark.parametrize("bad", BAD_IDS)
def test_report_manager_paths_reject_unsafe_ids(uploads, bad):
    assert ReportManager.get_report(bad) is None
    with pytest.raises(ValueError):
        ReportManager._get_report_folder(bad)


# --- review follow-ups ----------------------------------------------------------------

def test_unsafe_id_from_an_internal_caller_is_a_400(uploads):
    from app.utils.safe_paths import UnsafeIdError

    app = create_app()
    app.config.update(TESTING=True)

    @app.route("/api/test/unsafe")
    def unsafe():
        raise UnsafeIdError("invalid report_id")

    response = app.test_client().get("/api/test/unsafe")
    assert response.status_code == 400
    assert response.get_json() == {"success": False, "error": "invalid report_id"}


def test_report_delete_while_generating_is_a_409(uploads, client):
    from app.models.task import TaskStatus

    folder = uploads / "reports" / "report_busy"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"report_id": "report_busy"}))
    tasks = TaskManager()
    task_id = tasks.create_task("report_generate", metadata={"report_id": "report_busy"})
    tasks.update_task(task_id, status=TaskStatus.PROCESSING)

    response = client.delete("/api/report/report_busy", headers=_auth())
    assert response.status_code == 409
    assert folder.exists()

    tasks.complete_task(task_id, {})
    response = client.delete("/api/report/report_busy", headers=_auth())
    assert response.status_code == 200
    assert not folder.exists()
