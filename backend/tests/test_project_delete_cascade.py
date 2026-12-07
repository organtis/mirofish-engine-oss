"""Deleting a project removes its simulations and reports too. Added 2026-11-20 (Mirai
app fork, privacy: deleting a run or an account deletes its report, sources, agents and
questions); see MODIFICATIONS.md.

The calling service cleans up with DELETE /api/graph/project/<id>. A simulation
folder (`uploads/simulations/<sim>`: config with the scenario text, agent profiles,
simulation databases, logs) names its project in state.json; a report folder
(`uploads/reports/<report>`: report, agent log, console log) names its simulation in
meta.json. Both must go with the project.
"""

import json
import os
import subprocess
import sys

import pytest
from flask import Flask

from app.api import graph as graph_api
from app.models.project import ProjectManager
from app.models.task import TaskManager, TaskStatus
from app.services.report_agent import ReportManager
from app.services.simulation_manager import SimulationManager
from app.services.simulation_runner import RunnerStatus, SimulationRunState, SimulationRunner


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    simulations = tmp_path / "simulations"
    reports = tmp_path / "reports"
    for folder in (projects, simulations, reports):
        folder.mkdir()
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(projects))
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(simulations))
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(simulations))
    monkeypatch.setattr(ReportManager, "REPORTS_DIR", str(reports))
    monkeypatch.setattr(SimulationRunner, "_processes", {})
    monkeypatch.setattr(SimulationRunner, "_run_states", {})
    monkeypatch.setattr(SimulationRunner, "_monitor_threads", {})
    monkeypatch.setattr(SimulationRunner, "_finalization_locks", {})
    tasks = TaskManager()
    monkeypatch.setattr(tasks, "_tasks", {})
    return tmp_path


def _project(name="Project"):
    # No graph: these tests are about local files, not the Zep graph.
    return ProjectManager.create_project(name)


def _simulation(uploads, simulation_id, project_id):
    folder = uploads / "simulations" / simulation_id
    folder.mkdir()
    (folder / "state.json").write_text(
        json.dumps({"simulation_id": simulation_id, "project_id": project_id, "graph_id": ""})
    )
    (folder / "simulation_config.json").write_text('{"simulation_requirement": "secret scenario"}')
    (folder / "reddit_profiles.json").write_text("[]")
    return folder


def _report(uploads, report_id, simulation_id):
    folder = uploads / "reports" / report_id
    folder.mkdir()
    (folder / "meta.json").write_text(
        json.dumps({"report_id": report_id, "simulation_id": simulation_id})
    )
    (folder / "agent_log.jsonl").write_text("{}\n")
    (folder / "console_log.txt").write_text("log\n")
    return folder


def _delete(project_id):
    app = Flask(__name__)
    with app.test_request_context(f"/api/graph/project/{project_id}", method="DELETE"):
        result = graph_api.delete_project(project_id)
    response, status = result if isinstance(result, tuple) else (result, result.status_code)
    return response.get_json(), status


def test_project_delete_removes_its_simulations_and_reports(uploads):
    project = _project()
    other = _project("Other")
    sim = _simulation(uploads, "sim_aaaaaaaaaaaa", project.project_id)
    sim2 = _simulation(uploads, "sim_bbbbbbbbbbbb", project.project_id)
    report = _report(uploads, "report_aaaaaaaaaaaa", "sim_aaaaaaaaaaaa")
    report2 = _report(uploads, "report_bbbbbbbbbbbb", "sim_bbbbbbbbbbbb")
    # Old report format: <report id>.json / .md directly under reports/.
    legacy_json = uploads / "reports" / "report_legacy00000.json"
    legacy_json.write_text(json.dumps({"report_id": "report_legacy00000", "simulation_id": "sim_aaaaaaaaaaaa"}))
    legacy_md = uploads / "reports" / "report_legacy00000.md"
    legacy_md.write_text("# old")
    kept_sim = _simulation(uploads, "sim_cccccccccccc", other.project_id)
    kept_report = _report(uploads, "report_cccccccccccc", "sim_cccccccccccc")

    body, status = _delete(project.project_id)

    assert status == 200, body
    assert not os.path.exists(ProjectManager._get_project_dir(project.project_id))
    for gone in (sim, sim2, report, report2, legacy_json, legacy_md):
        assert not gone.exists(), gone
    for kept in (kept_sim, kept_report):
        assert kept.exists(), kept
    assert os.path.exists(ProjectManager._get_project_dir(other.project_id))


def test_delete_of_an_already_deleted_project_still_removes_its_leftovers(uploads):
    # Projects deleted before this fix left their simulations and reports behind; the
    # calling service treats 404 as done, so a repeated delete must still sweep them.
    sim = _simulation(uploads, "sim_dddddddddddd", "proj_000000000000")
    report = _report(uploads, "report_dddddddddddd", "sim_dddddddddddd")

    body, status = _delete("proj_000000000000")

    assert status == 404
    assert body["success"] is False
    assert not sim.exists()
    assert not report.exists()


def test_delete_is_idempotent(uploads):
    project = _project()
    _simulation(uploads, "sim_eeeeeeeeeeee", project.project_id)
    _report(uploads, "report_eeeeeeeeeeee", "sim_eeeeeeeeeeee")

    assert _delete(project.project_id)[1] == 200
    assert _delete(project.project_id)[1] == 404
    assert os.listdir(uploads / "simulations") == []
    assert os.listdir(uploads / "reports") == []


def test_unsafe_project_ids_delete_nothing(uploads):
    from app.services import project_data_cleanup

    sim = _simulation(uploads, "sim_ffffffffffff", "..")
    report = _report(uploads, "report_ffffffffffff", "sim_ffffffffffff")

    for bad in ("..", "", "a/b", "x" * 200):
        removed = project_data_cleanup.delete_project_runs(bad)
        assert removed == {"simulations": [], "reports": []}
    assert sim.exists()
    assert report.exists()


def test_symlinked_folders_are_not_followed(uploads, tmp_path):
    from app.services import project_data_cleanup

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "state.json").write_text(json.dumps({"project_id": "proj_111111111111"}))
    (outside / "keep.txt").write_text("not ours")
    os.symlink(outside, uploads / "simulations" / "sim_symlink00000")

    project_data_cleanup.delete_project_runs("proj_111111111111")

    assert (outside / "keep.txt").exists()


def test_a_running_simulation_blocks_the_delete(uploads):
    project = _project()
    sim = _simulation(uploads, "sim_gggggggggggg", project.project_id)
    report = _report(uploads, "report_gggggggggggg", "sim_gggggggggggg")
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    SimulationRunner._processes["sim_gggggggggggg"] = process
    try:
        body, status = _delete(project.project_id)
    finally:
        process.kill()
        process.wait()

    # The calling service stops the run first; a 409 makes its cleanup retry.
    assert status == 409, body
    assert sim.exists()
    assert report.exists()
    assert os.path.exists(ProjectManager._get_project_dir(project.project_id))


@pytest.mark.parametrize("task_type", ["simulation_prepare", "report_generate"])
def test_a_simulation_being_prepared_or_reported_blocks_the_delete(uploads, monkeypatch, task_type):
    # Preparation writes profiles and config into the folder from a thread with no
    # process; a delete meanwhile would see the folder rebuilt after a 200.
    project = _project()
    project.graph_id = "graph-1"
    ProjectManager.save_project(project)
    sim = _simulation(uploads, "sim_hhhhhhhhhhhh", project.project_id)
    graph_deletes = []

    class Builder:
        def __init__(self, **_kwargs):
            pass

        def delete_graph(self, graph_id):
            graph_deletes.append(graph_id)

    monkeypatch.setattr(graph_api, "GraphBuilderService", Builder)
    tasks = TaskManager()
    task_id = tasks.create_task(task_type, metadata={"simulation_id": "sim_hhhhhhhhhhhh"})
    tasks.update_task(task_id, status=TaskStatus.PROCESSING)

    body, status = _delete(project.project_id)

    assert status == 409, body
    assert sim.exists()
    # A 409 deletes nothing, the graph included.
    assert graph_deletes == []

    tasks.complete_task(task_id, {})
    body, status = _delete(project.project_id)
    assert status == 200, body
    assert not sim.exists()
    assert graph_deletes == ["graph-1"]


@pytest.mark.parametrize("runner_status", [RunnerStatus.STARTING, RunnerStatus.STOPPING])
def test_a_starting_or_stopping_run_blocks_the_delete(uploads, runner_status):
    project = _project()
    sim = _simulation(uploads, "sim_iiiiiiiiiiii", project.project_id)
    SimulationRunner._run_states["sim_iiiiiiiiiiii"] = SimulationRunState(
        simulation_id="sim_iiiiiiiiiiii", runner_status=runner_status
    )

    assert _delete(project.project_id)[1] == 409
    assert sim.exists()


def test_a_finalizing_run_blocks_the_delete(uploads):
    project = _project()
    sim = _simulation(uploads, "sim_jjjjjjjjjjjj", project.project_id)
    lock = SimulationRunner._finalization_lock("sim_jjjjjjjjjjjj")
    with lock:
        assert _delete(project.project_id)[1] == 409
    assert sim.exists()
    assert _delete(project.project_id)[1] == 200
    assert not sim.exists()


def test_a_removal_that_fails_part_way_is_finished_by_the_next_delete(uploads, monkeypatch):
    # The removal helpers live in utils/safe_paths (shared with report and project delete).
    from app.utils import safe_paths

    project = _project()
    sim = _simulation(uploads, "sim_kkkkkkkkkkkk", project.project_id)
    report = _report(uploads, "report_kkkkkkkkkkkk", "sim_kkkkkkkkkkkk")
    real_rmtree = safe_paths.shutil.rmtree
    # Nothing is removed on the first try, as if every file were busy.
    monkeypatch.setattr(safe_paths.shutil, "rmtree", lambda *_a, **_k: None)

    assert _delete(project.project_id)[1] == 200
    assert not sim.exists()
    assert not report.exists()
    leftovers = os.listdir(uploads / "simulations") + os.listdir(uploads / "reports")
    assert len(leftovers) == 2 and all(n.startswith(".deleting-") for n in leftovers)

    monkeypatch.setattr(safe_paths.shutil, "rmtree", real_rmtree)
    _delete("proj_222222222222")  # any later delete sweeps them
    assert os.listdir(uploads / "simulations") == []
    assert os.listdir(uploads / "reports") == []
