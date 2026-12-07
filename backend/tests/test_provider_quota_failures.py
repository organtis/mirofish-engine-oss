"""Failed tasks and runs carry error_code when a provider is out of quota, and quota errors
are neither retried nor replaced by fallbacks. Added 2026-11-24 (Mirai app fork); see
MODIFICATIONS.md."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from flask import Flask

from app.api import report as report_api
from app.api import simulation as simulation_api
from app.models.project import ProjectStatus
from app.models.task import TaskManager, TaskStatus
from app.services import simulation_runner as runner_module
from app.services.oasis_profile_generator import OasisProfileGenerator
from app.services.report_agent import ReportAgent
from app.services.simulation_config_generator import SimulationConfigGenerator
from app.services.simulation_manager import SimulationManager, SimulationStatus
from app.services.simulation_runner import RunnerStatus, SimulationRunner, SimulationRunState
from app.utils.openai_chat_compat import create_chat_completion
from app.utils.provider_quota import (
    LLM_QUOTA,
    QUOTA_MARKER_ENV,
    QUOTA_MARKER_FILE,
    ProviderQuotaError,
    write_quota_marker,
)
from test_simulation_start_race import SIM_ID, _prepare, _wait_for_task, prepare_env  # noqa: F401
from test_ontology_api_errors import _post_ontology


def _quota_error():
    request = httpx.Request("POST", "https://llm.example.com/v1/chat/completions")
    response = httpx.Response(
        402, request=request, content=json.dumps({"error": {"message": "SECRET-BODY"}})
    )
    client = openai.OpenAI(api_key="test", base_url="https://llm.example.com/v1", max_retries=0)
    return client._make_status_error_from_response(response)


class _RaisingCompletions:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        raise self.error


def _fake_client(error):
    completions = _RaisingCompletions(error)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


# ---------------------------------------------------------------- the LLM call itself


def test_chat_completion_turns_a_quota_answer_into_provider_quota_error():
    client, completions = _fake_client(_quota_error())
    with pytest.raises(ProviderQuotaError) as raised:
        create_chat_completion(client, model="m", messages=[])
    assert raised.value.code == LLM_QUOTA
    assert "SECRET-BODY" not in str(raised.value)
    assert completions.calls == 1


def test_chat_completion_passes_other_errors_unchanged():
    client, _ = _fake_client(ValueError("other"))
    with pytest.raises(ValueError):
        create_chat_completion(client, model="m", messages=[])


# ---------------------------------------------------------------- task model


def test_task_carries_error_code_and_old_failures_have_none():
    manager = TaskManager()
    quota_task = manager.create_task("t")
    manager.fail_task(quota_task, "out of quota", error_code=LLM_QUOTA)
    plain_task = manager.create_task("t")
    manager.fail_task(plain_task, "boom")

    assert manager.get_task(quota_task).to_dict()["error_code"] == LLM_QUOTA
    assert manager.get_task(plain_task).to_dict()["error_code"] is None


# ---------------------------------------------------------------- prepare


def test_prepare_profiles_stop_on_quota_without_retry_or_fallback():
    generator = OasisProfileGenerator.__new__(OasisProfileGenerator)
    generator.client, completions = _fake_client(_quota_error())
    generator.model_name = "m"
    generator._generate_profile_rule_based = MagicMock()

    with pytest.raises(ProviderQuotaError):
        generator._generate_profile_with_llm("Name", "Person", "summary", {}, "context")
    assert completions.calls == 1
    generator._generate_profile_rule_based.assert_not_called()


def test_prepare_config_stops_on_quota_without_retry_or_default(monkeypatch):
    generator = SimulationConfigGenerator.__new__(SimulationConfigGenerator)
    generator.client, completions = _fake_client(_quota_error())
    generator.model_name = "m"
    generator._should_stop = None
    monkeypatch.setattr("app.services.simulation_config_generator.time.sleep", lambda _s: None)

    with pytest.raises(ProviderQuotaError):
        generator._call_llm_with_retry("prompt", "system")
    assert completions.calls == 1


def test_prepare_task_and_simulation_carry_the_code(prepare_env):  # noqa: F811
    saved = []
    manager = simulation_api.SimulationManager()
    simulation = manager.get_simulation(SIM_ID)

    def prepare_simulation(**_kwargs):
        raise ProviderQuotaError(LLM_QUOTA)

    manager.prepare_simulation = prepare_simulation
    manager._save_simulation_state = saved.append

    status, body = _prepare({"simulation_id": SIM_ID, "force_regenerate": True})
    assert status == 200
    task = _wait_for_task(body["data"]["task_id"])

    assert task.status == TaskStatus.FAILED
    assert task.to_dict()["error_code"] == LLM_QUOTA
    assert simulation.status == SimulationStatus.FAILED
    assert simulation.error_code == LLM_QUOTA
    assert simulation in saved


def test_prepare_failed_state_passes_its_code_to_the_task(prepare_env):  # noqa: F811
    manager = simulation_api.SimulationManager()
    manager.prepare_simulation = lambda **_kwargs: SimpleNamespace(
        status=SimulationStatus.FAILED, error="out of quota", error_code=LLM_QUOTA
    )

    _, body = _prepare({"simulation_id": SIM_ID, "force_regenerate": True})
    task = _wait_for_task(body["data"]["task_id"])

    assert task.to_dict()["error_code"] == LLM_QUOTA


def test_simulation_state_round_trips_error_code(tmp_path, monkeypatch):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    sim_dir = tmp_path / "sim_q"
    sim_dir.mkdir()
    (sim_dir / "state.json").write_text(
        json.dumps({"status": "failed", "error": "x", "error_code": LLM_QUOTA})
    )
    (tmp_path / "sim_old").mkdir()
    (tmp_path / "sim_old" / "state.json").write_text(json.dumps({"status": "failed"}))

    manager = SimulationManager()
    assert manager.get_simulation("sim_q").to_dict()["error_code"] == LLM_QUOTA
    assert manager.get_simulation("sim_old").to_simple_dict()["error_code"] is None


# ---------------------------------------------------------------- ontology (synchronous)


def test_ontology_quota_error_answers_with_the_code(tmp_path, monkeypatch):
    from app import create_app
    from app.api import graph as graph_api
    from app.models.project import ProjectManager

    class FailingGenerator:
        def generate(self, **_kwargs):
            raise ProviderQuotaError(LLM_QUOTA) from _quota_error()

    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(graph_api, "OntologyGenerator", FailingGenerator)
    app = create_app()
    app.config.update(TESTING=True)
    response = _post_ontology(app.test_client())

    assert response.status_code == 502
    assert response.json["error_code"] == LLM_QUOTA
    assert "SECRET-BODY" not in response.get_data(as_text=True)
    project = ProjectManager.get_project(response.json["data"]["project_id"])
    assert project.status == ProjectStatus.FAILED


# ---------------------------------------------------------------- report


def test_report_agent_does_not_hide_quota_in_tools_or_outline():
    agent = ReportAgent.__new__(ReportAgent)
    agent.zep_tools = MagicMock()
    agent.zep_tools.get_entities_by_type.side_effect = ProviderQuotaError(LLM_QUOTA)
    agent.graph_id = "g"
    agent.tools = {"get_entities_by_type": {}}
    agent._posts = []
    with pytest.raises(ProviderQuotaError):
        agent._execute_tool("get_entities_by_type", {"entity_type": "Person"})

    agent.llm = MagicMock()
    agent.llm.chat_json.side_effect = ProviderQuotaError(LLM_QUOTA)
    agent.simulation_requirement = "x"
    agent.simulation_id = "s"
    agent.zep_tools.get_simulation_context.return_value = {
        "graph_statistics": {}, "total_entities": 0, "entity_types": [], "related_facts": []
    }
    with pytest.raises(ProviderQuotaError):
        agent.plan_outline()


def _run_report_task(monkeypatch, generate_report):
    simulation = SimpleNamespace(
        simulation_id="sim-1", project_id="proj-1", graph_id="graph-1",
        status=SimulationStatus.READY,
    )
    project = SimpleNamespace(
        project_id="proj-1", graph_id="graph-1",
        status=ProjectStatus.GRAPH_COMPLETED, simulation_requirement="x",
    )
    failures = []
    targets = []

    class Tasks:
        def create_task(self, **_kwargs):
            return "task-1"

        def update_task(self, *_args, **_kwargs):
            pass

        def complete_task(self, *_args, **_kwargs):
            pass

        def fail_task(self, task_id, error, error_code=None):
            failures.append((task_id, error_code))

    class Agent:
        def __init__(self, **_kwargs):
            pass

        def generate_report(self, *, progress_callback, report_id):
            return generate_report(report_id)

    class ParkedThread:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            targets.append(self.target)

    monkeypatch.setattr(
        report_api, "SimulationManager",
        lambda: SimpleNamespace(get_simulation=lambda _id: simulation),
    )
    monkeypatch.setattr(
        report_api.ProjectManager, "get_project", classmethod(lambda _c, _id: project)
    )
    monkeypatch.setattr(
        report_api.SimulationRunner, "get_run_state",
        classmethod(lambda _c, _id: SimpleNamespace(runner_status=RunnerStatus.COMPLETED)),
    )
    monkeypatch.setattr(
        report_api.ZepGraphMemoryManager, "get_updater", classmethod(lambda _c, _id: None)
    )
    monkeypatch.setattr(
        report_api.ReportManager, "get_report_by_simulation", classmethod(lambda _c, _id: None)
    )
    monkeypatch.setattr(report_api.ReportManager, "save_report", classmethod(lambda _c, _r: None))
    monkeypatch.setattr(report_api, "TaskManager", Tasks)
    monkeypatch.setattr(report_api, "ReportAgent", Agent)
    monkeypatch.setattr(report_api.threading, "Thread", ParkedThread)

    app = Flask(__name__)
    with app.test_request_context(
        "/api/report/generate", method="POST", json={"simulation_id": "sim-1"}
    ):
        result = report_api.generate_report()
    response = result[0] if isinstance(result, tuple) else result
    assert response.get_json()["success"] is True
    targets[0]()
    return failures


def test_report_task_carries_the_code_from_a_failed_report(monkeypatch):
    failures = _run_report_task(
        monkeypatch,
        lambda report_id: SimpleNamespace(
            report_id=report_id, status=report_api.ReportStatus.FAILED,
            error="out of quota", error_code=LLM_QUOTA,
        ),
    )
    assert failures == [("task-1", LLM_QUOTA)]


def test_report_task_carries_the_code_from_a_raised_error(monkeypatch):
    def raise_quota(_report_id):
        raise ProviderQuotaError(LLM_QUOTA)

    assert _run_report_task(monkeypatch, raise_quota) == [("task-1", LLM_QUOTA)]


def test_report_task_without_quota_has_no_code(monkeypatch):
    def raise_other(_report_id):
        raise RuntimeError("boom")

    assert _run_report_task(monkeypatch, raise_other) == [("task-1", None)]


# ---------------------------------------------------------------- simulation run (subprocess)


class _ExitedProcess:
    pid = 4242

    def __init__(self, returncode):
        self.returncode = returncode

    def poll(self):
        return self.returncode


def _monitor(tmp_path, monkeypatch, sim_id, returncode, marker):
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    sim_dir = tmp_path / sim_id
    sim_dir.mkdir()
    (sim_dir / "state.json").write_text(json.dumps({"status": "running"}))
    if marker:
        write_quota_marker(str(sim_dir / QUOTA_MARKER_FILE), LLM_QUOTA)
    state = SimulationRunState(simulation_id=sim_id, runner_status=RunnerStatus.RUNNING)
    SimulationRunner._run_states[sim_id] = state
    SimulationRunner._processes[sim_id] = _ExitedProcess(returncode)
    try:
        SimulationRunner._monitor_simulation(sim_id, "en")
    finally:
        SimulationRunner._run_states.pop(sim_id, None)
        SimulationRunner._processes.pop(sim_id, None)
        SimulationRunner._graph_memory_enabled.pop(sim_id, None)
    return state, SimulationManager().get_simulation(sim_id)


def test_run_stopped_by_quota_fails_with_the_code(tmp_path, monkeypatch):
    state, simulation = _monitor(tmp_path, monkeypatch, "sim_run_q", 1, marker=True)

    assert state.runner_status == RunnerStatus.FAILED
    assert state.to_dict()["error_code"] == LLM_QUOTA
    assert simulation.status == SimulationStatus.FAILED
    assert simulation.error_code == LLM_QUOTA
    saved = json.loads((tmp_path / "sim_run_q" / "run_state.json").read_text())
    assert saved["error_code"] == LLM_QUOTA
    assert SimulationRunner._load_run_state("sim_run_q").error_code == LLM_QUOTA


def test_run_failing_otherwise_has_no_code(tmp_path, monkeypatch):
    state, simulation = _monitor(tmp_path, monkeypatch, "sim_run_x", 1, marker=False)

    assert state.runner_status == RunnerStatus.FAILED
    assert state.to_dict()["error_code"] is None
    assert simulation.error_code is None


def test_run_completing_has_no_code(tmp_path, monkeypatch):
    state, _ = _monitor(tmp_path, monkeypatch, "sim_run_ok", 0, marker=False)

    assert state.runner_status == RunnerStatus.COMPLETED
    assert state.error_code is None


def test_run_start_passes_the_marker_path_and_clears_an_old_marker(tmp_path, monkeypatch):
    sim_id = "sim_run_env"
    sim_dir = tmp_path / sim_id
    sim_dir.mkdir()
    (sim_dir / "simulation_config.json").write_text(
        json.dumps({"time_config": {"total_simulation_hours": 1, "minutes_per_round": 60}})
    )
    write_quota_marker(str(sim_dir / QUOTA_MARKER_FILE), LLM_QUOTA)
    envs = []

    def fake_popen(_cmd, **kwargs):
        envs.append(kwargs["env"])
        assert not (sim_dir / QUOTA_MARKER_FILE).exists()
        return SimpleNamespace(pid=4242, poll=lambda: None)

    class NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(runner_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(runner_module.threading, "Thread", NoThread)
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager, "get_updater", classmethod(lambda _c, _id: None)
    )
    registries = [
        value for name, value in vars(SimulationRunner).items()
        if name.startswith("_") and isinstance(value, dict)
    ]
    try:
        SimulationRunner.start_simulation(sim_id, platform="parallel", max_rounds=1)
    finally:
        for registry in registries:
            entry = registry.pop(sim_id, None)
            if hasattr(entry, "close") and hasattr(entry, "write"):
                entry.close()

    assert envs[0][QUOTA_MARKER_ENV] == str(sim_dir / QUOTA_MARKER_FILE)


@pytest.mark.parametrize(
    "script",
    ["run_parallel_simulation.py", "run_twitter_simulation.py", "run_reddit_simulation.py"],
)
def test_run_scripts_install_the_quota_watch(script):
    import os

    path = os.path.join(os.path.dirname(runner_module.__file__), "..", "..", "scripts", script)
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "install_subprocess_watch_from_env()" in source
