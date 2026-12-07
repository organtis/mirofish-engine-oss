"""Usage scope through real endpoints and their background threads (Mirai app fork).
Added 2026-11-19; see MODIFICATIONS.md.

The LLM is faked at the HTTP transport (httpx), so every call goes through the real openai
SDK and the usage hook. Removing `bind_context` from a thread or executor start makes
these tests fail: the call then runs without the request's scope and records nothing.
"""

import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from app import create_app
from app.api import report as report_api
from app.api import simulation as simulation_api
from app.config import Config
from app.models.project import ProjectManager, ProjectStatus
from app.models.task import TaskManager
from app.services import graph_builder as graph_builder_module
from app.services import simulation_manager as simulation_manager_module
from app.services.simulation_manager import SimulationManager
from app.services.simulation_runner import RunnerStatus
from app.services.zep_entity_reader import EntityNode, FilteredEntities
from app.utils import usage
from app.utils.llm_client import LLMClient

TOKEN = "t" * 40
PROFILE_REPLY = {
    "tagline": "Cafe owner",
    "bio": "Runs a small cafe.",
    "persona": "A pragmatic small-business owner who follows local news.",
    "age": 41,
    "gender": "female",
    "mbti": "ISTJ",
    "country": "Germany",
    "profession": "Cafe owner",
    "interested_topics": ["local business"],
}


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", str(tmp_path))
    monkeypatch.setattr(Config, "LLM_API_KEY", "k")
    monkeypatch.setattr(Config, "LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setattr(Config, "LLM_MODEL_NAME", "main-model")
    monkeypatch.setattr(Config, "LLM_AGENT_MODEL_NAME", "agent-model")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.setattr(usage, "_process_scope", None)
    monkeypatch.delenv(usage.DIR_ENV, raising=False)

    real_handle = httpx.HTTPTransport.handle_request

    def fake_llm(self, request):
        if request.url.host != "llm.test":
            return real_handle(self, request)
        body = json.loads(request.content)
        reply = PROFILE_REPLY
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(reply)}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_llm)
    return tmp_path


def _client():
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=TOKEN)
    return app.test_client()


def _headers(run):
    return {"Authorization": f"Bearer {TOKEN}", "X-MiroFish-Run": run}


def _wait_for_task(task_id, timeout=30):
    done = threading.Event()
    for _ in range(int(timeout / 0.05)):
        task = TaskManager().get_task(task_id)
        if task is not None and task.status.value in {"completed", "failed"}:
            return task
        done.wait(0.05)
    raise AssertionError(f"task {task_id} did not finish")


def test_prepare_records_profile_calls_from_the_thread_and_its_executor(_env, monkeypatch):
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(_env / "projects"))
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(_env / "simulations"))

    entities = [
        EntityNode(uuid=f"e{i}", name=f"Entity {i}", labels=["Entity", "Person"],
                   summary="", attributes={})
        for i in range(3)
    ]

    class Reader:
        def filter_defined_entities(self, **_kwargs):
            return FilteredEntities(entities=list(entities), entity_types={"Person"},
                                    total_count=3, filtered_count=3)

    monkeypatch.setattr(simulation_api, "ZepEntityReader", Reader)
    monkeypatch.setattr(simulation_manager_module, "ZepEntityReader", Reader)

    project = ProjectManager.create_project("usage test")
    project.simulation_requirement = "How do cafes react to a new tax?"
    ProjectManager.save_project(project)
    state = SimulationManager().create_simulation(
        project.project_id, "graph-1", enable_twitter=False, enable_reddit=True)

    response = _client().post("/api/simulation/prepare", headers=_headers("run_prep"), json={
        "simulation_id": state.simulation_id, "parallel_profile_count": 3,
    })
    assert response.status_code == 200, response.get_json()
    _wait_for_task(response.get_json()["data"]["task_id"])

    entries = usage.aggregate("run_prep")
    by_model = {entry["model"]: entry for entry in entries}
    # One persona call per entity, made inside executor workers of the prepare thread.
    assert by_model["agent-model"]["purpose"] == "prepare"
    assert by_model["agent-model"]["calls"] >= 3
    assert {entry["purpose"] for entry in entries} == {"prepare"}


def test_report_generation_records_calls_from_its_thread(_env, monkeypatch):
    simulation = SimpleNamespace(simulation_id="sim-1", project_id="proj-1",
                                 graph_id="graph-1", status=None)
    project = SimpleNamespace(project_id="proj-1", graph_id="graph-1",
                              status=ProjectStatus.GRAPH_COMPLETED,
                              simulation_requirement="requirement")
    finished = threading.Event()

    class Agent:
        def __init__(self, **_kwargs):
            pass

        def generate_report(self, *, progress_callback, report_id):
            try:
                LLMClient().chat([{"role": "user", "content": "write"}])
            finally:
                finished.set()
            return SimpleNamespace(report_id=report_id,
                                   status=report_api.ReportStatus.COMPLETED, error=None)

    monkeypatch.setattr(report_api, "SimulationManager",
                        lambda: SimpleNamespace(get_simulation=lambda _id: simulation))
    monkeypatch.setattr(report_api.ProjectManager, "get_project",
                        classmethod(lambda _cls, _id: project))
    monkeypatch.setattr(report_api.SimulationRunner, "get_run_state",
                        classmethod(lambda _cls, _id: SimpleNamespace(
                            runner_status=RunnerStatus.COMPLETED)))
    monkeypatch.setattr(report_api.ZepGraphMemoryManager, "get_updater",
                        classmethod(lambda _cls, _id: None))
    monkeypatch.setattr(report_api.ReportManager, "get_report_by_simulation",
                        classmethod(lambda _cls, _id: None))
    monkeypatch.setattr(report_api.ReportManager, "save_report",
                        classmethod(lambda _cls, _report: None))
    monkeypatch.setattr(report_api, "ReportAgent", Agent)

    response = _client().post("/api/report/generate", headers=_headers("run_rep"),
                              json={"simulation_id": "sim-1"})
    assert response.status_code == 200, response.get_json()
    assert finished.wait(10)
    _wait_for_task(response.get_json()["data"]["task_id"])

    assert [
        {k: e[k] for k in ("purpose", "model", "calls", "input_tokens", "output_tokens")}
        for e in usage.aggregate("run_rep")
    ] == [
        {"purpose": "report", "model": "main-model", "calls": 1,
         "input_tokens": 5, "output_tokens": 3},
    ]


def test_graph_builder_thread_keeps_the_scope(_env):
    builder = object.__new__(graph_builder_module.GraphBuilderService)
    builder.task_manager = TaskManager()
    finished = threading.Event()

    def worker(*_args):
        try:
            LLMClient().chat([{"role": "user", "content": "x"}])
        finally:
            finished.set()

    builder._build_graph_worker = worker
    tokens = usage.set_scope("run_graph", "graph")
    try:
        builder.build_graph_async("text", {}, "g")
    finally:
        usage.reset_scope(tokens)
    assert finished.wait(10)
    assert [(e["purpose"], e["calls"]) for e in usage.aggregate("run_graph")] == [("graph", 1)]
