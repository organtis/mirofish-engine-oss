"""Mode-fixed rounds and the agent model. Added 2026-11-16 (Mirai app fork); see MODIFICATIONS.md."""

import importlib
import json

import pytest

from app import create_app
from app.api import simulation as simulation_api
from app.config import Config
from app.services import simulation_manager as simulation_manager_module
from app.services.simulation_config_generator import SimulationParameters, TimeSimulationConfig
from app.services.simulation_manager import SimulationManager, SimulationState, SimulationStatus
from app.services.zep_entity_reader import EntityNode, FilteredEntities


@pytest.mark.parametrize(
    "data, error",
    [
        ({}, None),
        ({"simulated_hours": 72}, "both be integers"),
        ({"simulated_hours": True, "minutes_per_round": 60}, "both be integers"),
        ({"simulated_hours": "72", "minutes_per_round": 60}, "both be integers"),
        ({"simulated_hours": 0, "minutes_per_round": 60}, "simulated_hours"),
        ({"simulated_hours": 72, "minutes_per_round": 5}, "minutes_per_round"),
        ({"simulated_hours": 2000, "minutes_per_round": 10}, "rounds"),
        ({"simulated_hours": 504, "minutes_per_round": 60}, "rounds"),
        ({"simulated_hours": 1, "minutes_per_round": 120}, "rounds"),
    ],
)
def test_fixed_time_validation(data, error):
    fixed, message = simulation_api._parse_fixed_time(data)
    assert fixed is None
    if error is None:
        assert message is None
    else:
        assert error in message


def test_fixed_time_accepts_the_modes():
    for hours, minutes in [(72, 180), (168, 180), (504, 300)]:
        assert simulation_api._parse_fixed_time(
            {"simulated_hours": hours, "minutes_per_round": minutes}
        ) == ((hours, minutes), None)


def _prepare_with_llm_proposing(tmp_path, monkeypatch, hours, minutes, fixed_time):
    """Runs prepare_simulation with fake Zep, profiles and an LLM config that proposes
    `hours`/`minutes`; returns the saved config."""

    class Reader:
        def filter_defined_entities(self, **kwargs):
            entity = EntityNode(uuid="e1", name="City council", labels=["Org"], summary="", attributes={})
            return FilteredEntities(entities=[entity], entity_types={"Org"}, total_count=1, filtered_count=1)

    class Profiles:
        def __init__(self, **kwargs):
            pass

        def generate_profiles_from_entities(self, **kwargs):
            return [object()]

        def save_profiles(self, **kwargs):
            pass

    class ConfigGenerator:
        def generate_config(self, **kwargs):
            return SimulationParameters(
                simulation_id=kwargs["simulation_id"],
                project_id=kwargs["project_id"],
                graph_id=kwargs["graph_id"],
                simulation_requirement="requirement",
                time_config=TimeSimulationConfig(total_simulation_hours=hours, minutes_per_round=minutes),
            )

    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(simulation_manager_module, "ZepEntityReader", Reader)
    monkeypatch.setattr(simulation_manager_module, "OasisProfileGenerator", Profiles)
    monkeypatch.setattr(simulation_manager_module, "SimulationConfigGenerator", ConfigGenerator)

    manager = SimulationManager()
    state = SimulationState(
        simulation_id="sim_1", project_id="project", graph_id="graph", status=SimulationStatus.CREATED
    )
    manager._save_simulation_state(state)
    manager.prepare_simulation(
        simulation_id="sim_1",
        simulation_requirement="requirement",
        document_text="document",
        fixed_time=fixed_time,
    )
    return manager.get_simulation_config("sim_1")


def test_the_llm_cannot_raise_the_modes_rounds(tmp_path, monkeypatch):
    config = _prepare_with_llm_proposing(tmp_path, monkeypatch, 500, 30, fixed_time=(72, 360))
    assert config["time_config"]["total_simulation_hours"] == 72
    assert config["time_config"]["minutes_per_round"] == 360


def test_without_a_fixed_time_upstream_behaviour_is_kept(tmp_path, monkeypatch):
    config = _prepare_with_llm_proposing(tmp_path, monkeypatch, 48, 60, fixed_time=None)
    assert config["time_config"]["total_simulation_hours"] == 48
    assert config["time_config"]["minutes_per_round"] == 60


def test_an_already_prepared_simulation_gets_the_fixed_time(tmp_path, monkeypatch):
    _prepare_with_llm_proposing(tmp_path, monkeypatch, 500, 30, fixed_time=None)
    manager = SimulationManager()
    manager.apply_fixed_time("sim_1", (168, 360))
    config = manager.get_simulation_config("sim_1")
    assert (config["time_config"]["total_simulation_hours"], config["time_config"]["minutes_per_round"]) == (168, 360)
    # Untouched keys survive.
    assert "agents_per_hour_min" in config["time_config"]


def test_prepare_rejects_a_bad_fixed_time_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    app = create_app()
    app.config.update(TESTING=True)
    manager = SimulationManager()
    manager._save_simulation_state(
        SimulationState(simulation_id="sim_1", project_id="p", graph_id="g", status=SimulationStatus.CREATED)
    )
    response = app.test_client().post(
        "/api/simulation/prepare",
        json={"simulation_id": "sim_1", "simulated_hours": 72},
    )
    assert response.status_code == 400
    assert "integers" in response.json["error"]


def test_agent_model_defaults_to_the_main_model_and_can_be_split(tmp_path):
    """Read in a fresh interpreter, so reloading app.config cannot leak into other tests."""
    import os
    import subprocess
    import sys

    def agent_model(extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        env.update({"LLM_MODEL_NAME": "main-model", **extra})
        # cwd without a .env file, so override=True loading cannot change the result
        out = subprocess.run(
            [sys.executable, "-c", "from app.config import Config; print(Config.LLM_AGENT_MODEL_NAME)"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": os.getcwd()},
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip().splitlines()[-1]

    assert agent_model({}) == "main-model"
    assert agent_model({"LLM_AGENT_MODEL_NAME": "agent-model"}) == "agent-model"


def test_profiles_use_the_agent_model(monkeypatch):
    from app.services import oasis_profile_generator as module

    monkeypatch.setattr(Config, "LLM_AGENT_MODEL_NAME", "agent-model")
    monkeypatch.setattr(Config, "LLM_MODEL_NAME", "main-model")
    monkeypatch.setattr(Config, "LLM_API_KEY", "k")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    generator = module.OasisProfileGenerator()
    assert generator.model_name == "agent-model"


def _import_script(monkeypatch, name):
    import sys

    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


@pytest.mark.parametrize("boost", [False, True])
def test_parallel_runner_agent_turns_use_the_agent_model(monkeypatch, boost):
    module = _import_script(monkeypatch, "run_parallel_simulation")
    created = []
    monkeypatch.setattr(module.ModelFactory, "create", staticmethod(lambda **kw: created.append(kw)))
    for key, value in {
        "LLM_MODEL_NAME": "main-model",
        "LLM_AGENT_MODEL_NAME": "agent-model",
        "LLM_API_KEY": "k",
        "LLM_BOOST_API_KEY": "boost-key",
        "OPENAI_API_KEY": "x",
        "OPENAI_API_BASE_URL": "x",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_BOOST_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_BOOST_MODEL_NAME", raising=False)
    module.create_model({}, use_boost=boost)
    assert created[0]["model_type"] == "agent-model"


@pytest.mark.parametrize(
    "name, runner", [("run_twitter_simulation", "TwitterSimulationRunner"), ("run_reddit_simulation", "RedditSimulationRunner")]
)
def test_single_platform_runners_use_the_agent_model(monkeypatch, name, runner):
    module = _import_script(monkeypatch, name)
    created = []
    monkeypatch.setattr(module.ModelFactory, "create", staticmethod(lambda **kw: created.append(kw)))
    for key, value in {
        "LLM_MODEL_NAME": "main-model",
        "LLM_AGENT_MODEL_NAME": "agent-model",
        "LLM_API_KEY": "k",
        "OPENAI_API_KEY": "x",
        "OPENAI_API_BASE_URL": "x",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    instance = object.__new__(getattr(module, runner))
    instance.config = {}
    instance._create_model()
    assert created[0]["model_type"] == "agent-model"


def test_an_unfixed_llm_time_proposal_is_bounded():
    from app.services.simulation_config_generator import MAX_LLM_ROUNDS, SimulationConfigGenerator

    generator = object.__new__(SimulationConfigGenerator)
    parsed = generator._parse_time_config(
        {"total_simulation_hours": 720, "minutes_per_round": 30}, num_entities=10
    )
    assert parsed.total_simulation_hours * 60 // parsed.minutes_per_round <= MAX_LLM_ROUNDS
    parsed = generator._parse_time_config(
        {"total_simulation_hours": 12, "minutes_per_round": 1440}, num_entities=10
    )
    assert parsed.total_simulation_hours * 60 // parsed.minutes_per_round == 1
    parsed = generator._parse_time_config({"total_simulation_hours": "lots"}, num_entities=10)
    assert (parsed.total_simulation_hours, parsed.minutes_per_round) == (72, 60)


def test_fixed_time_rewrite_leaves_no_temp_files_and_survives_concurrency(tmp_path, monkeypatch):
    import os
    import threading

    _prepare_with_llm_proposing(tmp_path, monkeypatch, 500, 30, fixed_time=None)
    manager = SimulationManager()
    pairs = [(72, 180), (168, 180), (504, 300)] * 5
    threads = [threading.Thread(target=manager.apply_fixed_time, args=("sim_1", p)) for p in pairs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    config = manager.get_simulation_config("sim_1")  # valid JSON
    assert (config["time_config"]["total_simulation_hours"], config["time_config"]["minutes_per_round"]) in pairs
    assert [f for f in os.listdir(tmp_path / "sim_1") if f.startswith(".config-")] == []


def _prepare_route(tmp_path, monkeypatch, *, prepared, runner_status=None, body):
    """Calls /api/simulation/prepare with fakes; returns (response, prepare kwargs, applied)."""
    import threading

    from app.models.project import ProjectManager
    from app.services.simulation_runner import RunnerStatus

    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    manager = SimulationManager()
    manager._save_simulation_state(
        SimulationState(
            simulation_id="sim_1", project_id="p", graph_id="g", status=SimulationStatus.READY,
            config_generated=True,
        )
    )
    calls, applied = [], []
    monkeypatch.setattr(
        simulation_api, "_check_simulation_prepared", lambda _id: (prepared, {"status": "ready"})
    )
    monkeypatch.setattr(
        SimulationManager, "apply_fixed_time", lambda self, sim_id, fixed: applied.append(fixed)
    )
    monkeypatch.setattr(
        SimulationManager,
        "prepare_simulation",
        lambda self, **kw: calls.append(kw) or self.get_simulation("sim_1"),
    )
    monkeypatch.setattr(
        simulation_api.SimulationRunner,
        "get_run_state",
        classmethod(
            lambda cls, _id: None
            if runner_status is None
            else type("S", (), {"runner_status": getattr(RunnerStatus, runner_status)})()
        ),
    )
    monkeypatch.setattr(
        ProjectManager,
        "get_project",
        classmethod(lambda cls, _id: type("P", (), {"simulation_requirement": "req"})()),
    )
    monkeypatch.setattr(ProjectManager, "get_extracted_text", classmethod(lambda cls, _id: "doc"))

    class Reader:
        def filter_defined_entities(self, **kwargs):
            raise RuntimeError("not needed")

    monkeypatch.setattr(simulation_api, "ZepEntityReader", Reader)

    class InlineThread:
        def __init__(self, target, daemon=None, **kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(threading, "Thread", InlineThread)
    app = create_app()
    app.config.update(TESTING=True)
    response = app.test_client().post("/api/simulation/prepare", json={"simulation_id": "sim_1", **body})
    return response, calls, applied, manager


def test_already_prepared_simulation_gets_the_modes_time(tmp_path, monkeypatch):
    response, calls, applied, _ = _prepare_route(
        tmp_path, monkeypatch, prepared=True,
        body={"simulated_hours": 72, "minutes_per_round": 180},
    )
    assert response.status_code == 200, response.json
    assert response.json["data"]["already_prepared"] is True
    assert applied == [(72, 180)]
    assert calls == []


def test_a_running_simulations_time_cannot_change(tmp_path, monkeypatch):
    response, _, applied, _ = _prepare_route(
        tmp_path, monkeypatch, prepared=True, runner_status="RUNNING",
        body={"simulated_hours": 504, "minutes_per_round": 300},
    )
    assert response.status_code == 409
    assert applied == []


def test_forced_regeneration_passes_the_time_and_is_not_prepared_meanwhile(tmp_path, monkeypatch):
    response, calls, _, manager = _prepare_route(
        tmp_path, monkeypatch, prepared=True,
        body={"simulated_hours": 168, "minutes_per_round": 180, "force_regenerate": True},
    )
    assert response.status_code == 200, response.json
    assert calls[0]["fixed_time"] == (168, 180)
    # Read from disk: SimulationManager caches state per instance.
    saved = json.loads((tmp_path / "sim_1" / "state.json").read_text(encoding="utf-8"))
    assert saved["config_generated"] is False
