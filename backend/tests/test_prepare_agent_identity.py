"""Preparation: every typed entity read from the graph becomes an agent, a named private
person included, as upstream builds them, and the config names each agent by its handle
(Mirai app fork; until 2026-12-07 private individuals were screened out before
personas). All names below are invented."""

import json
import re
import time
from types import SimpleNamespace

from app.services import oasis_profile_generator as gen_module
from app.services import simulation_manager as simulation_manager_module
from app.services.simulation_config_generator import AgentActivityConfig, SimulationParameters
from app.services.simulation_manager import SimulationManager, SimulationState, SimulationStatus
from app.services.zep_entity_reader import EntityNode, FilteredEntities


def _entity(uuid, name, entity_type):
    return EntityNode(uuid=uuid, name=name, labels=["Entity", entity_type], summary="", attributes={})


ENTITIES = [
    _entity("n0", "Northbridge Times", "MediaOutlet"),
    _entity("n1", "Jana Petrov", "Person"),
    _entity("n2", "Port Authority of Valdoria", "GovernmentAgency"),
]


class _ConfigGenerator:
    seen = {}

    def generate_config(self, **kwargs):
        _ConfigGenerator.seen["config_entities"] = [e.uuid for e in kwargs["entities"]]
        return SimulationParameters(
            simulation_id=kwargs["simulation_id"], project_id=kwargs["project_id"],
            graph_id=kwargs["graph_id"], simulation_requirement="r",
            agent_configs=[AgentActivityConfig(agent_id=i, entity_uuid=e.uuid, entity_name=e.name,
                                               entity_type="x") for i, e in enumerate(kwargs["entities"])],
        )


def _prepare(tmp_path, monkeypatch, entities, profiles_cls, max_agents=None):
    class Reader:
        def filter_defined_entities(self, **kwargs):
            return FilteredEntities(entities=list(entities), entity_types={"MediaOutlet"},
                                    total_count=len(entities), filtered_count=len(entities))

    _ConfigGenerator.seen = {}
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(simulation_manager_module, "ZepEntityReader", Reader)
    monkeypatch.setattr(simulation_manager_module, "OasisProfileGenerator", profiles_cls)
    monkeypatch.setattr(simulation_manager_module, "SimulationConfigGenerator", _ConfigGenerator)
    manager = SimulationManager()
    manager._save_simulation_state(SimulationState(
        simulation_id="sim_1", project_id="p", graph_id="g", status=SimulationStatus.CREATED))
    state = manager.prepare_simulation(simulation_id="sim_1", simulation_requirement="r",
                                       document_text="d", max_agents=max_agents)
    return state, manager.get_simulation_config("sim_1"), _ConfigGenerator.seen


def _fake_profiles(seen):
    class Profiles:
        def __init__(self, **kwargs):
            pass

        def generate_profiles_from_entities(self, entities, **kwargs):
            seen["profile_entities"] = [e.uuid for e in entities]
            return [SimpleNamespace(user_id=i, user_name=f"h{i}x", tagline=f"line {i}")
                    for i, _ in enumerate(entities)]

        def save_profiles(self, **kwargs):
            pass

    return Profiles


def test_every_entity_reaches_personas_and_the_config(tmp_path, monkeypatch):
    seen = {}
    state, config, config_seen = _prepare(tmp_path, monkeypatch, ENTITIES, _fake_profiles(seen))
    assert seen["profile_entities"] == ["n0", "n1", "n2"]
    assert config_seen["config_entities"] == ["n0", "n1", "n2"]
    assert state.entities_count == 3
    agents = config["agent_configs"]
    assert [(a["agent_id"], a["entity_uuid"], a["handle"], a["tagline"]) for a in agents] == [
        (0, "n0", "h0x", "line 0"), (1, "n1", "h1x", "line 1"), (2, "n2", "h2x", "line 2")]
    assert all("display_name" not in a for a in agents)


def test_the_agent_cap_still_applies(tmp_path, monkeypatch):
    seen = {}
    state, _, _ = _prepare(tmp_path, monkeypatch, ENTITIES, _fake_profiles(seen), max_agents=2)
    assert len(seen["profile_entities"]) == 2 and state.entities_count == 2


def test_there_is_no_private_individual_screen():
    assert not hasattr(simulation_manager_module, "screen_entities")
    assert not hasattr(simulation_manager_module, "screen_private_individuals")


PROFILE_REPLY = {
    "bio": "Works in the port's logistics office.",
    "persona": "A logistics clerk who follows the ferry strike closely.",
    "tagline": "Logistics clerk",
    "profession": "Clerk",
    "age": 38,
    "gender": "male",
}


def test_a_named_private_person_becomes_an_agent_with_a_handle_and_no_screening_call(
        tmp_path, monkeypatch):
    """Real profile generator, model faked: the private person is an agent named by the
    handle rule, and every model call of the preparation is a persona call."""
    from app.config import Config

    monkeypatch.setattr(Config, "LLM_API_KEY", "k")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    calls = []

    def fake_completion(client, **kwargs):
        calls.append(kwargs.get("messages"))
        message = SimpleNamespace(content=json.dumps(PROFILE_REPLY))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    monkeypatch.setattr(gen_module, "create_chat_completion", fake_completion)
    entities = [_entity("e1", "James Jackson", "Employee"), _entity("e2", "Northbridge Times", "MediaOutlet")]

    state, config, config_seen = _prepare(tmp_path, monkeypatch, entities, gen_module.OasisProfileGenerator)

    assert state.status == SimulationStatus.READY and state.entities_count == 2
    assert config_seen["config_entities"] == ["e1", "e2"]
    handles = {a["entity_uuid"]: a["handle"] for a in config["agent_configs"]}
    assert re.fullmatch(r"james_jackson_\d{3}", handles["e1"])
    assert re.fullmatch(r"northbridge_times_\d{3}", handles["e2"])
    # One persona call per entity and nothing else: no screening call.
    assert len(calls) == 2
    assert not any("private_individuals" in json.dumps(m) for m in calls)
