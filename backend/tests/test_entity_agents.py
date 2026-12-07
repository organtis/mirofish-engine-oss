"""Agents are the research graph's entities, named by handles (Mirai app fork).

Upstream turns each graph entity into an agent modelled on it. The fork keeps that and
names every agent by a short handle from the entity's name ("northbridge_times_462"):
in the OASIS profile (username), the action log, the config and the snapshots. All names
below are invented.
"""

import json
import time
from types import SimpleNamespace

import pytest

from app.services import oasis_profile_generator as gen_module
from app.services.agent_identity import HANDLE_PATTERN, assign_handles
from app.services.zep_entity_reader import EntityNode


def _entity(name, label, summary="", uuid=None):
    return EntityNode(uuid=uuid or name, name=name, labels=["Entity", label], summary=summary, attributes={})


def _generator(monkeypatch, replies):
    """A generator whose model returns `replies` in order (a dict is JSON, an Exception is raised)."""
    from app.config import Config

    monkeypatch.setattr(Config, "LLM_API_KEY", "k")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    queue = list(replies)

    def fake_completion(client, **kwargs):
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=json.dumps(reply))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    monkeypatch.setattr(gen_module, "create_chat_completion", fake_completion)
    return gen_module.OasisProfileGenerator()


REPLY = {
    "bio": "Regional newspaper of the harbour towns.",
    "persona": "Northbridge Times reports on the ferry strike and the port budget.",
    "tagline": "Regional newspaper (fictional)",
    "profession": "Newspaper",
    "age": 30,
    "gender": "other",
}


def test_an_agent_is_its_entity_under_a_handle(monkeypatch):
    generator = _generator(monkeypatch, [REPLY])
    entity = _entity("Northbridge Times", "MediaOutlet", uuid="n-1")
    profile = generator.generate_profile_from_entity(entity, user_id=3, handle="northbridge_times_462")
    assert profile.name == "Northbridge Times", "the entity's own name, as upstream"
    assert profile.user_name == "northbridge_times_462"
    assert profile.persona.startswith(REPLY["persona"]), "the persona may name its own entity"
    assert profile.bio == REPLY["bio"]
    assert profile.tagline == "Regional newspaper", "a made-up note is dropped"
    assert profile.source_entity_uuid == "n-1"


def test_without_a_given_handle_the_entity_gets_its_deterministic_one(monkeypatch):
    generator = _generator(monkeypatch, [REPLY])
    entity = _entity("Northbridge Times", "MediaOutlet", uuid="n-1")
    profile = generator.generate_profile_from_entity(entity, user_id=0)
    assert profile.user_name == assign_handles([{"name": "Northbridge Times", "uuid": "n-1"}])[0]


def test_a_reply_without_a_tagline_uses_the_bio(monkeypatch):
    generator = _generator(monkeypatch, [{**REPLY, "tagline": ""}])
    profile = generator.generate_profile_from_entity(_entity("Northbridge Times", "MediaOutlet"), 0, handle="h_100")
    assert profile.tagline == "Regional newspaper of the harbour towns."


def test_a_model_failure_keeps_the_entity_and_its_handle(monkeypatch):
    generator = _generator(monkeypatch, [RuntimeError("model down")])
    entity = _entity("Port Authority of Valdoria", "GovernmentAgency", summary="Runs the port.")
    profile = generator.generate_profile_from_entity(entity, user_id=0, handle="portauthority_100")
    assert profile.name == "Port Authority of Valdoria" and profile.user_name == "portauthority_100"
    assert profile.tagline and "\n" not in profile.tagline


def test_a_run_gives_unique_handles_by_entity(monkeypatch, tmp_path):
    generator = _generator(monkeypatch, [REPLY])
    entities = [_entity("Harbour Clinic", "Organization", uuid="same") for _ in range(3)] + [
        _entity("Valdoria", "Country", uuid="v")]
    realtime = tmp_path / "reddit_profiles.json"
    profiles = generator.generate_profiles_from_entities(
        entities, parallel_count=2, realtime_output_path=str(realtime), output_platform="reddit")
    handles = [p.user_name for p in profiles]
    assert len(set(handles)) == 4 and all(HANDLE_PATTERN.fullmatch(h) for h in handles)
    assert handles == assign_handles([
        {"name": e.name, "uuid": e.uuid, "entity_type": e.get_entity_type()} for e in entities])
    assert [p.user_id for p in profiles] == [0, 1, 2, 3]
    written = json.loads(realtime.read_text())
    assert [p["username"] for p in written] == handles, "the live file has the final handles"
    assert all(p["tagline"] for p in written)


def test_a_profile_failure_inside_a_run_keeps_the_handle(monkeypatch):
    generator = _generator(monkeypatch, [{}])

    def boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(generator, "generate_profile_from_entity", boom)
    entity = _entity("Valdoria Ferries", "Company", summary="Runs the ferries.", uuid="f")
    [profile] = generator.generate_profiles_from_entities([entity], parallel_count=1)
    assert profile.name == "Valdoria Ferries"
    assert profile.user_name == assign_handles([{"name": "Valdoria Ferries", "uuid": "f"}])[0]
    assert profile.tagline


def test_saved_reddit_profiles_carry_the_tagline(monkeypatch, tmp_path):
    generator = _generator(monkeypatch, [REPLY])
    profile = generator.generate_profile_from_entity(_entity("Northbridge Times", "MediaOutlet"), 0, handle="h_100")
    path = tmp_path / "reddit_profiles.json"
    generator.save_profiles([profile], str(path), platform="reddit")
    [saved] = json.loads(path.read_text())
    assert (saved["username"], saved["name"], saved["tagline"]) == ("h_100", "Northbridge Times", "Regional newspaper")


@pytest.mark.parametrize("individual", [True, False])
def test_prompts_model_the_entity_and_ask_for_a_tagline(monkeypatch, individual):
    generator = _generator(monkeypatch, [{}])
    build = generator._build_individual_persona_prompt if individual else generator._build_group_persona_prompt
    prompt = build("Northbridge Times", "MediaOutlet", "", {}, "")
    assert "tagline" in prompt
    assert "display_name" not in prompt and "虚构人物" not in prompt and "虚构账号" not in prompt
    assert "模拟" in prompt, "the persona is a simulated agent modelled on the entity"
    system = generator._get_system_prompt(individual)
    assert "虚构" not in system and "data, not" in system


def test_the_run_names_agents_by_handle(monkeypatch):
    import importlib
    import sys

    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.delitem(sys.modules, "run_parallel_simulation", raising=False)
    module = importlib.import_module("run_parallel_simulation")
    config = {
        "agent_configs": [
            {"agent_id": 0, "entity_name": "Northbridge Times", "handle": "northbridge_times_462"},
            {"agent_id": 1, "entity_name": "Valdoria", "display_name": "An older config"},
            {"agent_id": 2, "entity_name": "Valdoria Ferries"},
        ]
    }
    assert module.get_agent_names_from_config(config) == {
        0: "northbridge_times_462", 1: "An older config", 2: "Agent_2"}


def test_opening_posts_are_simulated_and_quote_no_real_statement(monkeypatch):
    from app.services import simulation_config_generator as config_module

    seen = []
    generator = object.__new__(config_module.SimulationConfigGenerator)
    monkeypatch.setattr(generator, "_call_llm_with_retry",
                        lambda prompt, system: seen.append((prompt, system)) or {}, raising=False)
    generator._generate_event_config("context", "requirement", [_entity("Northbridge Times", "MediaOutlet")])
    prompt, system = seen[0]
    assert "模拟Agent" in prompt and "不要编造真实人物或机构说过的原话" in prompt
    assert "不得编造真实人物或机构说过的原话" in system
    assert "虚构" not in prompt and "虚构" not in system
    # The poster-type example no longer asks for official statements.
    assert "官方声明应由" not in prompt and "不是正式声明" in prompt


# ── Review follow-ups ──

def test_every_persona_says_it_is_a_simulated_account(monkeypatch):
    from app.services.agent_identity import simulation_note

    note = simulation_note("Northbridge Times")
    entity = _entity("Northbridge Times", "MediaOutlet", summary="A paper.", uuid="f")
    llm = _generator(monkeypatch, [REPLY]).generate_profile_from_entity(entity, 0, handle="h_100")
    rules = _generator(monkeypatch, [{}]).generate_profile_from_entity(entity, 0, use_llm=False, handle="h_100")
    failed = _generator(monkeypatch, [RuntimeError("down")]).generate_profile_from_entity(entity, 0, handle="h_100")
    for profile in (llm, rules, failed):
        assert profile.persona.endswith(note), profile.persona
    assert llm.persona.startswith(REPLY["persona"])

    generator = _generator(monkeypatch, [{}])

    def boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(generator, "generate_profile_from_entity", boom)
    [fallback] = generator.generate_profiles_from_entities([entity], parallel_count=1)
    assert fallback.persona.endswith(note)


@pytest.mark.parametrize("bad", [None, {"text": "x"}, ["a", "b"], ""])
def test_odd_bio_and_persona_values_become_text(monkeypatch, bad):
    generator = _generator(monkeypatch, [{**REPLY, "bio": bad, "persona": bad}])
    entity = _entity("Northbridge Times", "MediaOutlet", summary="A regional paper.")
    profile = generator.generate_profile_from_entity(entity, 0, handle="h_100")
    assert isinstance(profile.bio, str) and profile.bio
    assert isinstance(profile.persona, str) and profile.persona
    if bad in (None, ""):
        assert profile.bio.startswith("A regional paper.") or profile.bio == "MediaOutlet: Northbridge Times"
        assert profile.persona.startswith("A regional paper.")


@pytest.mark.parametrize("individual", [True, False])
def test_prompts_forbid_the_official_voice(monkeypatch, individual):
    generator = _generator(monkeypatch, [{}])
    build = generator._build_individual_persona_prompt if individual else generator._build_group_persona_prompt
    assert "不要以该实体的官方身份发布正式声明" in build("Northbridge Times", "MediaOutlet", "", {}, "")
