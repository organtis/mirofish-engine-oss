"""Agent snapshot for questions to agents after the run (Mirai app fork)."""

from flask import Flask

from app.services.agent_snapshot import MAX_POSTS, build_agent_snapshot
from app.services.simulation_activity import Post, posts_from_actions

CONFIGS = [
    {"agent_id": 1, "entity_uuid": "n1", "entity_name": "Northbridge Times", "entity_type": "MediaOutlet",
     "handle": "northbridge_times_462", "tagline": "Regional newspaper", "stance": "opposing"},
    {"agent_id": 0, "entity_uuid": "n2", "entity_name": "Port Authority of Valdoria",
     "entity_type": "GovernmentAgency", "handle": "port_authority_118"},
    # No handle in the config and none in its profile: left out.
    {"agent_id": 2, "entity_uuid": "n3", "entity_name": "Valdoria Ferries"},
]
PROFILES = [
    {"user_id": 1, "username": "northbridge_times_462", "name": "Northbridge Times", "bio": "Regional newspaper.",
     "persona": "Northbridge Times covers the ferry strike.", "age": "30", "gender": "other", "mbti": "ISTJ",
     "country": "Valdoria", "profession": "Newspaper", "interested_topics": "['ports', 'labour']"},
    {"user_id": "0", "username": "port_authority_118", "name": "Port Authority of Valdoria",
     "persona": "Runs the port.", "age": "n/a", "interested_topics": ["shipping"], "tagline": "Runs the port"},
]


def test_each_agent_is_named_by_its_handle_with_its_entity_and_description():
    posts = [
        Post(name="northbridge_times_462", round_num=2, platform="reddit", kind="CREATE_POST", text="Strike day two.", agent_id=1),
        Post(name="port_authority_118", round_num=3, platform="twitter", kind="CREATE_COMMENT", text="Berths open.", agent_id=0),
        # An old log without ids is matched by handle.
        Post(name="northbridge_times_462", round_num=5, platform="twitter", kind="QUOTE_POST", text="Fund it.", agent_id=None),
    ]
    agents = build_agent_snapshot(CONFIGS, PROFILES, posts)
    assert [a["id"] for a in agents] == ["0", "1"], "agent id order; the agent without a handle is left out"
    port, times = agents
    assert times["handle"] == times["name"] == "northbridge_times_462"
    assert (times["entityName"], times["entityType"]) == ("Northbridge Times", "MediaOutlet")
    assert times["description"] == times["role"] == "Regional newspaper", "role mirrors description"
    assert times["stance"] == "opposing"
    assert times["persona"] == "Northbridge Times covers the ferry strike." and times["profession"] == "Newspaper"
    assert "age" not in times and "country" not in times, "placeholder-prone fields are left out"
    assert times["topics"] == ["ports", "labour"]
    assert [p["text"] for p in times["posts"]] == ["Strike day two.", "Fund it."]
    assert port["description"] == "Runs the port", "a tagline only in the profile is used"
    assert port["topics"] == ["shipping"] and [p["text"] for p in port["posts"]] == ["Berths open."]


def test_a_handle_only_in_the_profile_and_a_missing_description():
    configs = [{"agent_id": 3, "entity_uuid": "n", "entity_name": "Lumen Bank"}]
    profiles = [{"user_id": 3, "username": "lumenbank_731", "bio": "A regional bank. It lends."}]
    [agent] = build_agent_snapshot(configs, profiles, [])
    assert agent["handle"] == agent["name"] == "lumenbank_731"
    assert agent["description"] == agent["role"] == "A regional bank.", "the bio's first sentence"


def test_posts_are_capped_to_the_newest():
    posts = [Post(name="x", round_num=i, platform="reddit", kind="CREATE_POST", text=f"p{i}" + "w" * 700, agent_id=1)
             for i in range(MAX_POSTS + 5)]
    times = build_agent_snapshot(CONFIGS[:1], PROFILES, posts)[0]
    assert len(times["posts"]) == MAX_POSTS and times["posts"][0]["round"] == 5
    assert all(len(p["text"]) <= 600 for p in times["posts"])


def test_action_log_posts_carry_the_agent_id():
    posts = posts_from_actions([
        {"action_type": "CREATE_POST", "agent_id": 3, "agent_name": "Ana", "round_num": 1,
         "action_args": {"content": "Hi"}},
        {"action_type": "CREATE_POST", "agent_id": "bad", "agent_name": "Bo", "round_num": 2,
         "action_args": {"content": "Yo"}},
    ])
    assert [(p.name, p.agent_id) for p in posts] == [("Ana", 3), ("Bo", None)]


def test_the_endpoint(monkeypatch):
    from app.api import simulation as sim_api

    class Manager:
        def get_simulation_config(self, simulation_id):
            return {"agent_configs": CONFIGS} if simulation_id == "sim_1" else None

        def _load_simulation_state(self, simulation_id):
            return object() if simulation_id == "sim_1" else None

        def get_profiles(self, simulation_id, platform=None):
            return PROFILES if platform == "twitter" else []

    monkeypatch.setattr(sim_api, "SimulationManager", Manager)
    monkeypatch.setattr(sim_api.SimulationRunner, "get_all_actions", classmethod(lambda _c, _id: [
        {"action_type": "CREATE_POST", "agent_id": 1, "agent_name": "northbridge_times_462", "round_num": 4,
         "action_args": {"content": "Cover costs."}},
    ]))
    with Flask(__name__).test_request_context("/api/simulation/sim_1/agents/snapshot"):
        body = sim_api.get_agent_snapshot("sim_1").get_json()
    agents = {a["id"]: a for a in body["data"]["agents"]}
    assert agents["1"]["persona"] == "Northbridge Times covers the ferry strike.", "falls back to the Twitter profiles"
    assert agents["1"]["posts"] == [{"round": 4, "platform": "", "kind": "CREATE_POST", "text": "Cover costs."}]

    with Flask(__name__).test_request_context("/api/simulation/missing/agents/snapshot"):
        assert sim_api.get_agent_snapshot("missing")[1] == 404
    with Flask(__name__).test_request_context("/x"):
        assert sim_api.get_agent_snapshot("../etc")[1] == 400

    class CorruptProfiles(Manager):
        def get_profiles(self, simulation_id, platform=None):
            raise ValueError("Expecting value: line 1 column 1")  # json.JSONDecodeError is a ValueError

    monkeypatch.setattr(sim_api, "SimulationManager", CorruptProfiles)
    with Flask(__name__).test_request_context("/api/simulation/sim_1/agents/snapshot"):
        assert sim_api.get_agent_snapshot("sim_1")[1] == 500, "unreadable is not missing"
    monkeypatch.setattr(sim_api, "SimulationManager", Manager)

    def broken(_c, _id):
        raise RuntimeError("disk")

    monkeypatch.setattr(sim_api.SimulationRunner, "get_all_actions", classmethod(broken))
    with Flask(__name__).test_request_context("/api/simulation/sim_1/agents/snapshot"):
        response, status = sim_api.get_agent_snapshot("sim_1")
    assert status == 500 and "disk" not in response.get_data(as_text=True)


def test_twitter_csv_rows_and_bad_ids():
    configs = [
        {"agent_id": "x", "handle": "broken_100"},
        {"agent_id": "3", "entity_name": "Lumen Bank", "handle": "lumenbank_731"},
        {"agent_id": 1, "entity_name": "Northbridge Times", "handle": "northbridge_times_462"},
    ]
    # The real Twitter CSV has only these columns.
    profiles = [
        {"user_id": "3", "name": "Lumen Bank", "username": "lumenbank_731", "user_char": "A bank. It lends.",
         "description": "A bank.", "profession": "Lumen Bank spokesperson", "interested_topics": "['Lumen Bank', 'pay']"},
        {"user_id": "1", "name": "Northbridge Times", "user_char": "A newspaper.", "description": "News."},
    ]
    agents = build_agent_snapshot(configs, profiles, [])
    assert [a["id"] for a in agents] == ["1", "3"], "a bad id skips that agent only; mixed types sort"
    times, bank = agents
    assert (times["persona"], times["bio"]) == ("A newspaper.", "News.")
    # Agents are their entities now: a profession or topic naming one is kept.
    assert bank["profession"] == "Lumen Bank spokesperson" and bank["topics"] == ["Lumen Bank", "pay"]


def test_a_run_prepared_before_handles_keeps_its_logged_names():
    # Config written by the earlier code: display_name, no handle; the profile's username
    # is upstream-style. The action log of that run names the agent by display name.
    configs = [{"agent_id": 0, "entity_name": "Greta Holloway", "display_name": "Lena, café owner"}]
    profiles = [{"user_id": 0, "username": "lena_cafe_owner_123", "bio": "Runs a café near the port."}]
    posts = [Post(name="Lena, café owner", round_num=1, platform="reddit", kind="CREATE_POST",
                  text="Cover costs.", agent_id=None)]
    [agent] = build_agent_snapshot(configs, profiles, posts)
    assert agent["handle"] == agent["name"] == "Lena, café owner"
    assert [p["text"] for p in agent["posts"]] == ["Cover costs."]
