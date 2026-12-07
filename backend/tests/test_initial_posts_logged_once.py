"""Each opening post is in the action log once per platform (Mirai app fork, 2026-12-06).

The run loop logged the opening posts as round 0 by hand, but did not move its read
position in the platform database past them. The first round with active agents then read
the same `create_post` trace rows again and logged every opening post a second time,
under that round. With two platforms each opening post was in the run's record four
times, the live feed showed duplicate rows and the report read them as posts that
"reappear unchanged in later rounds". All names below are invented.
"""

import asyncio
import importlib
import json
import sqlite3
import sys
from types import SimpleNamespace

import pytest

OPENING = [
    {"poster_agent_id": 0, "content": "A four-day week starts at the harbour next month."},
    {"poster_agent_id": 1, "content": "Ferry crews ask who covers the Friday sailings."},
]


@pytest.fixture
def sim(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.delitem(sys.modules, "run_parallel_simulation", raising=False)
    return importlib.import_module("run_parallel_simulation")


class _Agent:
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.user_info = SimpleNamespace(name=f"Entity {agent_id}", user_name=f"harbour_{agent_id}")


class _Graph:
    def __init__(self, n):
        self.agents = {i: _Agent(i) for i in range(n)}

    def get_agent(self, agent_id):
        return self.agents[agent_id]

    def get_agents(self):
        return list(self.agents.items())


class _Env:
    """Writes OASIS-like trace rows: a manual post writes its content, an LLM turn one reply."""

    def __init__(self, sim, graph, db_path):
        self.sim = sim
        self.agent_graph = graph
        self.db_path = db_path

    async def reset(self):
        conn = sqlite3.connect(self.db_path)
        conn.executescript(
            """
            CREATE TABLE user (user_id INTEGER PRIMARY KEY, agent_id INTEGER, user_name TEXT,
                name TEXT, bio TEXT);
            CREATE TABLE post (post_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
                original_post_id INTEGER, content TEXT, quote_content TEXT);
            CREATE TABLE comment (comment_id INTEGER PRIMARY KEY AUTOINCREMENT, post_id INTEGER,
                user_id INTEGER, content TEXT);
            CREATE TABLE trace (user_id INTEGER, created_at TEXT, action TEXT, info TEXT);
            """
        )
        for agent_id, agent in self.agent_graph.get_agents():
            conn.execute("INSERT INTO user VALUES (?, ?, ?, ?, '')",
                         (agent_id, agent_id, agent.user_info.user_name, agent.user_info.name))
            conn.execute("INSERT INTO trace VALUES (?, '0', 'sign_up', '{}')", (agent_id,))
        conn.commit()
        conn.close()

    async def step(self, actions):
        conn = sqlite3.connect(self.db_path)
        for agent, action in actions.items():
            for one in action if isinstance(action, list) else [action]:
                if isinstance(one, self.sim.ManualAction):
                    content = one.action_args["content"]
                    cur = conn.execute("INSERT INTO post (user_id, content) VALUES (?, ?)",
                                       (agent.agent_id, content))
                    info = {"content": content, "post_id": cur.lastrowid}
                    conn.execute("INSERT INTO trace VALUES (?, '0', 'create_post', ?)",
                                 (agent.agent_id, json.dumps(info)))
                else:
                    info = {"content": f"Reply from {agent.agent_id}.", "post_id": 1}
                    conn.execute("INSERT INTO trace VALUES (?, '0', 'create_comment', ?)",
                                 (agent.agent_id, json.dumps(info)))
        conn.commit()
        conn.close()


class _Logger:
    def __init__(self):
        self.actions = []

    def log_action(self, **kwargs):
        self.actions.append(kwargs)

    def __getattr__(self, _name):
        return lambda *a, **k: None


def _config():
    return {
        "time_config": {"total_simulation_hours": 3, "minutes_per_round": 60,
                        "agents_per_hour_min": 2, "agents_per_hour_max": 2,
                        "peak_hours": [], "off_peak_hours": []},
        "agent_configs": [{"agent_id": i, "active_hours": list(range(24)), "activity_level": 1.0,
                           "entity_name": f"harbour_{i}"} for i in range(2)],
        "event_config": {"initial_posts": OPENING},
    }


def _run(sim, monkeypatch, tmp_path, platform):
    monkeypatch.setattr(sim, "create_model", lambda *a, **k: None)
    monkeypatch.setattr(sim._agent_memory, "cap_agent_memory", lambda *a, **k: None)
    monkeypatch.setattr(sim, "get_agent_names_from_config", lambda _c: {0: "harbour_0", 1: "harbour_1"})

    async def make_graph(**_kwargs):
        return _Graph(2)

    monkeypatch.setattr(sim, f"generate_{platform}_agent_graph", make_graph)
    monkeypatch.setattr(sim.oasis, "make",
                        lambda agent_graph, database_path, **_k: _Env(sim, agent_graph, database_path))
    profile = "twitter_profiles.csv" if platform == "twitter" else "reddit_profiles.json"
    (tmp_path / profile).write_text("")
    logger = _Logger()
    runner = getattr(sim, f"run_{platform}_simulation")
    asyncio.run(runner(_config(), str(tmp_path), action_logger=logger))
    return logger.actions


@pytest.mark.parametrize("platform", ["twitter", "reddit"])
def test_each_opening_post_is_logged_once(sim, monkeypatch, tmp_path, platform):
    actions = _run(sim, monkeypatch, tmp_path, platform)
    posts = [a for a in actions if a["action_type"] == "CREATE_POST"]
    contents = [a["action_args"]["content"] for a in posts]
    for opening in OPENING:
        assert contents.count(opening["content"]) == 1, contents
    assert all(a["round_num"] == 0 for a in posts), [(a["round_num"], a["action_args"]) for a in posts]
    # The later rounds' own actions are still logged.
    assert any(a["action_type"] == "CREATE_COMMENT" and a["round_num"] >= 1 for a in actions)


@pytest.mark.parametrize("platform", ["twitter", "reddit"])
def test_an_opening_post_is_logged_under_its_handle(sim, monkeypatch, tmp_path, platform):
    actions = _run(sim, monkeypatch, tmp_path, platform)
    names = {a["action_args"]["content"]: a["agent_name"] for a in actions
             if a["action_type"] == "CREATE_POST"}
    assert names == {OPENING[0]["content"]: "harbour_0", OPENING[1]["content"]: "harbour_1"}
