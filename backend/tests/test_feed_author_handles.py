"""The live feed names every author by handle, never by the real entity (Mirai app fork,
2026-11-27; see MODIFICATIONS.md).

OASIS keeps the entity's real name in the user table's `name` column (its prompt needs
it) and the handle in `user_name`. The action log adds the author of a liked, quoted,
reposted or commented post to each action; an author missing from the config's
agent ids must still be named by handle. All names below are invented.
"""

import importlib
import json
import sqlite3
import sys
from types import SimpleNamespace

import pytest

REAL = "Northbridge Ferry Company"
HANDLE = "northbridgeferry_318"


@pytest.fixture
def sim(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.delitem(sys.modules, "run_parallel_simulation", raising=False)
    return importlib.import_module("run_parallel_simulation")


def _db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE user (user_id INTEGER PRIMARY KEY AUTOINCREMENT, agent_id INTEGER,
            user_name TEXT, name TEXT, bio TEXT);
        CREATE TABLE post (post_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
            original_post_id INTEGER, content TEXT, quote_content TEXT);
        CREATE TABLE comment (comment_id INTEGER PRIMARY KEY AUTOINCREMENT, post_id INTEGER,
            user_id INTEGER, content TEXT);
        CREATE TABLE follow (follow_id INTEGER PRIMARY KEY AUTOINCREMENT, follower_id INTEGER,
            followee_id INTEGER);
        CREATE TABLE trace (user_id INTEGER, created_at TEXT, action TEXT, info TEXT);
        """
    )
    # Agent 0 is in the config; agent 7 (the author) is not.
    conn.execute("INSERT INTO user VALUES (0, 0, 'valdoria_865', 'Valdoria Port Authority', '')")
    conn.execute("INSERT INTO user VALUES (7, 7, ?, ?, '')", (HANDLE, REAL))
    conn.execute("INSERT INTO post VALUES (1, 7, NULL, 'Ferries run late today.', NULL)")
    conn.execute("INSERT INTO post VALUES (2, 0, 1, '', NULL)")  # repost of 1
    conn.execute("INSERT INTO post VALUES (3, 0, NULL, '', 'Not again.')")  # quote of 1
    conn.execute("INSERT INTO comment VALUES (1, 1, 7, 'We are on it.')")
    conn.execute("INSERT INTO follow VALUES (1, 0, 7)")
    traces = [
        ("like_post", {"post_id": 1}),
        ("repost", {"new_post_id": 2}),
        ("quote_post", {"quoted_id": 1, "new_post_id": 3}),
        ("create_comment", {"post_id": 1, "content": "Again?"}),
        ("like_comment", {"comment_id": 1}),
        ("follow", {"follow_id": 1}),
    ]
    for action, info in traces:
        conn.execute("INSERT INTO trace VALUES (0, '0', ?, ?)", (action, json.dumps(info)))
    conn.commit()
    conn.close()


def test_authors_missing_from_the_config_are_named_by_handle(sim, tmp_path):
    db = tmp_path / "twitter_simulation.db"
    _db(db)
    actions, _ = sim.fetch_new_actions_from_db(str(db), 0, {0: "valdoria_865"})
    assert len(actions) == 6
    dumped = json.dumps(actions)
    assert REAL not in dumped, "the real entity's name leaked into the action log"
    assert "Valdoria Port Authority" not in dumped
    by_type = {a["action_type"]: a["action_args"] for a in actions}
    assert by_type["LIKE_POST"]["post_author_name"] == HANDLE
    assert by_type["REPOST"]["original_author_name"] == HANDLE
    assert by_type["QUOTE_POST"]["original_author_name"] == HANDLE
    assert by_type["CREATE_COMMENT"]["post_author_name"] == HANDLE
    assert by_type["LIKE_COMMENT"]["comment_author_name"] == HANDLE
    assert by_type["FOLLOW"]["target_user_name"] == HANDLE
    assert all(a["agent_name"] == "valdoria_865" for a in actions)


def test_an_author_without_a_handle_is_left_unnamed_not_named_by_entity(sim, tmp_path):
    db = tmp_path / "twitter_simulation.db"
    _db(db)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE user SET user_name = NULL WHERE user_id = 7")
    conn.commit()
    conn.close()
    actions, _ = sim.fetch_new_actions_from_db(str(db), 0, {0: "valdoria_865"})
    assert REAL not in json.dumps(actions)


def test_config_names_still_win_over_the_database(sim, tmp_path):
    db = tmp_path / "twitter_simulation.db"
    _db(db)
    # A config written before handles: its display name is what that run's log used.
    actions, _ = sim.fetch_new_actions_from_db(str(db), 0, {0: "valdoria_865", 7: "Ferry desk"})
    by_type = {a["action_type"]: a["action_args"] for a in actions}
    assert by_type["LIKE_POST"]["post_author_name"] == "Ferry desk"
    assert by_type["FOLLOW"]["target_user_name"] == "Ferry desk"


def test_agents_missing_from_the_config_go_by_their_oasis_handle(sim):
    def agent(name, user_name):
        a = SimpleNamespace(user_info=SimpleNamespace(name=name, user_name=user_name))
        a.name = name  # whatever an agent object carries, its real name is never used
        return a

    graph = SimpleNamespace(get_agents=lambda: [
        (0, agent("Valdoria Port Authority", "valdoria_865")),
        (7, agent(REAL, HANDLE)),
        (8, agent(REAL, None)),
    ])
    names = sim.add_missing_agent_names({0: "from-config"}, graph)
    assert names == {0: "from-config", 7: HANDLE, 8: "Agent_8"}

