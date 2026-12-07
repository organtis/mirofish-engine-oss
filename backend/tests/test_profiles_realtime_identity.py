"""Contract: the live profiles endpoint names agents by handle (Mirai app fork).

`name` in the profile files is the real entity's name (OASIS needs it); callers that show
agents read `handle` and `tagline`. All names below are invented.
"""

import csv
import json

from app import create_app
from app.config import Config


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def _sim(tmp_path, monkeypatch, state):
    monkeypatch.setattr(Config, "OASIS_SIMULATION_DATA_DIR", str(tmp_path))
    sim = tmp_path / "sim_live"
    sim.mkdir()
    (sim / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return sim


def test_reddit_rows_carry_handle_and_tagline(tmp_path, monkeypatch):
    sim = _sim(tmp_path, monkeypatch, {"status": "preparing", "entities_count": 2, "enable_reddit": True})
    (sim / "reddit_profiles.json").write_text(json.dumps([
        {"user_id": 0, "username": "northbridge_times_462", "name": "Northbridge Times", "tagline": "Regional paper"},
        {"user_id": 1, "username": "port_authority_118", "name": "Port Authority of Valdoria"},
    ]), encoding="utf-8")
    body = _client().get("/api/simulation/sim_live/profiles/realtime?platform=reddit").get_json()
    rows = body["data"]["profiles"]
    assert [(r["user_id"], r["handle"], r["tagline"]) for r in rows] == [
        (0, "northbridge_times_462", "Regional paper"), (1, "port_authority_118", None)]
    assert rows[0]["name"] == "Northbridge Times"
    assert body["data"]["total_expected"] == 2 and body["data"]["is_generating"] is True


def test_twitter_rows_take_the_tagline_from_the_config(tmp_path, monkeypatch):
    sim = _sim(tmp_path, monkeypatch, {"status": "ready", "entities_count": 1})
    with open(sim / "twitter_profiles.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "name", "username", "user_char", "description"])
        writer.writerow([0, "Northbridge Times", "northbridge_times_462", "A paper.", "A paper."])
    (sim / "simulation_config.json").write_text(json.dumps({"agent_configs": [
        {"agent_id": 0, "handle": "northbridge_times_462", "tagline": "Regional paper"}]}), encoding="utf-8")
    rows = _client().get("/api/simulation/sim_live/profiles/realtime?platform=twitter").get_json()["data"]["profiles"]
    assert (rows[0]["handle"], rows[0]["tagline"]) == ("northbridge_times_462", "Regional paper")


def test_a_failed_preparation_reports_its_error_code(tmp_path, monkeypatch):
    _sim(tmp_path, monkeypatch, {"status": "failed", "error": "x", "error_code": "LLM_QUOTA"})
    data = _client().get("/api/simulation/sim_live/profiles/realtime?platform=reddit").get_json()["data"]
    assert data["error_code"] == "LLM_QUOTA" and data["profiles"] == []
