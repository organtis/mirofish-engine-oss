"""Graph snapshot with provenance by id (Mirai app fork)."""

from app.services.graph_snapshot import build_snapshot

GRAPH = {
    "nodes": [
        {"uuid": "n1", "name": "Small Business Owners", "labels": ["Entity", "Group"],
         "summary": "Shops with fewer than ten staff.", "attributes": {"name": "x", "size": "under 10 staff", "nested": {"a": 1}}},
        {"uuid": "n2", "name": "Retail Staff", "labels": ["Entity"], "summary": "", "attributes": {}},
        {"uuid": "n3", "name": "Lonely", "labels": ["Person"], "summary": "", "attributes": {}},
    ],
    "edges": [
        {"uuid": "e1", "name": "EMPLOYS", "fact": "Small firms employ a third of retail staff.",
         "source_node_uuid": "n1", "target_node_uuid": "n2", "valid_at": "2025-01-01T00:00:00Z",
         "invalid_at": None, "episodes": ["ep2", "ep1", "ep_unknown"]},
        {"uuid": "e2", "name": "MENTIONS", "fact": "x", "source_node_uuid": "n1",
         "target_node_uuid": "gone", "episodes": ["ep1"]},
    ],
}


def test_relationships_get_their_sources_from_episode_ids():
    snap = build_snapshot(GRAPH, {"ep1": 3, "ep2": 1}, [])
    assert [e["id"] for e in snap["edges"]] == ["e1"], "an edge to a missing node is dropped"
    edge = snap["edges"][0]
    assert edge["sourceNumbers"] == [1, 3]
    assert (edge["from"], edge["to"], edge["label"]) == ("n1", "n2", "EMPLOYS")
    nodes = {n["id"]: n for n in snap["nodes"]}
    assert nodes["n1"]["sourceNumbers"] == [1, 3] and nodes["n2"]["sourceNumbers"] == [1, 3]
    assert nodes["n3"]["sourceNumbers"] == [], "no relationship, no sources"


def test_types_attributes_and_agents():
    # Mirai app fork, 2026-11-27: an entity's agent is shown by its handle, the same
    # identity as in the feed, the agent list and report quotes.
    agents = [{"agent_id": 4, "entity_uuid": "n1", "entity_name": "Small Business Owners",
               "handle": "smallbusinessow_214", "tagline": "Shops with fewer than ten staff"},
              {"agent_id": 5, "entity_uuid": "elsewhere", "handle": "x100"},
              # No handle (a config without one): no agent rather than a guessed name.
              {"agent_id": 6, "entity_uuid": "n2", "entity_name": "Retail Staff"}]
    nodes = {n["id"]: n for n in build_snapshot(GRAPH, {}, agents)["nodes"]}
    assert nodes["n1"]["type"] == "Group" and nodes["n2"]["type"] is None
    assert nodes["n1"]["attributes"] == [{"key": "size", "value": "under 10 staff"}]
    assert nodes["n1"]["agent"] == {"id": "4", "name": "smallbusinessow_214", "handle": "smallbusinessow_214",
                                    "description": "Shops with fewer than ten staff"}
    assert nodes["n2"]["agent"] is None
    # A config written before handles: its display name is still shown.
    old = build_snapshot(GRAPH, {}, [{"agent_id": 1, "entity_uuid": "n3", "display_name": "Ana, cashier"}])
    assert {n["id"]: n for n in old["nodes"]}["n3"]["agent"] == {
        "id": "1", "name": "Ana, cashier", "handle": None, "description": None}


def test_without_a_recorded_map_no_sources_are_guessed():
    snap = build_snapshot(GRAPH, {}, [])
    assert snap["edges"][0]["sourceNumbers"] == []
    assert all(n["sourceNumbers"] == [] for n in snap["nodes"])


def test_the_endpoint_joins_graph_episode_map_and_agents(monkeypatch):
    from types import SimpleNamespace

    from flask import Flask

    from app.api import graph as graph_api

    project = SimpleNamespace(graph_id="graph-1")

    class Builder:
        def __init__(self, **_kwargs):
            pass

        def get_graph_data(self, graph_id, max_nodes=None, max_edges=None):
            assert graph_id == "graph-1" and max_nodes == 2000 and max_edges == 2500
            return GRAPH

    class Simulations:
        def get_simulation_config(self, simulation_id):
            if simulation_id == "sim_other":
                return {"project_id": "proj-2", "agent_configs": []}
            return {"project_id": "proj-1",
                    "agent_configs": [{"agent_id": 2, "entity_uuid": "n2", "handle": "retailstaff_318"}]}

    monkeypatch.setattr(graph_api, "GraphBuilderService", Builder)
    monkeypatch.setattr(graph_api, "SimulationManager", Simulations)
    monkeypatch.setattr(graph_api.ProjectManager, "get_project", classmethod(lambda _c, _id: project))
    monkeypatch.setattr(graph_api.ProjectManager, "get_episode_sources", classmethod(lambda _c, _id: {"ep1": 7}))
    with Flask(__name__).test_request_context("/api/graph/snapshot/proj-1?simulation_id=sim_1"):
        body = graph_api.get_graph_snapshot("proj-1").get_json()
    nodes = {n["id"]: n for n in body["data"]["nodes"]}
    assert nodes["n2"]["agent"] == {"id": "2", "name": "retailstaff_318", "handle": "retailstaff_318",
                                    "description": None}
    assert body["data"]["edges"][0]["sourceNumbers"] == [7]

    with Flask(__name__).test_request_context("/api/graph/snapshot/proj-1?simulation_id=sim_other"):
        assert graph_api.get_graph_snapshot("proj-1")[1] == 404, "another project's simulation"
    with Flask(__name__).test_request_context("/api/graph/snapshot/proj-1?simulation_id=../x"):
        assert graph_api.get_graph_snapshot("proj-1")[1] == 400

    monkeypatch.setattr(graph_api.ProjectManager, "get_project", classmethod(lambda _c, _id: None))
    with Flask(__name__).test_request_context("/api/graph/snapshot/missing"):
        response, status = graph_api.get_graph_snapshot("missing")
    assert status == 404


def test_the_node_cap_keeps_agents_and_counts_what_the_app_will_not_see():
    graph = {
        "nodes": [{"uuid": f"n{i}", "name": f"E{i}", "labels": [], "summary": "", "attributes": {}} for i in range(5)],
        "edges": [{"uuid": "e1", "name": "X", "fact": "", "source_node_uuid": "n0", "target_node_uuid": "n1", "episodes": []},
                  {"uuid": "e2", "name": "X", "fact": "", "source_node_uuid": "n0", "target_node_uuid": "n2", "episodes": []}],
    }
    agents = [{"agent_id": 1, "entity_uuid": "n4", "handle": "e4100"}]
    snap = build_snapshot(graph, {}, agents, max_nodes=2, edges_truncated=True)
    kept = {n["id"] for n in snap["nodes"]}
    assert kept == {"n4", "n0"}, "the agent entity, then the most connected"
    assert snap["skippedEdges"] == 2 and snap["edgesTruncated"] is True


def test_entities_and_relationships_carry_when_they_entered_the_graph():
    from datetime import datetime, timedelta, timezone

    graph = {
        "nodes": [
            {"uuid": "n1", "name": "A", "labels": [], "summary": "", "attributes": {},
             "created_at": "2026-11-25T10:00:00.123456Z"},
            # get_graph_data stringifies a datetime: "2026-11-25 12:30:00+02:00".
            {"uuid": "n2", "name": "B", "labels": [], "summary": "", "attributes": {},
             "created_at": str(datetime(2026, 11, 25, 12, 30, tzinfo=timezone(timedelta(hours=2))))},
            {"uuid": "n3", "name": "C", "labels": [], "summary": "", "attributes": {},
             "created_at": "2026-11-25T10:00:00"},
            {"uuid": "n4", "name": "D", "labels": [], "summary": "", "attributes": {},
             "created_at": "not a date"},
            {"uuid": "n5", "name": "E", "labels": [], "summary": "", "attributes": {}},
        ],
        "edges": [
            {"uuid": "e1", "name": "X", "fact": "", "source_node_uuid": "n1", "target_node_uuid": "n2",
             "episodes": ["ep1"], "created_at": "2026-11-25T10:05:00Z"},
            {"uuid": "e2", "name": "X", "fact": "", "source_node_uuid": "n1", "target_node_uuid": "n3",
             "episodes": [], "created_at": None},
        ],
    }
    snap = build_snapshot(graph, {}, [])
    created = {n["id"]: n["createdAt"] for n in snap["nodes"]}
    assert created == {
        "n1": "2026-11-25T10:00:00.123456Z",
        "n2": "2026-11-25T10:30:00Z",
        "n3": "2026-11-25T10:00:00Z",  # no zone: Zep times are UTC
        "n4": None,
        "n5": None,
    }
    edges = {e["id"]: e for e in snap["edges"]}
    assert edges["e1"]["createdAt"] == "2026-11-25T10:05:00Z"
    assert edges["e2"]["createdAt"] is None
    # While the build runs there is no episode map yet: relationships have no sources.
    assert edges["e1"]["sourceNumbers"] == [] and edges["e2"]["sourceNumbers"] == []


def test_existing_fields_are_unchanged_by_created_at():
    snap = build_snapshot(GRAPH, {"ep1": 3, "ep2": 1}, [])
    assert set(snap["nodes"][0]) == {
        "id", "name", "type", "summary", "attributes", "sourceNumbers", "agent", "createdAt"}
    assert set(snap["edges"][0]) == {
        "id", "from", "to", "label", "fact", "validAt", "invalidAt", "sourceNumbers", "createdAt"}
    assert snap["nodes"][0]["createdAt"] is None, "no created_at in the input"
