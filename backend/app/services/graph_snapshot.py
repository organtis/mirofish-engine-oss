"""
The run's knowledge graph for the caller (Mirai app fork).

Entities and relationships with their provenance, given by ids, never read from text:

- a relationship's sources are the research sources of the Zep episodes it came from
  (episode uuid -> source number, recorded when the graph was built);
- an entity's sources are those of its relationships;
- an entity's agent is the simulated agent built from it (simulation config,
  entity_uuid -> agent id, handle and one-line description).

Agent activity is not written to the graph (graph memory updates are off), so every
relationship here comes from the research; "simulated" relationships are left to the
caller's contract for when that changes.

Mirai app fork, 2026-11-25: entities and relationships carry `createdAt`, when they
entered the graph (Zep `created_at` as ISO 8601 UTC, or null), so a caller can show a graph
that is still growing in the order it grew. The snapshot can be read while the graph build
runs; until it finishes no episode has a source number, so every relationship then has
empty `sourceNumbers`.

Mirai app fork, 2026-11-27: agents are the entities, named by handles
(agent_identity.py). An entity's `agent` is {id, name, handle, description}: `name` is the
handle (kept for callers that read it), `description` the agent's one-line tagline.
A config written before handles shows its display name with no handle.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

GENERIC_LABELS = {"Entity", "Node"}
MAX_ATTRIBUTES = 8
MAX_ATTRIBUTE_CHARS = 200


def _type(labels: List[str]) -> Optional[str]:
    specific = [label for label in labels or [] if label not in GENERIC_LABELS]
    return specific[0] if specific else None


def _attributes(raw: Dict[str, Any]) -> List[Dict[str, str]]:
    """Plain-text attributes ("Starts: Next year"); names and ids are left out."""
    out = []
    for key, value in (raw or {}).items():
        if key.lower() in {"name", "uuid", "labels", "summary", "created_at"}:
            continue
        if isinstance(value, (str, int, float)) and str(value).strip():
            out.append({"key": str(key), "value": str(value).strip()[:MAX_ATTRIBUTE_CHARS]})
        if len(out) >= MAX_ATTRIBUTES:
            break
    return out


def _iso_utc(value: Any) -> Optional[str]:
    """Zep's created_at (a string or a datetime) as "2026-11-25T10:00:00.123456Z", or None."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_snapshot(
    graph_data: Dict[str, Any],
    episode_sources: Dict[str, int],
    agent_configs: List[Dict[str, Any]],
    max_nodes: Optional[int] = None,
    edges_truncated: bool = False,
) -> Dict[str, Any]:
    agents = {}
    for agent in agent_configs or []:
        uuid = agent.get("entity_uuid")
        handle = str(agent.get("handle") or "").strip()
        name = handle or str(agent.get("display_name") or "").strip()
        if uuid and agent.get("agent_id") is not None and name:
            agents[uuid] = {
                "id": str(agent["agent_id"]),
                "name": name,
                "handle": handle or None,
                "description": str(agent.get("tagline") or "").strip() or None,
            }

    all_nodes = graph_data.get("nodes", [])
    if max_nodes is not None and len(all_nodes) > max_nodes:
        # Keep entities with an agent first, then the most connected, so a cap never
        # drops the agents the caller shows.
        degree: Dict[str, int] = {}
        for edge in graph_data.get("edges", []):
            for end in (edge.get("source_node_uuid"), edge.get("target_node_uuid")):
                degree[end] = degree.get(end, 0) + 1
        ranked = sorted(all_nodes, key=lambda n: (n["uuid"] not in agents, -degree.get(n["uuid"], 0)))
        keep = {n["uuid"] for n in ranked[:max_nodes]}
        all_nodes = [n for n in all_nodes if n["uuid"] in keep]
    graph_data = {**graph_data, "nodes": all_nodes}

    node_ids = {node["uuid"] for node in graph_data.get("nodes", [])}
    skipped_edges = 0
    edges = []
    node_sources: Dict[str, set] = {uuid: set() for uuid in node_ids}
    for edge in graph_data.get("edges", []):
        source, target = edge.get("source_node_uuid"), edge.get("target_node_uuid")
        if source not in node_ids or target not in node_ids:
            skipped_edges += 1
            continue
        numbers = sorted({
            episode_sources[e] for e in (edge.get("episodes") or []) if e in episode_sources
        })
        node_sources[source].update(numbers)
        node_sources[target].update(numbers)
        edges.append({
            "id": edge["uuid"],
            "from": source,
            "to": target,
            "label": edge.get("name") or "",
            "fact": edge.get("fact") or "",
            "validAt": edge.get("valid_at"),
            "invalidAt": edge.get("invalid_at"),
            "sourceNumbers": numbers,
            "createdAt": _iso_utc(edge.get("created_at")),
        })

    nodes = []
    for node in graph_data.get("nodes", []):
        nodes.append({
            "id": node["uuid"],
            "name": node.get("name") or "",
            "type": _type(node.get("labels") or []),
            "summary": node.get("summary") or "",
            "attributes": _attributes(node.get("attributes") or {}),
            "sourceNumbers": sorted(node_sources.get(node["uuid"], set())),
            "agent": agents.get(node["uuid"]),
            "createdAt": _iso_utc(node.get("created_at")),
        })
    return {
        "nodes": nodes,
        "edges": edges,
        # Relationships the caller will not see: ends outside the kept entities, and whether
        # the engine stopped reading edges at its limit.
        "skippedEdges": skipped_edges,
        "edgesTruncated": edges_truncated,
    }
