"""
Each simulated agent as needed to answer questions about it after the run (Mirai app
fork).

No simulation process stays alive after a run, and the calling service may delete the
engine's project once it has stored the report. So the caller takes this snapshot with
the report and answers questions from it: the agent's identity, its persona (the text
OASIS used as its character) and its own words in the run.

Mirai app fork, 2026-11-27: agents are the research graph's entities, named by
handles (agent_identity.py). Each entry has `handle` (also in `name`, for callers that
read it), `description` (the one-line tagline; also in `role`), the entity it is modelled
on (`entityName`, `entityType`), and the profile and posts. What the agent said is
simulated: callers credit it to the handle and label it as simulated, never as the real
entity's words.

Age, gender, MBTI and country are left out: the profile files fill missing values with
placeholders (30, "other", "ISTJ", "中国") that cannot be told apart from real ones.
"""

from typing import Any, Dict, Iterable, List, Optional

from .agent_identity import handle_of, tagline
from .simulation_activity import Post

MAX_POSTS = 40
MAX_POST_CHARS = 600
MAX_PROFILE_CHARS = 4000


def _text(value: Any, limit: int = MAX_PROFILE_CHARS) -> Optional[str]:
    text = str(value).strip() if value is not None else ""
    return text[:limit] if text else None


def _int(value: Any) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _topics(value: Any) -> List[str]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, str) and value.strip():
        # The Twitter CSV stores the list as text ("['a', 'b']" or "a, b").
        items = value.strip("[]").replace("'", "").replace('"', "").split(",")
    else:
        items = []
    return [t for t in (str(i).strip() for i in items) if t][:12]


def build_agent_snapshot(
    agent_configs: Iterable[Dict[str, Any]],
    profiles: Iterable[Dict[str, Any]],
    posts: Iterable[Post],
) -> List[Dict[str, Any]]:
    """One entry per agent with a handle, in agent id order. Entries with an unusable id or
    no handle are skipped, never the whole snapshot."""
    agent_configs = list(agent_configs)
    by_user = {}
    for profile in profiles:
        user_id = _int(profile.get("user_id"))
        if user_id is not None:
            by_user[user_id] = profile
    posts = list(posts)
    usable = [(a, _int(a.get("agent_id"))) for a in agent_configs]
    agents = []
    for config, agent_id in sorted((u for u in usable if u[1] is not None), key=lambda u: u[1]):
        profile = by_user.get(agent_id, {})
        handle = handle_of(config, profile)
        if not handle:
            continue
        own = [
            p for p in posts
            if (p.agent_id == agent_id if p.agent_id is not None else p.name == handle)
        ]
        own = own[-MAX_POSTS:]
        # The Twitter CSV keeps the character as user_char and the bio as description.
        persona = _text(profile.get("persona") or profile.get("user_char"))
        bio = _text(profile.get("bio") or profile.get("description"))
        line = config.get("tagline") or profile.get("tagline")
        # The tagline, else the bio's first sentence; none rather than a generic label.
        description = tagline(line, bio, None) if (line or bio) else None
        agents.append({
            "id": str(agent_id),
            "handle": handle,
            "name": handle,
            "description": description,
            "role": description,
            "entityName": _text(config.get("entity_name") or profile.get("name"), 200),
            "entityType": _text(config.get("entity_type"), 80),
            "bio": bio,
            "persona": persona,
            "profession": _text(profile.get("profession"), 120),
            "topics": _topics(profile.get("interested_topics")),
            "stance": _text(config.get("stance"), 40),
            "posts": [
                {
                    "round": p.round_num,
                    "platform": p.platform,
                    "kind": p.kind,
                    "text": p.text[:MAX_POST_CHARS],
                }
                for p in own
            ],
        })
    return agents
