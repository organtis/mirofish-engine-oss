"""Mirai app fork, 2026-11-16 (see MODIFICATIONS.md): cap the agents of a simulation.

One agent is made per graph entity, and each agent costs memory in the simulation
process, so a large graph can make a simulation run out of memory. `cap_entities` keeps at
most `max_agents`, taken round-robin across entity types so the cast keeps its mix
(government, businesses, workers, ...), in the graph's order within each type.
"""

from collections import OrderedDict
from typing import List, Optional, TypeVar

T = TypeVar("T")


def cap_entities(entities: List[T], max_agents: Optional[int], type_of) -> List[T]:
    if not max_agents or max_agents <= 0 or len(entities) <= max_agents:
        return list(entities)
    groups: "OrderedDict[str, List[T]]" = OrderedDict()
    for entity in entities:
        groups.setdefault(type_of(entity) or "", []).append(entity)
    picked: List[T] = []
    index = 0
    while len(picked) < max_agents:
        added = False
        for members in groups.values():
            if index < len(members) and len(picked) < max_agents:
                picked.append(members[index])
                added = True
        if not added:
            break
        index += 1
    # Keep the graph's original order among the picked ones.
    chosen = {id(e) for e in picked}
    return [e for e in entities if id(e) in chosen]
