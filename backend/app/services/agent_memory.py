"""Mirai app fork, 2026-11-20 (see MODIFICATIONS.md): bound each OASIS agent's memory.

camel-oasis 0.2.5 builds every `SocialAgent` (a CAMEL `ChatAgent`) with no message window
or token limit, so each round's feed prompt, tool call and tool result are appended to the
agent's memory and re-sent on every later call. Prompts therefore grow with every round,
and long runs send far more tokens per call than short ones.

`cap_agent_memory` gives every agent of a graph a `TrimmedHistoryMemory`, a CAMEL
`ChatHistoryMemory` (the memory `ChatAgent` builds itself; `SocialAgent` passes it no
window), so a prompt holds the agent's system message (persona and instructions, always
kept, first and unchanged) plus part of its history. The current feed is always the
newest message, so the agent always sees it.

Trimming is chunked, for prompt caching. A provider or proxy that caches prompt prefixes
can only reuse the part of a prompt that is identical to an earlier one, and a cached
prefix is cheaper and faster to read than fresh input. A plain sliding window (CAMEL's `window_size`) drops the oldest message on
every call, so the prefix after the system message changes every time and only the
system message would ever be read from the cache. Here the history is append-only:
each call's prompt is the previous call's prompt plus the new turn, until the history
passes `AGENT_MEMORY_WINDOW` messages. Then it is cut once to about half the window, and
grows append-only again. Every cut starts at an observation (user message), so a tool
result never loses the call it answers (chat APIs reject that). The cut point is kept in
the memory, so it does not move between calls.

`AGENT_MEMORY_WINDOW` (env): the most history messages a prompt holds, the current feed
included. In camel-ai 0.2.78 one agent turn stores four messages (feed, tool call, tool
result, the closing assistant message), two more per extra tool call. Unset or invalid:
DEFAULT_WINDOW (provisional). `0`, `off` or `none`: no limit
(upstream behaviour). The window triggers a cut; it is not a hard ceiling when one turn
alone is longer than the window (then the prompt keeps just that turn's feed onwards).

OASIS interviews (`perform_interview`) read the same memory, so they see the trimmed
history too. The MiroFish runs start with `--no-wait`, which closes the environment
after the last round, so no OASIS interview runs; questions to agents after a run are
answered from the agent snapshot.

The system message itself is built once per agent from its profile (OASIS
`UserInfo.to_*_system_message`: persona and instructions, no time or round), and the
tool list is fixed per platform, so nothing that changes per call precedes the history.
The feed, which carries the platform's current state, is the last message.

Imports only CAMEL and the standard library: the simulation scripts load this file by
path, without importing the `app` package.
"""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional

from camel.memories import ChatHistoryMemory
from camel.memories.records import ContextRecord
from camel.types import OpenAIBackendRole

logger = logging.getLogger("mirofish.agent_memory")

WINDOW_ENV = "AGENT_MEMORY_WINDOW"

# Provisional: with single-call turns a prompt then holds the current feed plus one to
# three earlier turns (5, 9, then 13 history messages; at 17 it is cut back to 5), about
# what agents in a short run see, since they act only a few times per platform.
DEFAULT_WINDOW = 16

_UNLIMITED = ("0", "off", "none")

# The first record CAMEL's window always keeps (the agent's system message).
_HEAD_ROLES = (OpenAIBackendRole.SYSTEM, OpenAIBackendRole.DEVELOPER)


def agent_memory_window() -> Optional[int]:
    """Messages to keep per agent, or None for no window (upstream behaviour)."""
    raw = os.environ.get(WINDOW_ENV, "").strip().lower()
    if not raw:
        return DEFAULT_WINDOW
    if raw in _UNLIMITED:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 1:
        logger.warning(f"{WINDOW_ENV} is not a whole number of messages; using {DEFAULT_WINDOW}")
        return DEFAULT_WINDOW
    return value


class TrimmedHistoryMemory(ChatHistoryMemory):
    """CAMEL's chat history, append-only between cuts to about half the window."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._history_start = 0  # index of the first kept record after the head

    def clear(self) -> None:
        super().clear()
        self._history_start = 0

    def clean_tool_calls(self) -> None:
        # Removing records shifts their indices; start the kept history again.
        super().clean_tool_calls()
        self._history_start = 0

    def retrieve(self) -> List[ContextRecord]:
        records = self._chat_history_block.retrieve(None)
        head: List[ContextRecord] = []
        if records and records[0].memory_record.role_at_backend in _HEAD_ROLES:
            head, records = records[:1], records[1:]
        window = self._window_size
        if window is None:
            return head + records
        if self._history_start > len(records):  # the memory was cleared
            self._history_start = 0
        if len(records) - self._history_start > window:
            keep = max(1, window // 2)
            cut = len(records) - keep
            while cut < len(records) and not _is_observation(records[cut]):
                cut += 1
            if cut == len(records):
                # No observation in the kept half (a turn with many tool calls): start at
                # the newest one instead.
                cut = max(
                    (i for i, r in enumerate(records) if _is_observation(r)),
                    default=len(records) - 1,
                )
            self._history_start = cut
        return head + records[self._history_start:]


def _is_observation(record: ContextRecord) -> bool:
    return record.memory_record.role_at_backend == OpenAIBackendRole.USER


def cap_agent_memory(agent_graph: Any, window: Optional[int]) -> int:
    """Give every agent of an OASIS agent graph a trimmed history. Call before the first
    round: the agents' memories are replaced (empty but for their system message).
    Returns the number of agents changed (0 when window is None)."""
    if window is None:
        return 0
    changed = 0
    for _, agent in agent_graph.get_agents():
        # The memory setter re-adds the agent's system message (ChatAgent.init_messages).
        agent.memory = TrimmedHistoryMemory(
            agent.memory.get_context_creator(),
            window_size=window,
            agent_id=agent.agent_id,
        )
        changed += 1
    return changed
