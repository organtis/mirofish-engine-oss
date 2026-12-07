"""
Write guard for simulation preparations (Mirai app fork, 2026-11-24; see
MODIFICATIONS.md).

A newer /prepare can replace a running preparation. The replaced one's thread cannot be
stopped from outside, so it checks, before each write, that it is still the current
preparation. The check and the write run under the simulation's write lock, which the
replacing request also takes while it swaps in the new task, so a write that passed its
check finishes before the swap and none starts after it.
"""

import threading
from contextlib import contextmanager
from typing import Callable, Iterator


class PreparationSuperseded(Exception):
    """This preparation was replaced by a newer one."""


class PreparationGuard:
    def __init__(self, is_current: Callable[[], bool], lock: threading.Lock):
        self._is_current = is_current
        self._lock = lock

    def is_current(self) -> bool:
        """Lock-free check, to stop early; writes use write()."""
        return self._is_current()

    @contextmanager
    def write(self) -> Iterator[None]:
        """Hold the write lock for one write; raise if this preparation was replaced."""
        with self._lock:
            if not self._is_current():
                raise PreparationSuperseded()
            yield
