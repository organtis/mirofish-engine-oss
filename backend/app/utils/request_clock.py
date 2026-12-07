"""When the server took the current request in (Mirai app fork, 2026-12-07).

gunicorn's gthread worker hands each request to a pool of threads; when every thread is
busy the request waits. A deadline measured from the start of the view leaves that wait
out, so the worker (app/gunicorn_worker.py) stamps each request with `time.monotonic()`
when it queues it, and the view reads the stamp here. Without the worker (the dev server,
the test client) there is no stamp and callers use the view start.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator, Optional

_local = threading.local()


def accepted_at() -> Optional[float]:
    """The `time.monotonic()` value at which the current request was queued, or None."""
    return getattr(_local, "accepted_at", None)


@contextmanager
def accepted(at: Optional[float]) -> Iterator[None]:
    """Set the stamp for requests handled on this thread inside the block."""
    previous = accepted_at()
    _local.accepted_at = at
    try:
        yield
    finally:
        _local.accepted_at = previous
