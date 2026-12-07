"""gunicorn's gthread worker, stamping each request when it is queued (Mirai app fork,
2026-12-07).

A request waits in the worker's thread pool while every thread is busy. The stamp lets a
request deadline count that wait (app/utils/request_clock.py). A keep-alive connection is
queued again for each request, so each request gets its own stamp.
"""

import time

from gunicorn.workers.gthread import ThreadWorker

from .utils import request_clock


class QueueTimedThreadWorker(ThreadWorker):
    def enqueue_req(self, conn):
        conn.mirofish_queued_at = time.monotonic()
        super().enqueue_req(conn)

    def handle(self, conn):
        with request_clock.accepted(getattr(conn, "mirofish_queued_at", None)):
            return super().handle(conn)
