"""
gunicorn settings for the engine (Mirai app fork, 2026-11-16).

ONE worker process, several threads. The engine keeps task progress in an in-memory
singleton (models/task.py) and supervises simulation subprocesses from the process that
started them, so multiple worker processes would each see a different set of tasks.
For the same reason run one engine container: a status poll must reach the process that
started the task. Scale vertically until task state is persisted.
"""

import os

bind = f"0.0.0.0:{os.environ.get('FLASK_PORT', '5001')}"
workers = 1
# Mirai app fork, 2026-12-07: gthread, stamping each request when it is queued so the
# ontology deadline counts time spent waiting for a free thread (app/gunicorn_worker.py).
worker_class = "app.gunicorn_worker.QueueTimedThreadWorker"
threads = int(os.environ.get("ENGINE_THREADS", "8"))
# Ontology generation and report chat calls can take minutes.
timeout = int(os.environ.get("ENGINE_REQUEST_TIMEOUT", "600"))
graceful_timeout = 30
accesslog = "-"
errorlog = "-"


def on_starting(server):
    """Fail the master before any worker starts, so a misconfigured container exits
    instead of restarting workers forever."""
    from app.config import Config

    errors = Config.validate()
    if errors:
        raise SystemExit("engine config invalid: " + "; ".join(errors))
