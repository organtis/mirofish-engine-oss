"""
Production entry point (Mirai app fork, 2026-11-16).

Run with:  gunicorn -c gunicorn.conf.py wsgi:app

Refuses to start without the required configuration (SECRET_KEY, ENGINE_API_TOKEN, LLM
and Zep keys), exactly like run.py.
"""

from app import create_app
from app.config import Config

# gunicorn.conf.py validates in the master before any worker starts. This is a second
# line of defence: raising (not sys.exit) makes gunicorn stop instead of restarting the
# worker in a loop.
_errors = Config.validate()
if _errors:
    raise RuntimeError("engine config invalid: " + "; ".join(_errors))

app = create_app()
