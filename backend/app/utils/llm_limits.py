"""Time limits for LLM steps a caller waits on (Mirai app fork, 2026-11-29).

The calling service gives up on the ontology request after 660 s. gunicorn's gthread worker
never kills a slow request, and the OpenAI SDK's defaults allow 600 s per call plus 2
retries, so the engine bounds the step itself. Both values are provisional until measured.

The SDK applies a timeout to each phase of a call (connect, write, each read), not to the
call as a whole, so a provider that sends keep-alive bytes while it works could hold a call
past it. Since 2026-12-07 both limits are wall-clock: each call ends within
min(per-call limit, time left) (app/utils/llm_deadline.py), and the request deadline runs
from when the server queued the request (app/utils/request_clock.py).
"""

import math
import os

LLM_TIMEOUT_ENV = "ENGINE_LLM_TIMEOUT_SECONDS"
DEFAULT_LLM_TIMEOUT_SECONDS = 180.0
ONTOLOGY_DEADLINE_ENV = "ENGINE_ONTOLOGY_DEADLINE_SECONDS"
DEFAULT_ONTOLOGY_DEADLINE_SECONDS = 540.0


def _positive(env: str, default: float) -> float:
    try:
        value = float(os.environ.get(env, ""))
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def llm_timeout_seconds() -> float:
    """Per LLM call: ENGINE_LLM_TIMEOUT_SECONDS when a finite positive number, else 180."""
    return _positive(LLM_TIMEOUT_ENV, DEFAULT_LLM_TIMEOUT_SECONDS)


def ontology_deadline_seconds() -> float:
    """Whole ontology request, from its start: ENGINE_ONTOLOGY_DEADLINE_SECONDS, else 540."""
    return _positive(ONTOLOGY_DEADLINE_ENV, DEFAULT_ONTOLOGY_DEADLINE_SECONDS)
