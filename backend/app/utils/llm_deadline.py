"""Wall-clock limit for one LLM call (Mirai app fork, 2026-12-07).

The OpenAI SDK's timeout applies to each phase of a call and to each read of the reply,
not to the call as a whole, so a provider that keeps sending bytes (keep-alive whitespace,
a slow trickle) can hold a call past it. Two parts close that gap:

- `call_within` runs the call on a helper thread and gives up when its limit passes, so the
  caller gets `openai.APITimeoutError` on time whatever the connection does.
- `DeadlineTransport` ends the reply at the first chunk that arrives after the limit, so an
  abandoned call does not keep its thread and connection busy for as long as the provider
  keeps sending. A connection that goes silent still ends at the SDK's read timeout.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from typing import Any, Callable, Iterator, Optional, TypeVar

import httpx
from openai import DEFAULT_CONNECTION_LIMITS, APITimeoutError

logger = logging.getLogger("mirofish.llm_deadline")

T = TypeVar("T")

# The monotonic time by which the current call must end; None outside `call_within`.
_call_deadline: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "mirofish_llm_call_deadline", default=None
)


def _passed(request: httpx.Request) -> httpx.ReadTimeout:
    # The SDK turns an httpx timeout into APITimeoutError (no retry: max_retries=0).
    return httpx.ReadTimeout("The LLM call passed its time limit", request=request)


class _DeadlineStream(httpx.SyncByteStream):
    def __init__(self, inner: Any, deadline: float, request: httpx.Request):
        self._inner = inner
        self._deadline = deadline
        self._request = request

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._inner:
            if time.monotonic() >= self._deadline:
                raise _passed(self._request)
            yield chunk

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


class DeadlineTransport(httpx.BaseTransport):
    """An HTTP transport that ends a reply once the current call's limit has passed."""

    def __init__(self, inner: Optional[httpx.BaseTransport] = None):
        # The SDK's own connection limits, as its default client uses.
        self._inner = inner or httpx.HTTPTransport(limits=DEFAULT_CONNECTION_LIMITS)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        deadline = _call_deadline.get()
        response = self._inner.handle_request(request)
        if deadline is None:
            return response
        if time.monotonic() >= deadline:
            response.close()
            raise _passed(request)
        response.stream = _DeadlineStream(response.stream, deadline, request)
        return response

    def close(self) -> None:
        self._inner.close()


def call_within(fn: Callable[[], T], seconds: float) -> T:
    """Run fn() with a wall-clock limit of `seconds`.

    fn runs on a helper thread in a copy of the caller's context (usage recording and the
    run id on log lines are context variables). When the limit passes first, raise
    APITimeoutError; the helper is left to end on its own, which DeadlineTransport and the
    SDK's read timeout bound.
    """
    deadline = time.monotonic() + seconds
    done = threading.Event()
    outcome: dict = {}

    def run() -> None:
        _call_deadline.set(deadline)
        try:
            outcome["value"] = fn()
        except BaseException as error:  # handed to the caller below
            outcome["error"] = error
        finally:
            done.set()

    context = contextvars.copy_context()
    helper = threading.Thread(target=context.run, args=(run,), name="llm-call", daemon=True)
    helper.start()
    if not done.wait(max(seconds, 0.0)):
        logger.warning("An LLM call passed its %.0f s limit and was abandoned", seconds)
        raise APITimeoutError(request=httpx.Request("POST", "http://llm.invalid/chat/completions"))
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
