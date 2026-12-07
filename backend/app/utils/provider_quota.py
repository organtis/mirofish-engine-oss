"""Provider quota errors: one machine code for "the LLM or graph provider is out of quota".

Mirai app fork, 2026-11-24. A provider answer that means the account is out of quota,
credit or budget (not a passing rate limit) is classified here, once, so every failed task,
preparation and simulation run can carry a stable code next to its error text:

- ``LLM_QUOTA``: the LLM endpoint (OpenAI-compatible) answered
  - HTTP 402 (Payment Required);
  - ``error.type`` ``budget_exceeded`` (the gateway's own budget);
  - ``error.type`` or ``error.code`` ``insufficient_quota`` (OpenAI-style);
  - on 400/402/429 only, one of ``LLM_QUOTA_SENTENCES`` in ``error.message`` (provider
    spend-limit and low-credit messages, matched whole).
- ``GRAPH_QUOTA``: the graph provider (Zep Cloud) answered 402, or 429 whose body speaks of
  quota, credit, billing or a plan/usage limit.

Plain 429 rate limits, overloaded/5xx answers, timeouts and anything else are NOT quota:
they keep their retries. A quota error is never retried inside the engine: retrying cannot
succeed until someone tops up the account.

Callers read the code with ``quota_code(error)``, which also looks through the exception's
cause chain, so a wrapped provider error is still recognised.

This module imports only the standard library at load time (the simulation subprocess
loads it by file path, like ``usage.py``); the SDKs are imported lazily.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

LLM_QUOTA = "LLM_QUOTA"
GRAPH_QUOTA = "GRAPH_QUOTA"
QUOTA_CODES = frozenset({LLM_QUOTA, GRAPH_QUOTA})

# Only the start of an error body is looked at.
_ERROR_BODY_MAX_CHARS = 16_000

# Provider sentences that mean the account is out of credit or over a spend limit, matched
# inside the error message (a gateway embeds the provider's own error text there):
# - a spend limit the account set (HTTP 400): "You have reached your specified API usage
#   limits" / "... specified workspace API usage limits";
# - the usage tier's monthly spend cap (HTTP 429): "You have reached your API usage limits:
#   your organization has crossed its monthly API usage threshold";
# - low prepaid credit (HTTP 400): "Your credit balance is too low to access the
#   Anthropic API";
# - OpenAI insufficient_quota (HTTP 429): "You exceeded your current quota, please check
#   your plan and billing details".
# The calling service matches the same sentences for its own LLM calls; keep both in step.
LLM_QUOTA_SENTENCES = (
    re.compile(r"You have reached your specified (workspace )?API usage limits"),
    re.compile(
        r"You have reached your API usage limits: your organization has crossed its "
        r"monthly API usage threshold"
    ),
    re.compile(r"Your credit balance is too low to access the Anthropic API"),
    re.compile(r"You exceeded your current quota, please check your plan and billing details"),
)
# Statuses whose message is looked at: spend limits come as 400 or 429.
_LLM_MESSAGE_STATUSES = frozenset({400, 402, 429})


# The subprocess writes this file (JSON {"error_code": ...}) when it stops on a quota error.
QUOTA_MARKER_ENV = "MIROFISH_QUOTA_MARKER"
QUOTA_MARKER_FILE = "provider_quota.json"

_PUBLIC_MESSAGES = {
    LLM_QUOTA: "the LLM provider is out of quota or credit",
    GRAPH_QUOTA: "the graph provider is out of quota or credit",
}


class ProviderQuotaError(RuntimeError):
    """A provider is out of quota. The message is fixed text, never the provider's body."""

    def __init__(self, code: str):
        super().__init__(_PUBLIC_MESSAGES.get(code, "a provider is out of quota"))
        self.code = code


class ProviderQuotaExit(BaseException):
    """Raised in the simulation subprocess on a quota error. A BaseException on purpose:
    the agent framework catches Exception around each agent's step and would carry on with
    a run in which no agent can act; this ends the run instead."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _error_object(body: Any) -> Optional[dict]:
    """The `{message, type, param, code}` object of an OpenAI-style error body, if any."""
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8", errors="replace")
    if isinstance(body, str):
        try:
            body = json.loads(body[:_ERROR_BODY_MAX_CHARS])
        except (ValueError, TypeError):
            return None
    if not isinstance(body, dict):
        return None
    inner = body.get("error")
    if isinstance(inner, dict):
        return inner
    # The OpenAI SDK may already hand over the inner object.
    if any(key in body for key in ("message", "type", "code")):
        return body
    return None


def is_llm_quota_response(status: Optional[int], body: Any) -> bool:
    """True when a failed LLM answer means the account is out of quota, credit or budget."""
    if status == 402:
        return True
    error = _error_object(body)
    if error is None:
        return False
    error_type = error.get("type") if isinstance(error.get("type"), str) else ""
    error_code = error.get("code") if isinstance(error.get("code"), str) else ""
    if error_type == "budget_exceeded":
        return True
    if error_type == "insufficient_quota" or error_code == "insufficient_quota":
        return True
    if status not in _LLM_MESSAGE_STATUSES:
        return False
    message = error.get("message") if isinstance(error.get("message"), str) else ""
    return any(sentence.search(message) for sentence in LLM_QUOTA_SENTENCES)


def is_graph_quota_response(status: Optional[int], body: Any) -> bool:
    """True when a failed graph provider answer means the account is out of quota: a 402.

    The graph provider documents no quota error, and a 429 is its rate limit whatever its
    wording ("request quota exceeded"), so a 429 stays retryable and never pauses paid work.
    """
    return status == 402


def _openai_status_error_class():
    try:
        from openai import APIStatusError
    except Exception:  # pragma: no cover - the SDK is a dependency
        return None
    return APIStatusError


def _zep_api_error_class():
    try:
        from zep_cloud.core.api_error import ApiError
    except Exception:  # pragma: no cover - not installed in every process
        return None
    return ApiError


def _own_quota_code(error: BaseException) -> Optional[str]:
    if isinstance(error, (ProviderQuotaError, ProviderQuotaExit)):
        return error.code
    openai_error = _openai_status_error_class()
    if openai_error is not None and isinstance(error, openai_error):
        if is_llm_quota_response(getattr(error, "status_code", None), getattr(error, "body", None)):
            return LLM_QUOTA
        return None
    zep_error = _zep_api_error_class()
    if zep_error is not None and isinstance(error, zep_error):
        if is_graph_quota_response(getattr(error, "status_code", None), getattr(error, "body", None)):
            return GRAPH_QUOTA
    return None


def quota_code(error: Optional[BaseException]) -> Optional[str]:
    """LLM_QUOTA or GRAPH_QUOTA when the error (or one it was raised from) is a provider
    quota error, else None."""
    seen: set[int] = set()
    current = error
    while current is not None and id(current) not in seen and len(seen) < 16:
        seen.add(id(current))
        code = _own_quota_code(current)
        if code:
            return code
        current = current.__cause__ or current.__context__
    return None


def failure_code(error: Optional[BaseException]) -> Optional[str]:
    """Mirai app fork, 2026-11-27: the error code for a failed task or run: a provider
    quota code, else the `error_code` an error carries, else None."""
    code = quota_code(error)
    if code:
        return code
    own = getattr(error, "error_code", None)
    return own if isinstance(own, str) and own else None


def raise_if_quota(error: BaseException) -> None:
    """Re-raise a provider quota error as ProviderQuotaError; anything else returns.
    For the fallbacks that would otherwise swallow it (a default config, a rule-based
    profile): those cannot help while the provider refuses every call."""
    code = quota_code(error)
    if code is None:
        return
    if isinstance(error, ProviderQuotaError):
        raise error
    raise ProviderQuotaError(code) from error


def error_code_fields(error: Optional[BaseException]) -> dict:
    """{"error_code": code} for an error response body, or {} when not a quota error."""
    code = quota_code(error)
    return {"error_code": code} if code else {}


# ---------------------------------------------------------------- simulation subprocess


def write_quota_marker(path: str, code: str) -> None:
    """Record the quota code for the parent process (atomic replace)."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"error_code": code}, handle)
    os.replace(tmp, path)


def read_quota_marker(directory: str) -> Optional[str]:
    """The code a run's subprocess recorded in `directory`, or None."""
    try:
        with open(os.path.join(directory, QUOTA_MARKER_FILE), "r", encoding="utf-8") as handle:
            code = json.load(handle).get("error_code")
    except (OSError, ValueError, AttributeError):
        return None
    return code if code in QUOTA_CODES else None


def clear_quota_marker(directory: str) -> None:
    try:
        os.remove(os.path.join(directory, QUOTA_MARKER_FILE))
    except FileNotFoundError:
        pass


def _stop_on_quota(error: BaseException, marker_path: Optional[str]) -> None:
    code = quota_code(error)
    if code != LLM_QUOTA:
        return
    if marker_path:
        try:
            write_quota_marker(marker_path, code)
        except OSError:
            pass
    raise ProviderQuotaExit(code) from error


def wrap_sync(method: Callable, marker_path: Optional[str]) -> Callable:
    def create_or_stop(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            _stop_on_quota(error, marker_path)
            raise

    create_or_stop._mirofish_quota = True
    return create_or_stop


def wrap_async(method: Callable, marker_path: Optional[str]) -> Callable:
    async def create_or_stop(self, *args, **kwargs):
        try:
            return await method(self, *args, **kwargs)
        except Exception as error:
            _stop_on_quota(error, marker_path)
            raise

    create_or_stop._mirofish_quota = True
    return create_or_stop


def install_subprocess_watch(marker_path: Optional[str]) -> bool:
    """In the simulation subprocess: an LLM quota error from any chat completion writes the
    marker and ends the run (ProviderQuotaExit), instead of letting every agent fail its
    turn quietly until the last round. Idempotent; False when the SDK cannot be patched."""
    try:
        from openai.resources.chat.completions import AsyncCompletions, Completions
    except Exception:
        return False
    for cls, wrap in ((Completions, wrap_sync), (AsyncCompletions, wrap_async)):
        for name in ("create", "parse"):
            method = getattr(cls, name, None)
            if method is None or getattr(method, "_mirofish_quota", False):
                continue
            setattr(cls, name, wrap(method, marker_path))
    return True


def install_subprocess_watch_from_env() -> bool:
    """Subprocess startup: the parent passes the marker path in MIROFISH_QUOTA_MARKER."""
    return install_subprocess_watch(os.environ.get(QUOTA_MARKER_ENV) or None)
