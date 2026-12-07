"""Provider quota classification (app/utils/provider_quota.py). Added 2026-11-24 (Mirai
app fork); see MODIFICATIONS.md."""

import asyncio
import json

import httpx
import openai
import pytest
from zep_cloud.core.api_error import ApiError as ZepApiError

from app.utils import provider_quota as pq
from app.utils.zep import call_zep_read_with_retry, is_retryable_zep_error


def _openai_error(status, body):
    """An SDK status error built the way the OpenAI client builds one from a response."""
    request = httpx.Request("POST", "https://llm.example.com/v1/chat/completions")
    response = httpx.Response(
        status,
        request=request,
        content=body if isinstance(body, str) else json.dumps(body),
    )
    client = openai.OpenAI(api_key="test", base_url="https://llm.example.com/v1", max_retries=0)
    return client._make_status_error_from_response(response)


def _gateway_body(message, error_type=None, code=None):
    return {"error": {"message": message, "type": error_type, "param": None, "code": code}}


SPEND_LIMIT = (
    'AnthropicException - {"type":"error","error":{"type":"invalid_request_error",'
    '"message":"You have reached your specified API usage limits. You will regain access '
    'on 2026-12-01 at 00:00 UTC."}}'
)
WORKSPACE_LIMIT = "You have reached your specified workspace API usage limits."
SPEND_CAP = (
    "You have reached your API usage limits: your organization has crossed its monthly "
    "API usage threshold, please contact sales."
)
LOW_CREDIT = (
    "Your credit balance is too low to access the Anthropic API. Please go to Plans & "
    "Billing to upgrade or purchase credits."
)
OPENAI_QUOTA = (
    "You exceeded your current quota, please check your plan and billing details."
)


# ---------------------------------------------------------------- LLM rules


@pytest.mark.parametrize(
    "status, body",
    [
        (402, {"error": {"message": "payment required"}}),
        (402, "not json at all"),
        (400, _gateway_body("Budget has been exceeded!", error_type="budget_exceeded")),
        (429, _gateway_body("Budget has been exceeded!", error_type="budget_exceeded")),
        (429, _gateway_body("quota", error_type="insufficient_quota")),
        (429, _gateway_body("quota", code="insufficient_quota")),
        (400, _gateway_body(SPEND_LIMIT)),
        (400, _gateway_body(WORKSPACE_LIMIT)),
        (429, _gateway_body(SPEND_CAP)),
        (400, _gateway_body(LOW_CREDIT)),
        (429, _gateway_body(OPENAI_QUOTA)),
    ],
)
def test_llm_quota_answers_are_quota(status, body):
    assert pq.is_llm_quota_response(status, body) is True
    assert pq.quota_code(_openai_error(status, body)) == pq.LLM_QUOTA


@pytest.mark.parametrize(
    "status, body",
    [
        # A passing rate limit, overload, server errors: retried as before.
        (429, _gateway_body("Your organization has hit a rate limit.", "rate_limit_error")),
        (429, _gateway_body("Rate limit reached for requests", code="rate_limit_exceeded")),
        (529, _gateway_body("Overloaded", "overloaded_error")),
        (500, _gateway_body("Internal server error")),
        (503, _gateway_body(LOW_CREDIT)),  # a sentence counts only on 400/402/429
        (400, _gateway_body("max_tokens is too large")),
        (401, _gateway_body("invalid api key", "authentication_error")),
        (429, "plain text"),
    ],
)
def test_other_llm_errors_are_not_quota(status, body):
    assert pq.is_llm_quota_response(status, body) is False
    assert pq.quota_code(_openai_error(status, body)) is None


def test_timeouts_and_connection_errors_are_not_quota():
    request = httpx.Request("POST", "https://llm.example.com/v1/chat/completions")
    assert pq.quota_code(openai.APITimeoutError(request=request)) is None
    assert pq.quota_code(openai.APIConnectionError(request=request)) is None
    assert pq.quota_code(TimeoutError("timed out")) is None
    assert pq.quota_code(ValueError("bad json")) is None
    assert pq.quota_code(None) is None


def test_inner_error_object_is_read_too():
    # The SDK can hand over the inner {message, type, code} object as the body.
    assert pq.is_llm_quota_response(429, {"message": "x", "type": "insufficient_quota"})
    assert pq.is_llm_quota_response(400, json.dumps(_gateway_body(LOW_CREDIT)))


def test_quota_is_found_through_the_cause_chain():
    try:
        try:
            raise _openai_error(402, {"error": {"message": "pay"}})
        except Exception as inner:
            raise RuntimeError("profile generation failed") from inner
    except RuntimeError as outer:
        assert pq.quota_code(outer) == pq.LLM_QUOTA
        assert pq.error_code_fields(outer) == {"error_code": "LLM_QUOTA"}
    assert pq.error_code_fields(ValueError("x")) == {}


def test_raise_if_quota_reraises_with_a_fixed_message():
    error = _openai_error(402, {"error": {"message": "secret body text"}})
    with pytest.raises(pq.ProviderQuotaError) as raised:
        pq.raise_if_quota(error)
    assert raised.value.code == pq.LLM_QUOTA
    assert "secret" not in str(raised.value)
    pq.raise_if_quota(ValueError("not quota"))  # returns


# ---------------------------------------------------------------- graph provider rules


@pytest.mark.parametrize(
    "status, body",
    [
        (402, {"message": "payment required"}),
        (402, None),
    ],
)
def test_graph_quota_answers_are_quota(status, body):
    assert pq.quota_code(ZepApiError(status_code=status, body=body)) == pq.GRAPH_QUOTA


@pytest.mark.parametrize(
    "status, body",
    [
        (429, {"message": "Too Many Requests"}),
        (429, {"message": "rate limit exceeded, retry later"}),
        (429, None),
        # Zep documents no quota error: a 429 is a rate limit whatever it says, so a
        # per-minute "request quota" never pauses every paid run.
        (429, {"message": "request quota exceeded, retry later"}),
        (429, {"message": "Monthly episode quota exceeded for this plan"}),
        (429, "Usage limit reached; add credits to continue"),
        (500, {"message": "quota service unavailable"}),
        (403, {"message": "forbidden"}),
        (404, {"message": "not found"}),
    ],
)
def test_other_graph_errors_are_not_quota(status, body):
    assert pq.quota_code(ZepApiError(status_code=status, body=body)) is None


def test_graph_quota_is_never_retried():
    calls = []

    def read():
        calls.append(1)
        raise ZepApiError(status_code=402, body={"message": "payment required"})

    assert is_retryable_zep_error(ZepApiError(status_code=429, body={"message": "slow down"}))
    assert is_retryable_zep_error(ZepApiError(status_code=429, body={"message": "quota exceeded"}))
    assert not is_retryable_zep_error(ZepApiError(status_code=402, body={"message": "payment required"}))
    with pytest.raises(ZepApiError):
        call_zep_read_with_retry(read, operation_name="read", sleep=lambda _s: None)
    assert len(calls) == 1


# ---------------------------------------------------------------- simulation subprocess


def test_subprocess_watch_writes_the_marker_and_ends_the_run(tmp_path):
    marker = str(tmp_path / pq.QUOTA_MARKER_FILE)

    def create(_self, **_kwargs):
        raise _openai_error(402, {"error": {"message": "pay"}})

    async def acreate(_self, **_kwargs):
        raise _openai_error(429, _gateway_body(OPENAI_QUOTA))

    with pytest.raises(pq.ProviderQuotaExit):
        pq.wrap_sync(create, marker)(object())
    assert pq.read_quota_marker(str(tmp_path)) == pq.LLM_QUOTA

    pq.clear_quota_marker(str(tmp_path))
    assert pq.read_quota_marker(str(tmp_path)) is None
    with pytest.raises(pq.ProviderQuotaExit):
        asyncio.run(pq.wrap_async(acreate, marker)(object()))
    assert pq.read_quota_marker(str(tmp_path)) == pq.LLM_QUOTA


def test_subprocess_watch_passes_other_errors_through(tmp_path):
    marker = str(tmp_path / pq.QUOTA_MARKER_FILE)

    def create(_self, **_kwargs):
        raise _openai_error(429, _gateway_body("Your organization has hit a rate limit."))

    with pytest.raises(openai.RateLimitError):
        pq.wrap_sync(create, marker)(object())
    assert pq.read_quota_marker(str(tmp_path)) is None
    assert pq.wrap_sync(lambda _self, **_k: "ok", marker)(object()) == "ok"


def test_quota_exit_is_not_caught_by_agent_error_handling():
    # The agent framework wraps each step in `except Exception`; the exit must pass it.
    def agent_step():
        try:
            raise pq.ProviderQuotaExit(pq.LLM_QUOTA)
        except Exception:  # pragma: no cover - must not run
            return "swallowed"

    with pytest.raises(pq.ProviderQuotaExit):
        agent_step()


def test_read_quota_marker_ignores_unknown_codes(tmp_path):
    (tmp_path / pq.QUOTA_MARKER_FILE).write_text('{"error_code": "SOMETHING"}')
    assert pq.read_quota_marker(str(tmp_path)) is None
    (tmp_path / pq.QUOTA_MARKER_FILE).write_text("garbage")
    assert pq.read_quota_marker(str(tmp_path)) is None


def test_module_loads_by_file_path_without_the_app_package():
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(pq.__file__), "provider_quota.py")
    spec = importlib.util.spec_from_file_location("standalone_provider_quota", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.quota_code(_openai_error(402, {})) == "LLM_QUOTA"
