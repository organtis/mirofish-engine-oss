"""Shared Zep Cloud client, request limits, and retry policy.

Mirai app fork, 2026-11-27: the shared client records its episode and search calls
per run (`instrument_zep_client`, app/utils/usage.py).
"""

from __future__ import annotations

import functools
import inspect
import os
import time
from functools import lru_cache
from typing import Any, Callable, TypeVar

import httpx
from zep_cloud.client import Zep
from zep_cloud.core.api_error import ApiError as ZepApiError

from ..config import Config
from .logger import get_logger
from .provider_quota import quota_code
from . import usage

logger = get_logger("mirofish.zep")

T = TypeVar("T")

ZEP_CLOUD_BASE_URL = "https://api.getzep.com/api/v2"
# Keep request behavior aligned with the zep-cloud 3.25.0 SDK default that
# MiroFish used before introducing the shared client. This is an internal
# integration policy, not a deployment setting users need to tune.
ZEP_HTTP_REQUEST_TIMEOUT_SECONDS = 60.0
# Zep ingestion is asynchronous and may take several minutes. Preserve the
# original GraphBuilder deadline while keeping it separate from HTTP timeout.
# Mirai app fork, 2026-11-16: ZEP_INGESTION_WAIT_TIMEOUT_SECONDS (env) overrides it
# for deployments where ingestion is slower; anything not a positive integer keeps 600.
def _ingestion_wait_timeout(default: int = 600) -> int:
    raw = os.environ.get("ZEP_INGESTION_WAIT_TIMEOUT_SECONDS", "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else default


ZEP_INGESTION_WAIT_TIMEOUT_SECONDS = _ingestion_wait_timeout()
MAX_ZEP_SEARCH_QUERY_CHARS = 400
MAX_ZEP_SEARCH_RESULTS = 50


def normalize_zep_search_query(query: Any) -> str:
    """Return a non-empty query within Zep Cloud's endpoint limit."""

    if not isinstance(query, str):
        raise ValueError("Zep search query must be a string")
    normalized = query.strip()
    if not normalized:
        raise ValueError("Zep search query must not be empty")
    return normalized[:MAX_ZEP_SEARCH_QUERY_CHARS]


def normalize_zep_search_limit(limit: Any) -> int:
    """Clamp a search result limit to the current Zep Cloud contract."""

    try:
        normalized = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("Zep search limit must be an integer") from exc
    if normalized < 1:
        raise ValueError("Zep search limit must be at least 1")
    return min(normalized, MAX_ZEP_SEARCH_RESULTS)


@lru_cache(maxsize=4)
def _cached_zep_client(api_key: str, timeout: float) -> Zep:
    return instrument_zep_client(Zep(
        api_key=api_key,
        base_url=ZEP_CLOUD_BASE_URL,
        timeout=timeout,
    ))


# --- per-run usage (Mirai app fork, 2026-11-27) -------------------------------------
# The shared client's calls that add episodes directly (graph.add, graph.add_batch) and
# graph searches are recorded in the current run's usage file after they succeed: the
# episode count and size, never the text or the query. Batch API items are recorded by
# the graph builder once the batch is processed (a draft that never runs is not counted),
# so batch.add is not wrapped. Other calls pass through. A recording error is logged and
# never reaches the caller.
#
# The figures are a lower bound: a call is recorded once when it returns, so a request
# the SDK retried internally after the server had already accepted it, or a call that
# raised although the server accepted it, is not counted again.

_INSTRUMENTED = "_mirofish_zep_usage"


def _item_bytes(item: Any) -> int:
    data = getattr(item, "data", None)
    if data is None:
        data = getattr(item, "content", None)  # a batch thread message
    return usage.zep_data_bytes(data)


def batch_item_sizes(items: Any) -> list[int]:
    """Data size in bytes of each Batch API item (episode data or message content)."""
    return [_item_bytes(item) for item in items or ()]


def _graph_add_sizes(arguments: dict) -> list[int]:  # graph.add(data=...)
    return [usage.zep_data_bytes(arguments.get("data"))]


def _graph_add_batch_sizes(arguments: dict) -> list[int]:  # graph.add_batch(episodes=[...])
    return batch_item_sizes(arguments.get("episodes"))


def _no_episodes(_arguments: dict) -> list[int]:
    return []


def _record_call(
    method: Callable[..., Any],
    operation: str,
    sizes: Callable[[dict], list[int]],
    args: tuple,
    kwargs: dict,
) -> None:
    try:
        episode_sizes: list[int] = []
        if operation == "episode":
            try:
                signature = inspect.signature(method)
                arguments = dict(signature.bind_partial(*args, **kwargs).arguments)
                for name, parameter in signature.parameters.items():
                    if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                        arguments.update(arguments.pop(name, {}))
            except (TypeError, ValueError):
                arguments = dict(kwargs)
            episode_sizes = sizes(arguments)
            if not episode_sizes or not any(episode_sizes):
                logger.debug("Zep %s call gave no episode size", getattr(method, "__name__", "?"))
        usage.record_zep(operation, episode_sizes)
    except Exception as error:
        logger.warning("Zep usage recording failed: %s", type(error).__name__)


def _recorded(
    method: Callable[..., Any], operation: str, sizes: Callable[[dict], list[int]]
) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(method):
        @functools.wraps(method)
        async def await_and_record(*args: Any, **kwargs: Any) -> Any:
            result = await method(*args, **kwargs)
            _record_call(method, operation, sizes, args, kwargs)
            return result

        wrapper: Callable[..., Any] = await_and_record
    else:
        @functools.wraps(method)
        def call_and_record(*args: Any, **kwargs: Any) -> Any:
            result = method(*args, **kwargs)
            _record_call(method, operation, sizes, args, kwargs)
            return result

        wrapper = call_and_record

    setattr(wrapper, _INSTRUMENTED, True)
    return wrapper


def instrument_zep_client(client: Any) -> Any:
    """Record the client's direct episode and search calls per run. Idempotent; returns
    the client."""

    targets = (
        ("graph", "add", "episode", _graph_add_sizes),
        ("graph", "add_batch", "episode", _graph_add_batch_sizes),
        ("graph", "search", "search", _no_episodes),
    )
    for owner_name, method_name, operation, sizes in targets:
        try:
            owner = getattr(client, owner_name, None)
            method = getattr(owner, method_name, None) if owner is not None else None
            if method is None or getattr(method, _INSTRUMENTED, False):
                continue
            setattr(owner, method_name, _recorded(method, operation, sizes))
        except Exception as error:
            logger.warning("Zep usage hook not installed: %s", type(error).__name__)
    return client


def get_zep_client(api_key: str | None = None, timeout: float | None = None) -> Zep:
    """Return a process-shared, explicitly configured Zep Cloud client."""

    # zep-cloud gives ZEP_API_URL precedence even when base_url is explicit.
    # Reject it so this Cloud-only integration cannot silently target a
    # self-hosted or compatibility endpoint.
    if os.environ.get("ZEP_API_URL"):
        raise ValueError("ZEP_API_URL is unsupported; unset it to use Zep Cloud")

    normalized_key = (api_key or Config.ZEP_API_KEY or "").strip()
    if not normalized_key:
        raise ValueError("ZEP_API_KEY 未配置")

    request_timeout = float(
        timeout if timeout is not None else ZEP_HTTP_REQUEST_TIMEOUT_SECONDS
    )
    if request_timeout <= 0:
        raise ValueError("Zep request timeout must be greater than 0")
    return _cached_zep_client(normalized_key, request_timeout)


def clear_zep_client_cache() -> None:
    """Clear cached clients. Intended for tests and controlled reconfiguration."""

    _cached_zep_client.cache_clear()


def is_retryable_zep_error(error: BaseException) -> bool:
    """Return whether a failed *read* is safe and useful to retry."""

    if isinstance(error, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(error, (ConnectionError, TimeoutError, OSError)):
        return True
    if isinstance(error, ZepApiError):
        # Mirai app fork, 2026-11-24: an out-of-quota answer is never retried.
        if quota_code(error) is not None:
            return False
        status_code = error.status_code
        return status_code in {408, 429} or (
            status_code is not None and 500 <= status_code <= 599
        )
    return False


def _retry_after_seconds(error: BaseException) -> float | None:
    if not isinstance(error, ZepApiError) or not error.headers:
        return None
    value = next(
        (
            header_value
            for header_name, header_value in error.headers.items()
            if header_name.lower() == "retry-after"
        ),
        None,
    )
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def call_zep_read_with_retry(
    operation: Callable[[], T],
    *,
    operation_name: str,
    max_attempts: int = 3,
    initial_delay: float = 2.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Retry a safe Zep read only for transport, 408, 429, or 5xx errors."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as error:
            if attempt == max_attempts or not is_retryable_zep_error(error):
                raise

            retry_after = _retry_after_seconds(error)
            delay = min(
                retry_after if retry_after is not None else initial_delay * (2 ** (attempt - 1)),
                max_delay,
            )
            logger.warning(
                "Zep %s attempt %s/%s failed (%s); retrying in %.1fs",
                operation_name,
                attempt,
                max_attempts,
                type(error).__name__,
                delay,
            )
            sleep(delay)

    raise AssertionError("unreachable")
