"""Per-run LLM token accounting (Mirai app fork). Added 2026-11-19; see
MODIFICATIONS.md.

The calling service sends `X-MiroFish-Run: <run id>` with its requests. The run id and a
purpose (from the route) are held in context variables, carried into the engine's
background threads (`bind_context`) and into the simulation subprocess (environment
variables, `install_from_env`). One process-level hook wraps the openai SDK's chat
completion methods, so every caller (LLMClient, direct OpenAI clients, CAMEL agents) is
counted without touching call sites. Each successful response with `usage` appends one
JSON line {"purpose", "model", "input_tokens", "output_tokens"} to
`<upload folder>/usage/<run>.jsonl`. No prompt or response text is ever written, and a
recording error never reaches the caller.

The same scope puts the run id on every log record (`install_log_run_id`, added
2026-11-27), so the engine's log lines for a run can be found by its id.

The totals also say how many calls had a prompt over LONG_CONTEXT_INPUT_TOKENS, and their
tokens, because some providers bill such calls at a higher rate (added 2026-11-20).

Graph memory (Zep) calls are recorded in the same file (added 2026-11-27): episodes
added, with their size in bytes and the episode credits that size uses, and graph
searches. Those lines carry `"kind": "zep"`; `aggregate` skips them and `aggregate_zep`
totals them. No episode text or search query is ever written. The client wrapper is in
`app/utils/zep.py`.

DELETE leaves a tombstone (`<run>.done`) so a call that lands afterwards is dropped
instead of creating a file nobody reads; tombstones older than 7 days are pruned on DELETE.

This module imports only the standard library (the openai SDK lazily), so the simulation
scripts load it by file path without importing the `app` package, whose logger setup
would open a second rotating handler on the server's log file.
"""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# A child of the "mirofish" logger: in the server its handlers apply; in the simulation
# subprocess no rotating file handler is opened for it.
logger = logging.getLogger('mirofish.usage')

RUN_HEADER = 'X-MiroFish-Run'
RUN_ENV = 'MIROFISH_USAGE_RUN'
PURPOSE_ENV = 'MIROFISH_USAGE_PURPOSE'
DIR_ENV = 'MIROFISH_USAGE_DIR'  # set by the runner so the child writes where the server reads
TOMBSTONE_MAX_AGE_SECONDS = 7 * 24 * 3600

# Some providers bill a call whose prompt exceeds LONG_CONTEXT_INPUT_TOKENS at a higher
# rate, so the totals split such calls out. The threshold counts the whole prompt:
# `prompt_tokens` includes cache reads and writes.
LONG_CONTEXT_INPUT_TOKENS = 100_000

PURPOSES = ('ontology', 'graph', 'prepare', 'simulation', 'report', 'other')
_RUN_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')

# Specific endpoints first, then a default per blueprint; anything else is "other".
_ENDPOINT_PURPOSES = {
    'graph.generate_ontology': 'ontology',
    'simulation.create_simulation': 'prepare',
    'simulation.prepare_simulation': 'prepare',
    'simulation.generate_profiles': 'prepare',
}
_BLUEPRINT_PURPOSES = {
    'graph': 'graph',
    'simulation': 'simulation',
    'report': 'report',
}

_run_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'mirofish_usage_run', default=None
)
_purpose_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    'mirofish_usage_purpose', default=None
)

# The simulation subprocess has one scope for its whole life; it is the fallback when no
# context variable is set (covers threads and executors started by OASIS or CAMEL).
_process_scope: Optional[Tuple[str, str]] = None

_write_lock = threading.Lock()
_install_lock = threading.Lock()
_installed = False


# --- scope ---------------------------------------------------------------------------

def valid_run_id(value: Any) -> Optional[str]:
    """The run id when it matches the contract, else None."""
    if isinstance(value, str) and _RUN_ID_RE.fullmatch(value):
        return value
    return None


def purpose_for_endpoint(endpoint: Optional[str]) -> str:
    """Purpose for a Flask endpoint name ("blueprint.view")."""
    if not endpoint:
        return 'other'
    if endpoint in _ENDPOINT_PURPOSES:
        return _ENDPOINT_PURPOSES[endpoint]
    blueprint = endpoint.rsplit('.', 1)[0] if '.' in endpoint else ''
    return _BLUEPRINT_PURPOSES.get(blueprint, 'other')


def set_scope(run: Optional[str], purpose: Optional[str]):
    """Set the scope for the current context; returns tokens for reset_scope."""
    run = valid_run_id(run)
    if purpose not in PURPOSES:
        purpose = 'other'
    return (_run_var.set(run), _purpose_var.set(purpose if run else None))


def reset_scope(tokens) -> None:
    run_token, purpose_token = tokens
    _run_var.reset(run_token)
    _purpose_var.reset(purpose_token)


def current_scope() -> Optional[Tuple[str, str]]:
    """(run, purpose) for the current context, or None when nothing is recorded."""
    run = _run_var.get()
    if run:
        return run, (_purpose_var.get() or 'other')
    return _process_scope


def current_run_id() -> Optional[str]:
    """The run id of the current context (or of the simulation subprocess), else None."""
    scope = current_scope()
    return scope[0] if scope else None


# --- run id on log records (added 2026-11-27) ------------------------------------------
# Every log record created in this process carries `run_id`: the run the current context
# serves, or "-". The same scope as the usage recorder (request header, `bind_context`
# threads, the simulation subprocess environment), so one id traces a run through the
# engine's logs. Formats show it with `%(run_id)s` and a "-" default.

NO_RUN = '-'
_log_factory_lock = threading.Lock()
_log_factory_installed = False


def install_log_run_id() -> None:
    """Stamp `run_id` on every log record created from now on. Idempotent.

    When this module is loaded twice (the simulation scripts load it by file path and may
    later import the app package), a copy that knows no run keeps the id another copy set.
    """
    global _log_factory_installed
    with _log_factory_lock:
        if _log_factory_installed:
            return
        previous = logging.getLogRecordFactory()

        def record_with_run_id(*args, **kwargs):
            record = previous(*args, **kwargs)
            try:
                run = current_run_id()
            except Exception:
                run = None
            if run or getattr(record, 'run_id', None) is None:
                record.run_id = run or NO_RUN
            return record

        logging.setLogRecordFactory(record_with_run_id)
        _log_factory_installed = True


def bind_context(fn: Callable) -> Callable:
    """Wrap fn so it runs in a copy of the caller's context (thread and executor targets).

    The snapshot is taken now; each call runs in its own copy, so the wrapper can be
    called from several threads at once.
    """
    snapshot = contextvars.copy_context()

    @functools.wraps(fn)
    def run_in_context(*args, **kwargs):
        return snapshot.copy().run(fn, *args, **kwargs)

    return run_in_context


def subprocess_env(env: Dict[str, str]) -> Dict[str, str]:
    """Add (or clear) the simulation subprocess's scope in a copied environment."""
    env.pop(RUN_ENV, None)
    env.pop(PURPOSE_ENV, None)
    env.pop(DIR_ENV, None)
    scope = current_scope()
    if scope:
        env[RUN_ENV] = scope[0]
        env[PURPOSE_ENV] = 'simulation'
        env[DIR_ENV] = usage_dir()
    return env


# --- storage -------------------------------------------------------------------------

def usage_dir() -> str:
    override = os.environ.get(DIR_ENV)
    if override:
        return override
    config = sys.modules.get('app.config')
    if config is not None:
        return os.path.join(config.Config.UPLOAD_FOLDER, 'usage')
    # Same place as Config.UPLOAD_FOLDER (backend/uploads), without importing the app.
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'uploads', 'usage')


def usage_path(run: str) -> str:
    if not valid_run_id(run):
        raise ValueError('invalid run id')
    return os.path.join(usage_dir(), f'{run}.jsonl')


def tombstone_path(run: str) -> str:
    if not valid_run_id(run):
        raise ValueError('invalid run id')
    return os.path.join(usage_dir(), f'{run}.done')


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is None:
        extra = getattr(obj, 'model_extra', None)  # fields the openai SDK does not declare
        if isinstance(extra, dict):
            value = extra.get(name)
    return value


def _token_count(usage: Any, name: str) -> int:
    value = _field(usage, name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _cache_counts(usage: Any, prompt_tokens: int) -> Tuple[int, int]:
    """(cache read, cache write) prompt tokens, both included in prompt_tokens.

    OpenAI-compatible proxies report them in `prompt_tokens_details`: `cached_tokens`
    (reads) and `cache_write_tokens`, mirrored as `cache_creation_tokens` (writes). The
    Anthropic-style names at the top level are a fallback. Never more than the prompt.
    """
    details = _field(usage, 'prompt_tokens_details')
    read = _token_count(details, 'cached_tokens') or _token_count(usage, 'cache_read_input_tokens')
    write = (
        _token_count(details, 'cache_write_tokens')
        or _token_count(details, 'cache_creation_tokens')
        or _token_count(usage, 'cache_creation_input_tokens')
    )
    read = min(read, prompt_tokens)
    write = min(write, prompt_tokens - read)
    return read, write


def record(run: str, purpose: str, model: Any, usage: Any) -> None:
    """Append one usage line. Never raises."""
    try:
        input_tokens = _token_count(usage, 'prompt_tokens')
        entry = {
            'purpose': purpose if purpose in PURPOSES else 'other',
            # A plain, bounded str (CAMEL passes str-based enums).
            'model': (model if isinstance(model, str) else str(model or ''))[:200],
            'input_tokens': input_tokens,
            'output_tokens': _token_count(usage, 'completion_tokens'),
        }
        # Prompt caching (2026-11-20): only written when used, so other lines are unchanged.
        cache_read, cache_write = _cache_counts(usage, input_tokens)
        if cache_read:
            entry['cache_read_tokens'] = cache_read
        if cache_write:
            entry['cache_write_tokens'] = cache_write
        _append(run, entry)
    except Exception as error:
        logger.warning(f"usage recording failed: {type(error).__name__}")


def _append(run: str, entry: Dict[str, Any]) -> None:
    """Append one JSON line to the run's file, unless the run was already deleted."""
    line = json.dumps(entry, ensure_ascii=True) + '\n'
    path = usage_path(run)
    with _write_lock:
        if os.path.exists(tombstone_path(run)):
            return  # the caller already collected and deleted this run
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
        try:
            os.write(fd, line.encode('ascii'))
        finally:
            os.close(fd)


# --- graph memory (Zep) usage (added 2026-11-27) ---------------------------------------
# Zep Cloud meters ingestion in credits (https://www.getzep.com/pricing): an episode up
# to ZEP_EPISODE_CREDIT_BYTES of data uses one credit, and each further started block of
# that size one more. Retrieval and storage are not metered, but searches are counted
# too. Sizes are the UTF-8 bytes of the episode's data (or a thread message's content)
# only; that this is the size Zep bills is an unverified assumption (the pricing page does
# not say which fields count). The figures are a lower bound (see app/utils/zep.py).

ZEP_KIND = 'zep'
ZEP_EPISODE_CREDIT_BYTES = 350
ZEP_OPERATIONS = ('episode', 'search')


def zep_data_bytes(data: Any) -> int:
    """UTF-8 size of an episode's data; 0 for anything that is not text."""
    return len(data.encode('utf-8')) if isinstance(data, str) else 0


def zep_episode_credits(data_bytes: int) -> int:
    """Credits one episode of this size uses (at least one)."""
    return max(1, -(-max(data_bytes, 0) // ZEP_EPISODE_CREDIT_BYTES))


def record_zep(operation: str, episode_sizes: Sequence[int] = ()) -> None:
    """Record one successful Zep call in the current scope. Never raises.

    `episode_sizes` holds the data size in bytes of each episode the call added."""
    try:
        scope = current_scope()
        if not scope or operation not in ZEP_OPERATIONS:
            return
        sizes = [
            size if isinstance(size, int) and not isinstance(size, bool) and size > 0 else 0
            for size in episode_sizes
        ]
        _append(scope[0], {
            'kind': ZEP_KIND,
            'purpose': scope[1] if scope[1] in PURPOSES else 'other',
            'operation': operation,
            'episodes': len(sizes),
            'data_bytes': sum(sizes),
            'episode_credits': sum(zep_episode_credits(size) for size in sizes),
        })
    except Exception as error:
        logger.warning(f"zep usage recording failed: {type(error).__name__}")


def _record_response(model: Any, response: Any) -> None:
    try:
        scope = current_scope()
        if not scope:
            return
        usage = getattr(response, 'usage', None)
        if usage is None:
            return
        record(scope[0], scope[1], model, usage)
    except Exception as error:
        logger.warning(f"usage recording failed: {type(error).__name__}")


def _line_count(entry: Dict[str, Any], name: str) -> int:
    value = entry.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def aggregate(run: str) -> List[Dict[str, Any]]:
    """Totals per (purpose, model). [] when the run has no file. Bad lines are skipped.

    Besides calls and tokens: the largest prompt of one call (`max_input_tokens`); the
    calls with a prompt over LONG_CONTEXT_INPUT_TOKENS and their tokens (`long_context_*`);
    and the prompt tokens read from or written to the prompt cache
    (`cache_read_input_tokens`, `cache_write_input_tokens`, and their long-context part).
    Every part is also included in the plain totals. Lines without cache fields count 0."""
    path = usage_path(run)
    totals: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        handle = open(path, 'r', encoding='utf-8')
    except FileNotFoundError:
        return []
    with handle:
        for raw in handle:
            try:
                entry = json.loads(raw)
                if entry.get('kind') == ZEP_KIND:
                    continue  # graph memory usage: aggregate_zep (2026-11-27)
                key = (str(entry['purpose']), str(entry['model']))
                input_tokens = int(entry['input_tokens'])
                output_tokens = int(entry['output_tokens'])
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            cache_read, cache_write = _cache_counts(
                {'cache_read_input_tokens': _line_count(entry, 'cache_read_tokens'),
                 'cache_creation_input_tokens': _line_count(entry, 'cache_write_tokens')},
                max(input_tokens, 0),
            )
            total = totals.setdefault(key, {
                'purpose': key[0], 'model': key[1],
                'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'max_input_tokens': 0,
                'long_context_calls': 0, 'long_context_input_tokens': 0,
                'long_context_output_tokens': 0,
                'cache_read_input_tokens': 0, 'cache_write_input_tokens': 0,
                'long_context_cache_read_input_tokens': 0,
                'long_context_cache_write_input_tokens': 0,
            })
            total['calls'] += 1
            total['input_tokens'] += input_tokens
            total['output_tokens'] += output_tokens
            total['max_input_tokens'] = max(total['max_input_tokens'], input_tokens)
            if input_tokens > LONG_CONTEXT_INPUT_TOKENS:
                total['long_context_calls'] += 1
                total['long_context_input_tokens'] += input_tokens
                total['long_context_output_tokens'] += output_tokens
                total['long_context_cache_read_input_tokens'] += cache_read
                total['long_context_cache_write_input_tokens'] += cache_write
            total['cache_read_input_tokens'] += cache_read
            total['cache_write_input_tokens'] += cache_write
    return [totals[key] for key in sorted(totals)]


def aggregate_zep(run: str) -> List[Dict[str, Any]]:
    """Zep totals per (purpose, operation): calls, episodes, data bytes and episode
    credits. [] when the run has no file. Bad lines are skipped. Added 2026-11-27."""
    path = usage_path(run)
    totals: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        handle = open(path, 'r', encoding='utf-8')
    except FileNotFoundError:
        return []
    with handle:
        for raw in handle:
            try:
                entry = json.loads(raw)
                if entry.get('kind') != ZEP_KIND:
                    continue
                key = (str(entry['purpose']), str(entry['operation']))
                counts = {name: entry[name] for name in ('episodes', 'data_bytes', 'episode_credits')}
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                       for v in counts.values()):
                continue
            total = totals.setdefault(key, {
                'purpose': key[0], 'operation': key[1], 'calls': 0,
                'episodes': 0, 'data_bytes': 0, 'episode_credits': 0,
            })
            total['calls'] += 1
            for name, value in counts.items():
                total[name] += value
    return [totals[key] for key in sorted(totals)]


def delete(run: str) -> None:
    """Remove the run's file (a missing file is fine) and leave a tombstone, so later calls
    for the run are dropped. Old tombstones are pruned."""
    path = usage_path(run)
    tombstone = tombstone_path(run)
    with _write_lock:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.close(os.open(tombstone, os.O_WRONLY | os.O_CREAT, 0o640))
        os.utime(tombstone)
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    _prune_tombstones(keep=tombstone)


def _prune_tombstones(keep: str) -> None:
    """Remove tombstones older than TOMBSTONE_MAX_AGE_SECONDS. Never raises."""
    try:
        cutoff = time.time() - TOMBSTONE_MAX_AGE_SECONDS
        directory = usage_dir()
        for name in os.listdir(directory):
            if not name.endswith('.done'):
                continue
            candidate = os.path.join(directory, name)
            if candidate == keep:
                continue
            try:
                if os.path.getmtime(candidate) < cutoff:
                    os.remove(candidate)
            except FileNotFoundError:
                pass
    except Exception as error:
        logger.warning(f"usage tombstone pruning failed: {type(error).__name__}")


# --- the openai SDK hook -------------------------------------------------------------

def _wrap_sync(method: Callable) -> Callable:
    @functools.wraps(method)
    def create_with_usage(self, *args, **kwargs):
        response = method(self, *args, **kwargs)
        _record_response(kwargs.get('model'), response)
        return response

    create_with_usage._mirofish_usage = True
    return create_with_usage


def _wrap_async(method: Callable) -> Callable:
    @functools.wraps(method)
    async def create_with_usage(self, *args, **kwargs):
        response = await method(self, *args, **kwargs)
        _record_response(kwargs.get('model'), response)
        return response

    create_with_usage._mirofish_usage = True
    return create_with_usage


def install() -> bool:
    """Wrap openai chat completion `create` and `parse` (sync and async). Idempotent.

    Returns False (and logs) if the SDK cannot be patched; calls then just go unrecorded.
    """
    global _installed
    with _install_lock:
        if _installed:
            return True
        try:
            from openai.resources.chat.completions import AsyncCompletions, Completions

            for cls, wrap in ((Completions, _wrap_sync), (AsyncCompletions, _wrap_async)):
                for name in ('create', 'parse'):
                    method = getattr(cls, name, None)
                    if method is None or getattr(method, '_mirofish_usage', False):
                        continue
                    setattr(cls, name, wrap(method))
            _installed = True
        except Exception as error:
            logger.warning(f"usage hook not installed: {type(error).__name__}")
            return False
    return True


def install_from_env() -> None:
    """Simulation subprocess startup: take the scope from the environment, install the hook."""
    global _process_scope
    install_log_run_id()  # 2026-11-27: the subprocess's log lines carry the run id too
    try:
        run = valid_run_id(os.environ.get(RUN_ENV))
        purpose = os.environ.get(PURPOSE_ENV)
        _process_scope = (run, purpose if purpose in PURPOSES else 'simulation') if run else None
        if _process_scope:
            install()
    except Exception as error:
        logger.warning(f"usage scope not installed: {type(error).__name__}")
