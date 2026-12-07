"""Per-run LLM token accounting (Mirai app fork). Added 2026-11-19; see
MODIFICATIONS.md."""

import asyncio
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from app import create_app
from app.config import Config
from app.services import simulation_runner as runner_module
from app.services.simulation_runner import SimulationRunner
from app.utils import usage

TOKEN = "t" * 40
SECRET_PROMPT = "PROMPT-TEXT-must-never-be-stored"
SECRET_ANSWER = "ANSWER-TEXT-must-never-be-stored"


def _completion_body(model):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": SECRET_ANSWER},
        }],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def _handler(request):
    body = json.loads(request.content)
    return httpx.Response(200, json=_completion_body(body["model"]))


def _sync_client():
    return OpenAI(api_key="k", base_url="http://llm.test/v1",
                  http_client=httpx.Client(transport=httpx.MockTransport(_handler)))


def _async_client():
    return AsyncOpenAI(api_key="k", base_url="http://llm.test/v1",
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)))


def _messages():
    return [{"role": "user", "content": SECRET_PROMPT}]


@pytest.fixture(autouse=True)
def _uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", str(tmp_path))
    monkeypatch.setattr(usage, "_process_scope", None)
    monkeypatch.delenv(usage.DIR_ENV, raising=False)
    assert usage.install()
    return tmp_path


def _lines(tmp_path, run):
    path = tmp_path / "usage" / f"{run}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _in_scope(run, purpose, fn):
    tokens = usage.set_scope(run, purpose)
    try:
        return fn()
    finally:
        usage.reset_scope(tokens)


# --- the hook -------------------------------------------------------------------------

def test_sync_completion_is_recorded_without_text(_uploads):
    client = _sync_client()
    response = _in_scope("run_1", "report", lambda: client.chat.completions.create(
        model="gpt-test", messages=_messages()))

    assert response.choices[0].message.content == SECRET_ANSWER
    assert _lines(_uploads, "run_1") == [
        {"purpose": "report", "model": "gpt-test", "input_tokens": 11, "output_tokens": 7}
    ]
    raw = (_uploads / "usage" / "run_1.jsonl").read_text()
    assert SECRET_PROMPT not in raw and SECRET_ANSWER not in raw


def test_async_completion_is_recorded(_uploads):
    client = _async_client()

    async def call():
        return await client.chat.completions.create(model="agent-model", messages=_messages())

    _in_scope("run-2", "simulation", lambda: asyncio.run(call()))
    assert _lines(_uploads, "run-2") == [
        {"purpose": "simulation", "model": "agent-model", "input_tokens": 11, "output_tokens": 7}
    ]


def test_beta_parse_path_is_recorded(_uploads):
    # CAMEL's structured-output path: client.beta.chat.completions.parse.
    client = _sync_client()
    _in_scope("run_3", "prepare", lambda: client.beta.chat.completions.parse(
        model="gpt-test", messages=_messages()))
    assert [line["purpose"] for line in _lines(_uploads, "run_3")] == ["prepare"]


def test_camel_model_enum_is_recorded_by_name(_uploads):
    from camel.types import ModelType

    _in_scope("run_enum", "simulation", lambda: _sync_client().chat.completions.create(
        model=ModelType.GPT_4O_MINI, messages=_messages()))
    assert _lines(_uploads, "run_enum")[0]["model"] == "gpt-4o-mini"


def test_call_without_scope_is_not_recorded(_uploads):
    _sync_client().chat.completions.create(model="gpt-test", messages=_messages())
    assert not (_uploads / "usage").exists()


def test_concurrent_writes_keep_whole_lines(_uploads):
    def write(i):
        usage.record("run_many", "prepare", f"model-{i % 3}", {"prompt_tokens": 1, "completion_tokens": 2})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write, range(200)))
    lines = _lines(_uploads, "run_many")
    assert len(lines) == 200
    assert sum(entry["calls"] for entry in usage.aggregate("run_many")) == 200


def test_install_is_idempotent(_uploads):
    assert usage.install()
    client = _sync_client()
    _in_scope("run_4", "other", lambda: client.chat.completions.create(
        model="m", messages=_messages()))
    assert len(_lines(_uploads, "run_4")) == 1


def test_write_failure_never_breaks_the_call(_uploads, monkeypatch):
    def broken_open(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(usage.os, "open", broken_open)
    client = _sync_client()
    response = _in_scope("run_5", "report", lambda: client.chat.completions.create(
        model="m", messages=_messages()))
    assert response.choices[0].message.content == SECRET_ANSWER


def test_provider_error_is_raised_and_not_recorded(_uploads):
    client = OpenAI(api_key="k", base_url="http://llm.test/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(
                        lambda request: httpx.Response(400, json={"error": {"message": "bad"}}))))
    with pytest.raises(Exception):
        _in_scope("run_6", "report", lambda: client.chat.completions.create(
            model="m", messages=_messages()))
    assert _lines(_uploads, "run_6") == []


def test_subprocess_scope_from_env(_uploads, monkeypatch):
    monkeypatch.setenv(usage.RUN_ENV, "run_sub")
    monkeypatch.setenv(usage.PURPOSE_ENV, "simulation")
    usage.install_from_env()
    client = _sync_client()

    def in_executor():
        # A worker thread with no copied context still records under the process scope.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(lambda: client.chat.completions.create(
                model="m", messages=_messages())).result()

    in_executor()
    assert [line["purpose"] for line in _lines(_uploads, "run_sub")] == ["simulation"]


def test_subprocess_env_with_invalid_run_records_nothing(_uploads, monkeypatch):
    monkeypatch.setenv(usage.RUN_ENV, "../etc/passwd")
    usage.install_from_env()
    assert usage.current_scope() is None


# --- scope ----------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("run_ABC-123", "run_ABC-123"),
    ("a" * 64, "a" * 64),
    ("a" * 65, None),
    ("", None),
    (None, None),
    ("../x", None),
    ("run 1", None),
    ("run\n1", None),
    ("rün", None),
])
def test_run_id_validation(value, expected):
    assert usage.valid_run_id(value) == expected


@pytest.mark.parametrize("endpoint, purpose", [
    ("graph.generate_ontology", "ontology"),
    ("graph.build_graph", "graph"),
    ("simulation.prepare_simulation", "prepare"),
    ("simulation.generate_profiles", "prepare"),
    ("simulation.create_simulation", "prepare"),
    ("simulation.start_simulation", "simulation"),
    ("simulation.interview_agent", "simulation"),
    ("report.generate_report", "report"),
    ("report.chat_with_report_agent", "report"),
    ("health", "other"),
    ("usage.get_usage", "other"),
    (None, "other"),
])
def test_purpose_mapping(endpoint, purpose):
    assert usage.purpose_for_endpoint(endpoint) == purpose


def _app():
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=TOKEN)
    seen = {}

    @app.route("/api/test/scope")
    def scope():
        seen["scope"] = usage.current_scope()
        return {"ok": True}

    @app.route("/api/test/thread")
    def thread():
        result = {}
        worker = threading.Thread(target=usage.bind_context(
            lambda: result.setdefault("scope", usage.current_scope())))
        worker.start()
        worker.join()
        seen["thread"] = result["scope"]
        return {"ok": True}

    return app, seen


def _auth(**extra):
    return {"Authorization": f"Bearer {TOKEN}", **extra}


def test_request_header_sets_scope_and_is_reset_after():
    app, seen = _app()
    client = app.test_client()
    client.get("/api/test/scope", headers=_auth(**{"X-MiroFish-Run": "run_7"}))
    assert seen["scope"] == ("run_7", "other")
    client.get("/api/test/scope", headers=_auth())
    assert seen["scope"] is None
    assert usage.current_scope() is None


def test_invalid_header_means_no_scope():
    app, seen = _app()
    app.test_client().get("/api/test/scope", headers=_auth(**{"X-MiroFish-Run": "bad id!"}))
    assert seen["scope"] is None


def test_scope_reaches_a_started_thread():
    app, seen = _app()
    app.test_client().get("/api/test/thread", headers=_auth(**{"X-MiroFish-Run": "run_8"}))
    assert seen["thread"] == ("run_8", "other")


def test_bound_function_runs_concurrently_in_executor():
    def work():
        return usage.current_scope()

    def submit_all():
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            bound = usage.bind_context(work)
            return [f.result() for f in [executor.submit(bound) for _ in range(8)]]

    assert _in_scope("run_9", "prepare", submit_all) == [("run_9", "prepare")] * 8


def test_cached_prompt_tokens_are_recorded_separately(_uploads):
    """With prompt caching, OpenAI-compatible proxies include cache reads and
    writes in prompt_tokens and reports them in prompt_tokens_details (cached_tokens;
    cache_write_tokens, mirrored as cache_creation_tokens)."""
    def handler(request):
        body = _completion_body(json.loads(request.content)["model"])
        body["usage"] = {
            "prompt_tokens": 1_000, "completion_tokens": 7, "total_tokens": 1_007,
            "prompt_tokens_details": {
                "cached_tokens": 600, "cache_write_tokens": 300, "cache_creation_tokens": 300,
                "text_tokens": 100,
            },
        }
        return httpx.Response(200, json=body)

    client = OpenAI(api_key="k", base_url="http://llm.test/v1",
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    _in_scope("run_cache", "simulation", lambda: client.chat.completions.create(
        model="m", messages=_messages()))
    assert _lines(_uploads, "run_cache") == [{
        "purpose": "simulation", "model": "m", "input_tokens": 1_000, "output_tokens": 7,
        "cache_read_tokens": 600, "cache_write_tokens": 300,
    }]


@pytest.mark.parametrize("usage_body,read,write", [
    # Anthropic-style top-level fields, when no details are given.
    ({"cache_read_input_tokens": 40, "cache_creation_input_tokens": 9}, 40, 9),
    # Only the Anthropic naming of the write field.
    ({"prompt_tokens_details": {"cached_tokens": 5, "cache_creation_tokens": 3}}, 5, 3),
    # Never more cached than the whole prompt.
    ({"prompt_tokens_details": {"cached_tokens": 90, "cache_write_tokens": 90}}, 90, 10),
    # Nothing cached: no cache keys at all (lines as before).
    ({"prompt_tokens_details": {"cached_tokens": 0}}, None, None),
])
def test_cache_fields_variants(_uploads, usage_body, read, write):
    usage.record("run_v", "simulation", "m", {"prompt_tokens": 100, "completion_tokens": 1,
                                              **usage_body})
    line = _lines(_uploads, "run_v")[0]
    assert line.get("cache_read_tokens") == read
    assert line.get("cache_write_tokens") == write


# --- aggregation and endpoints --------------------------------------------------------

def test_aggregation_by_purpose_and_model(_uploads):
    path = _uploads / "usage" / "run_agg.jsonl"
    path.parent.mkdir()
    rows = [
        {"purpose": "prepare", "model": "a", "input_tokens": 1, "output_tokens": 2},
        {"purpose": "prepare", "model": "a", "input_tokens": 3, "output_tokens": 4},
        {"purpose": "simulation", "model": "b", "input_tokens": 5, "output_tokens": 6},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n{\"purpose\": 1}\n")

    none_long = {
        "long_context_calls": 0, "long_context_input_tokens": 0, "long_context_output_tokens": 0,
        "cache_read_input_tokens": 0, "cache_write_input_tokens": 0,
        "long_context_cache_read_input_tokens": 0, "long_context_cache_write_input_tokens": 0,
    }
    assert usage.aggregate("run_agg") == [
        {"purpose": "prepare", "model": "a", "calls": 2, "input_tokens": 4, "output_tokens": 6,
         "max_input_tokens": 3, **none_long},
        {"purpose": "simulation", "model": "b", "calls": 1, "input_tokens": 5, "output_tokens": 6,
         "max_input_tokens": 5, **none_long},
    ]


def test_aggregation_counts_calls_over_the_long_context_step(_uploads):
    """Some providers bill a call whose prompt exceeds LONG_CONTEXT_INPUT_TOKENS at a higher
    rate, so the totals say how much of each (purpose, model) came from such calls
    (2026-11-20)."""
    path = _uploads / "usage" / "run_long.jsonl"
    path.parent.mkdir()
    rows = [
        {"purpose": "simulation", "model": "m", "input_tokens": 100_000, "output_tokens": 1},
        {"purpose": "simulation", "model": "m", "input_tokens": 100_001, "output_tokens": 7},
        {"purpose": "simulation", "model": "m", "input_tokens": 428_593, "output_tokens": 9},
        {"purpose": "simulation", "model": "m", "input_tokens": 20, "output_tokens": 2},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    assert usage.LONG_CONTEXT_INPUT_TOKENS == 100_000
    assert usage.aggregate("run_long") == [{
        "purpose": "simulation", "model": "m", "calls": 4,
        "input_tokens": 628_614, "output_tokens": 19, "max_input_tokens": 428_593,
        "long_context_calls": 2, "long_context_input_tokens": 528_594,
        "long_context_output_tokens": 16,
        "cache_read_input_tokens": 0, "cache_write_input_tokens": 0,
        "long_context_cache_read_input_tokens": 0, "long_context_cache_write_input_tokens": 0,
    }]


def test_aggregation_totals_cached_tokens_and_their_long_context_part(_uploads):
    """The long-context step counts the whole prompt, cached tokens included."""
    path = _uploads / "usage" / "run_c.jsonl"
    path.parent.mkdir()
    rows = [
        {"purpose": "simulation", "model": "m", "input_tokens": 30_000, "output_tokens": 5,
         "cache_read_tokens": 25_000, "cache_write_tokens": 4_000},
        {"purpose": "simulation", "model": "m", "input_tokens": 120_000, "output_tokens": 5,
         "cache_read_tokens": 90_000, "cache_write_tokens": 20_000},
        {"purpose": "simulation", "model": "m", "input_tokens": 10, "output_tokens": 1},
        # A damaged line's cache counts are not believed past its prompt.
        {"purpose": "simulation", "model": "m", "input_tokens": 50, "output_tokens": 1,
         "cache_read_tokens": 80, "cache_write_tokens": "x"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    [entry] = usage.aggregate("run_c")
    assert entry["calls"] == 4
    assert entry["cache_read_input_tokens"] == 25_000 + 90_000 + 50
    assert entry["cache_write_input_tokens"] == 4_000 + 20_000
    assert entry["long_context_calls"] == 1
    assert entry["long_context_input_tokens"] == 120_000
    assert entry["long_context_cache_read_input_tokens"] == 90_000
    assert entry["long_context_cache_write_input_tokens"] == 20_000


def test_get_and_delete_endpoints(_uploads):
    app, _ = _app()
    client = app.test_client()
    usage.record("run_api", "ontology", "gpt-test", {"prompt_tokens": 10, "completion_tokens": 3})
    usage.record("run_api", "ontology", "gpt-test", {"prompt_tokens": 1, "completion_tokens": 1})

    response = client.get("/api/usage/run_api", headers=_auth())
    assert response.status_code == 200
    assert response.get_json() == {"success": True, "data": {"run": "run_api", "entries": [
        {"purpose": "ontology", "model": "gpt-test", "calls": 2, "input_tokens": 11, "output_tokens": 4,
         "max_input_tokens": 10, "long_context_calls": 0, "long_context_input_tokens": 0,
         "long_context_output_tokens": 0, "cache_read_input_tokens": 0,
         "cache_write_input_tokens": 0, "long_context_cache_read_input_tokens": 0,
         "long_context_cache_write_input_tokens": 0},
    ], "zep": []}}

    assert client.delete("/api/usage/run_api", headers=_auth()).status_code == 200
    assert not os.path.exists(usage.usage_path("run_api"))
    assert client.delete("/api/usage/run_api", headers=_auth()).status_code == 200

    empty = client.get("/api/usage/run_api", headers=_auth()).get_json()
    assert empty == {"success": True, "data": {"run": "run_api", "entries": [], "zep": []}}


def test_calls_after_delete_are_dropped(_uploads):
    app, _ = _app()
    client = app.test_client()
    usage.record("run_late", "simulation", "m", {"prompt_tokens": 1, "completion_tokens": 1})
    assert client.delete("/api/usage/run_late", headers=_auth()).status_code == 200

    # A model call that lands after DELETE creates no orphan file.
    _in_scope("run_late", "simulation", lambda: _sync_client().chat.completions.create(
        model="m", messages=_messages()))
    assert not os.path.exists(usage.usage_path("run_late"))
    assert os.path.exists(usage.tombstone_path("run_late"))
    assert client.get("/api/usage/run_late", headers=_auth()).get_json() == {
        "success": True, "data": {"run": "run_late", "entries": [], "zep": []}}
    # Other runs still record.
    usage.record("run_other", "simulation", "m", {"prompt_tokens": 1, "completion_tokens": 1})
    assert len(_lines(_uploads, "run_other")) == 1


def test_delete_prunes_tombstones_older_than_seven_days(_uploads):
    usage.delete("run_old")
    usage.delete("run_recent")
    old = usage.tombstone_path("run_old")
    eight_days_ago = time.time() - 8 * 24 * 3600
    os.utime(old, (eight_days_ago, eight_days_ago))

    usage.delete("run_new")
    assert not os.path.exists(old)
    assert os.path.exists(usage.tombstone_path("run_recent"))
    assert os.path.exists(usage.tombstone_path("run_new"))


def test_deleting_again_refreshes_the_tombstone(_uploads):
    usage.delete("run_again")
    tombstone = usage.tombstone_path("run_again")
    os.utime(tombstone, (0, 0))
    usage.delete("run_again")
    assert os.path.getmtime(tombstone) > time.time() - 60


@pytest.mark.parametrize("method", ["get", "delete"])
def test_endpoints_reject_invalid_run_and_require_auth(method):
    app, _ = _app()
    client = app.test_client()
    bad = getattr(client, method)("/api/usage/" + "a" * 65, headers=_auth())
    assert bad.status_code == 400
    assert bad.get_json() == {"success": False, "error": "invalid run id"}
    assert getattr(client, method)("/api/usage/bad.id", headers=_auth()).status_code == 400
    assert getattr(client, method)("/api/usage/run_x").status_code == 401


# --- the simulation subprocess --------------------------------------------------------

def _start(monkeypatch, tmp_path, sim_id):
    sim_dir = tmp_path / sim_id
    sim_dir.mkdir()
    (sim_dir / "simulation_config.json").write_text(json.dumps({"time_config": {}}))
    launched = []

    class FakeProcess:
        pid = 4242

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        launched.append(kwargs["env"])
        return FakeProcess()

    class NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(runner_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(runner_module.threading, "Thread", NoThread)
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager, "get_updater", classmethod(lambda _c, _id: None)
    )
    registries = [value for name, value in vars(SimulationRunner).items()
                  if name.startswith("_") and isinstance(value, dict)]
    try:
        SimulationRunner.start_simulation(sim_id, platform="parallel", max_rounds=1)
    finally:
        for registry in registries:
            entry = registry.pop(sim_id, None)
            if hasattr(entry, "close") and hasattr(entry, "write"):
                entry.close()
    return launched[0]


def test_runner_passes_the_run_to_the_subprocess(tmp_path, monkeypatch):
    env = _in_scope("run_sim", "simulation", lambda: _start(monkeypatch, tmp_path, "sim_usage_1"))
    assert env[usage.RUN_ENV] == "run_sim"
    assert env[usage.PURPOSE_ENV] == "simulation"
    assert env[usage.DIR_ENV] == str(tmp_path / "usage")


def test_runner_without_scope_passes_no_run(tmp_path, monkeypatch):
    monkeypatch.setenv(usage.RUN_ENV, "stale_run")
    env = _start(monkeypatch, tmp_path, "sim_usage_2")
    assert usage.RUN_ENV not in env and usage.PURPOSE_ENV not in env
    assert usage.DIR_ENV not in env


def test_child_loads_the_recorder_without_the_app_logger(tmp_path):
    # What the simulation scripts do at startup, in a fresh interpreter.
    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import importlib.util, json, logging, os, sys\n"
        "spec = importlib.util.spec_from_file_location('mirofish_usage', "
        "os.path.join(sys.argv[1], 'app', 'utils', 'usage.py'))\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "mod.install_from_env()\n"
        "from openai.resources.chat.completions import Completions\n"
        "print(json.dumps({'app_imported': any(m == 'app' or m.startswith('app.') for m in sys.modules),\n"
        "  'mirofish_handlers': len(logging.getLogger('mirofish').handlers),\n"
        "  'scope': mod.current_scope(), 'dir': mod.usage_dir(),\n"
        "  'hooked': getattr(Completions.create, '_mirofish_usage', False)}))\n"
    )
    env = {**os.environ, usage.RUN_ENV: "run_child", usage.PURPOSE_ENV: "simulation",
           usage.DIR_ENV: str(tmp_path / "usage")}
    out = subprocess.run([sys.executable, "-c", code, backend], env=env, cwd=str(tmp_path),
                         capture_output=True, text=True, check=True).stdout
    result = json.loads(out.strip().splitlines()[-1])
    assert result == {"app_imported": False, "mirofish_handlers": 0,
                      "scope": ["run_child", "simulation"], "dir": str(tmp_path / "usage"),
                      "hooked": True}
