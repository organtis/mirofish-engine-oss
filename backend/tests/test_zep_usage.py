"""Per-run graph memory (Zep) usage accounting (Mirai app fork). Added 2026-11-27; see
MODIFICATIONS.md.

Zep is faked: plain fake clients for the wrapper, and the real zep-cloud SDK over an httpx
mock transport for the end-to-end path. No request leaves the process.
"""

import json
from types import SimpleNamespace

import httpx
import pytest
from zep_cloud import BatchAddItem, EpisodeData
from zep_cloud.client import Zep
from zep_cloud.core.api_error import ApiError as ZepApiError

from app import create_app
from app.config import Config
from app.utils import usage, zep

TOKEN = "t" * 40
SECRET_TEXT = "EPISODE-TEXT-must-never-be-stored"
SECRET_QUERY = "QUERY-TEXT-must-never-be-stored"


@pytest.fixture(autouse=True)
def _uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", str(tmp_path))
    monkeypatch.setattr(usage, "_process_scope", None)
    monkeypatch.delenv(usage.DIR_ENV, raising=False)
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


# --- the episode credit rule ----------------------------------------------------------

@pytest.mark.parametrize("size, credits", [
    (0, 1), (1, 1), (350, 1), (351, 2), (640, 2), (700, 2), (701, 3), (1200, 4),
])
def test_episode_credits_per_started_block(size, credits):
    assert usage.zep_episode_credits(size) == credits


def test_bool_and_negative_sizes_count_as_empty_episodes(_uploads):
    _in_scope("run_z", "graph", lambda: usage.record_zep("episode", [True, -5, 400]))

    assert _lines(_uploads, "run_z") == [{
        "kind": "zep", "purpose": "graph", "operation": "episode",
        "episodes": 3, "data_bytes": 400, "episode_credits": 4,
    }]


def test_episode_size_is_counted_in_utf8_bytes():
    assert usage.zep_data_bytes("abc") == 3
    assert usage.zep_data_bytes("ü") == 2
    assert usage.zep_data_bytes(None) == 0
    assert usage.zep_data_bytes(123) == 0


# --- recording ------------------------------------------------------------------------

def test_episodes_are_recorded_with_size_and_credits(_uploads):
    _in_scope("run_z", "graph", lambda: usage.record_zep("episode", [100, 351]))

    assert _lines(_uploads, "run_z") == [{
        "kind": "zep", "purpose": "graph", "operation": "episode",
        "episodes": 2, "data_bytes": 451, "episode_credits": 3,
    }]


def test_search_is_recorded_as_one_call(_uploads):
    _in_scope("run_z", "report", lambda: usage.record_zep("search"))

    assert _lines(_uploads, "run_z") == [{
        "kind": "zep", "purpose": "report", "operation": "search",
        "episodes": 0, "data_bytes": 0, "episode_credits": 0,
    }]


def test_nothing_is_recorded_without_a_run(_uploads):
    usage.record_zep("episode", [10])
    assert not (_uploads / "usage").exists()


def test_unknown_operation_is_not_recorded(_uploads):
    _in_scope("run_z", "graph", lambda: usage.record_zep("delete_everything", [10]))
    assert _lines(_uploads, "run_z") == []


def test_zep_lines_after_delete_are_dropped(_uploads):
    usage.delete("run_z")
    _in_scope("run_z", "graph", lambda: usage.record_zep("episode", [10]))
    assert _lines(_uploads, "run_z") == []


def test_zep_recording_failure_never_raises(_uploads, monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(usage.os, "open", broken)
    _in_scope("run_z", "graph", lambda: usage.record_zep("episode", [10]))


# --- aggregation ----------------------------------------------------------------------

def test_llm_totals_ignore_zep_lines_and_zep_totals_ignore_llm_lines(_uploads):
    path = _uploads / "usage" / "run_mix.jsonl"
    path.parent.mkdir()
    rows = [
        {"purpose": "graph", "model": "m", "input_tokens": 5, "output_tokens": 1},
        {"kind": "zep", "purpose": "graph", "operation": "episode",
         "episodes": 2, "data_bytes": 451, "episode_credits": 3},
        {"kind": "zep", "purpose": "graph", "operation": "episode",
         "episodes": 1, "data_bytes": 20, "episode_credits": 1},
        {"kind": "zep", "purpose": "report", "operation": "search",
         "episodes": 0, "data_bytes": 0, "episode_credits": 0},
        # A zep line that also looks like an LLM line is still only a zep line.
        {"kind": "zep", "purpose": "simulation", "operation": "episode", "model": "x",
         "input_tokens": 9, "output_tokens": 9, "episodes": 1, "data_bytes": 400,
         "episode_credits": 2},
    ]
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
        + "not json\n"
        + json.dumps({"kind": "zep", "purpose": "graph"}) + "\n"
        + json.dumps({"kind": "zep", "purpose": "graph", "operation": "episode",
                      "episodes": "two"}) + "\n"
    )

    llm = usage.aggregate("run_mix")
    assert [(e["purpose"], e["model"], e["calls"]) for e in llm] == [("graph", "m", 1)]

    assert usage.aggregate_zep("run_mix") == [
        {"purpose": "graph", "operation": "episode", "calls": 2,
         "episodes": 3, "data_bytes": 471, "episode_credits": 4},
        {"purpose": "report", "operation": "search", "calls": 1,
         "episodes": 0, "data_bytes": 0, "episode_credits": 0},
        {"purpose": "simulation", "operation": "episode", "calls": 1,
         "episodes": 1, "data_bytes": 400, "episode_credits": 2},
    ]


def test_zep_totals_of_a_run_without_file_are_empty(_uploads):
    assert usage.aggregate_zep("run_none") == []


def test_usage_endpoint_returns_zep_totals_beside_llm_entries(_uploads):
    _in_scope("run_api", "graph", lambda: usage.record_zep("episode", [10]))
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=TOKEN)
    client = app.test_client()

    response = client.get("/api/usage/run_api", headers={"Authorization": f"Bearer {TOKEN}"})

    data = response.get_json()["data"]
    assert data["entries"] == []
    assert data["zep"] == [{
        "purpose": "graph", "operation": "episode", "calls": 1,
        "episodes": 1, "data_bytes": 10, "episode_credits": 1,
    }]


# --- the client wrapper (fake clients) ------------------------------------------------

class _FakeGraph:
    def __init__(self, fail=None):
        self.fail = fail
        self.calls = []

    def add(self, *, data, type, graph_id=None):
        self.calls.append(("add", data))
        if self.fail:
            raise self.fail
        return SimpleNamespace(uuid_="ep-1")

    def add_batch(self, *, episodes, graph_id=None):
        self.calls.append(("add_batch", len(episodes)))
        return [SimpleNamespace(uuid_=f"ep-{i}") for i in range(len(episodes))]

    def search(self, *, graph_id, query, limit=10, scope="edges"):
        self.calls.append(("search", query))
        if self.fail:
            raise self.fail
        return SimpleNamespace(edges=[], nodes=[])

    def get(self, graph_id):
        return SimpleNamespace(graph_id=graph_id)


class _FakeBatch:
    def __init__(self):
        self.calls = []

    def add(self, batch_id, *, items):
        self.calls.append(("add", batch_id, len(items)))
        return [SimpleNamespace(sequence_index=i) for i in range(len(items))]

    def create(self, **_kwargs):
        return SimpleNamespace(batch_id="b-1")


def _fake_client(fail=None):
    return SimpleNamespace(graph=_FakeGraph(fail), batch=_FakeBatch())


def test_graph_add_records_one_episode_without_its_text(_uploads):
    client = zep.instrument_zep_client(_fake_client())

    result = _in_scope("run_c", "simulation", lambda: client.graph.add(
        graph_id="g", type="text", data=SECRET_TEXT))

    assert result.uuid_ == "ep-1"
    assert _lines(_uploads, "run_c") == [{
        "kind": "zep", "purpose": "simulation", "operation": "episode",
        "episodes": 1, "data_bytes": len(SECRET_TEXT), "episode_credits": 1,
    }]
    raw = (_uploads / "usage" / "run_c.jsonl").read_text()
    assert SECRET_TEXT not in raw


def test_batch_add_alone_is_not_recorded(_uploads):
    """Batch items are counted when the batch is processed (graph builder), not when a
    draft is filled."""
    client = zep.instrument_zep_client(_fake_client())
    item = BatchAddItem(type="graph_episode", graph_id="g", data="a" * 351, data_type="text")

    details = _in_scope("run_c", "graph", lambda: client.batch.add("b-1", items=[item]))

    assert len(details) == 1
    assert _lines(_uploads, "run_c") == []


def test_deprecated_add_batch_records_each_episode(_uploads):
    client = zep.instrument_zep_client(_fake_client())
    episodes = [EpisodeData(data="x" * 700, type="text"), EpisodeData(data="y", type="text")]

    _in_scope("run_c", "graph", lambda: client.graph.add_batch(graph_id="g", episodes=episodes))

    assert _lines(_uploads, "run_c") == [{
        "kind": "zep", "purpose": "graph", "operation": "episode",
        "episodes": 2, "data_bytes": 701, "episode_credits": 3,
    }]


def test_search_records_a_search_without_the_query(_uploads):
    client = zep.instrument_zep_client(_fake_client())

    _in_scope("run_c", "report", lambda: client.graph.search(graph_id="g", query=SECRET_QUERY))

    assert _lines(_uploads, "run_c") == [{
        "kind": "zep", "purpose": "report", "operation": "search",
        "episodes": 0, "data_bytes": 0, "episode_credits": 0,
    }]
    assert SECRET_QUERY not in (_uploads / "usage" / "run_c.jsonl").read_text()


def test_failed_calls_raise_unchanged_and_are_not_recorded(_uploads):
    error = ZepApiError(status_code=500, body={"message": "boom"})
    client = zep.instrument_zep_client(_fake_client(fail=error))

    with pytest.raises(ZepApiError) as raised:
        _in_scope("run_c", "graph", lambda: client.graph.add(graph_id="g", type="text", data="x"))
    with pytest.raises(ZepApiError):
        _in_scope("run_c", "graph", lambda: client.graph.search(graph_id="g", query="q"))

    assert raised.value is error
    assert _lines(_uploads, "run_c") == []


def test_recording_error_never_reaches_the_caller(_uploads, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("recorder broken")

    monkeypatch.setattr(usage, "record_zep", broken)
    monkeypatch.setattr(usage, "zep_data_bytes", broken)
    client = zep.instrument_zep_client(_fake_client())

    def calls():
        assert client.graph.add(graph_id="g", type="text", data="x").uuid_ == "ep-1"
        assert client.graph.search(graph_id="g", query="q").edges == []

    _in_scope("run_c", "graph", calls)


def test_other_calls_pass_through_unrecorded(_uploads):
    client = zep.instrument_zep_client(_fake_client())

    assert _in_scope("run_c", "graph", lambda: client.graph.get("g")).graph_id == "g"
    assert _in_scope("run_c", "graph", lambda: client.batch.create()).batch_id == "b-1"
    assert _lines(_uploads, "run_c") == []


def test_instrumenting_twice_records_once(_uploads):
    client = _fake_client()
    zep.instrument_zep_client(client)
    zep.instrument_zep_client(client)

    _in_scope("run_c", "graph", lambda: client.graph.add(graph_id="g", type="text", data="x"))

    assert len(_lines(_uploads, "run_c")) == 1
    assert client.graph.calls == [("add", "x")]


def test_keyword_catch_all_methods_still_give_sizes(_uploads):
    client = zep.instrument_zep_client(SimpleNamespace(graph=SimpleNamespace(
        add=lambda **_kwargs: SimpleNamespace(uuid_="ep-1"))))

    _in_scope("run_c", "graph", lambda: client.graph.add(graph_id="g", data="x" * 351))

    assert _lines(_uploads, "run_c")[0]["data_bytes"] == 351


def test_positional_arguments_still_give_sizes(_uploads):
    class PositionalGraph:
        def add(self, data, type="text", graph_id=None):
            return SimpleNamespace(uuid_="ep-1")

        def add_batch(self, episodes, graph_id=None):
            return []

    client = zep.instrument_zep_client(SimpleNamespace(graph=PositionalGraph()))

    def calls():
        client.graph.add("x" * 351, "text", "g")
        client.graph.add_batch([EpisodeData(data="y" * 10, type="text")], "g")

    _in_scope("run_c", "graph", calls)

    assert [(line["data_bytes"], line["episode_credits"]) for line in _lines(_uploads, "run_c")] \
        == [(351, 2), (10, 1)]


def test_add_without_text_logs_at_debug(_uploads, monkeypatch):
    messages = []
    monkeypatch.setattr(zep.logger, "debug", lambda message, *args: messages.append(message % args))
    client = zep.instrument_zep_client(_fake_client())

    _in_scope("run_c", "graph", lambda: client.graph.add(graph_id="g", type="text", data=None))

    assert any("no episode size" in message for message in messages)
    assert _lines(_uploads, "run_c")[0]["data_bytes"] == 0


def test_coroutine_methods_are_wrapped_as_coroutines(_uploads):
    import asyncio
    import inspect

    class AsyncGraph:
        async def add(self, *, data, type="text", graph_id=None):
            return SimpleNamespace(uuid_="ep-1")

        async def search(self, *, graph_id, query):
            return SimpleNamespace(edges=[])

    client = zep.instrument_zep_client(SimpleNamespace(graph=AsyncGraph()))
    assert inspect.iscoroutinefunction(client.graph.add)

    async def calls():
        assert (await client.graph.add(graph_id="g", data="x" * 400)).uuid_ == "ep-1"
        await client.graph.search(graph_id="g", query="q")

    _in_scope("run_c", "graph", lambda: asyncio.run(calls()))

    assert [(line["operation"], line["episode_credits"]) for line in _lines(_uploads, "run_c")] \
        == [("episode", 2), ("search", 0)]


def test_client_without_graph_or_batch_is_returned_unchanged():
    client = SimpleNamespace(kwargs={})
    assert zep.instrument_zep_client(client) is client


def test_shared_client_is_instrumented(monkeypatch, _uploads):
    monkeypatch.delenv("ZEP_API_URL", raising=False)
    monkeypatch.setattr(zep, "Zep", lambda **_kwargs: _fake_client())
    zep.clear_zep_client_cache()
    try:
        client = zep.get_zep_client("test-key")
        _in_scope("run_c", "graph", lambda: client.graph.search(graph_id="g", query="q"))
    finally:
        zep.clear_zep_client_cache()

    assert [line["operation"] for line in _lines(_uploads, "run_c")] == ["search"]


# --- the real SDK over a mock transport -----------------------------------------------

def _sdk_handler(request):
    path = request.url.path
    if path.endswith("/graph") and request.method == "POST":
        return httpx.Response(200, json={
            "uuid": "ep-1", "content": "stored", "created_at": "2026-11-27T00:00:00Z",
        })
    if path.endswith("/graph/search"):
        return httpx.Response(200, json={"edges": [], "nodes": []})
    if path.endswith("/batches/b-1/items"):
        body = json.loads(request.content)
        return httpx.Response(200, json=[
            {"sequence_index": i, "type": "graph_episode", "status": "pending"}
            for i in range(len(body["items"]))
        ])
    return httpx.Response(404, json={"message": f"unexpected {request.method} {path}"})


def test_real_sdk_calls_are_recorded(_uploads):
    client = zep.instrument_zep_client(Zep(
        api_key="k",
        base_url="http://zep.test/api/v2",
        httpx_client=httpx.Client(transport=httpx.MockTransport(_sdk_handler)),
    ))
    item = BatchAddItem(type="graph_episode", graph_id="g", data="d" * 400, data_type="text")

    def calls():
        assert client.graph.add(graph_id="g", type="text", data=SECRET_TEXT).uuid_ == "ep-1"
        client.graph.search(graph_id="g", query=SECRET_QUERY, limit=5, scope="edges")
        assert len(client.batch.add("b-1", items=[item])) == 1  # counted at process

    _in_scope("run_sdk", "graph", calls)

    assert usage.aggregate_zep("run_sdk") == [
        {"purpose": "graph", "operation": "episode", "calls": 1,
         "episodes": 1, "data_bytes": len(SECRET_TEXT), "episode_credits": 1},
        {"purpose": "graph", "operation": "search", "calls": 1,
         "episodes": 0, "data_bytes": 0, "episode_credits": 0},
    ]


# --- batch ingestion in the graph builder ---------------------------------------------

class _BuilderBatch:
    """A fake Batch API. `add_error`: raised by add (the items are still accepted).
    `process_error` / `status_after`: process fails, and batch.get then reports that."""

    def __init__(self, add_error=None, process_error=None, status_after="queued"):
        self.add_error = add_error
        self.process_error = process_error
        self.status_after = status_after
        self.accepted = []

    def create(self, **_kwargs):
        return SimpleNamespace(batch_id="batch-1")

    def add(self, *, batch_id, items):
        start = len(self.accepted)
        self.accepted.extend(items)
        if self.add_error:
            raise self.add_error
        return [SimpleNamespace(sequence_index=start + i, episode_uuid=f"ep-{start + i}")
                for i in range(len(items))]

    def list_items(self, **_kwargs):
        return SimpleNamespace(items=[
            SimpleNamespace(sequence_index=i, episode_uuid=f"ep-{i}")
            for i in range(len(self.accepted))
        ], next_cursor=None)

    def process(self, **_kwargs):
        if self.process_error:
            raise self.process_error
        return SimpleNamespace(status="queued")

    def get(self, **_kwargs):
        return SimpleNamespace(status=self.status_after)


def _builder(batch):
    from app.services.graph_builder import GraphBuilderService

    builder = object.__new__(GraphBuilderService)
    builder.client = zep.instrument_zep_client(SimpleNamespace(batch=batch))
    return builder


def test_processed_batch_records_its_items(_uploads):
    builder = _builder(_BuilderBatch())

    _in_scope("run_b", "graph", lambda: builder.add_text_batches(
        "g", ["a" * 351, "b" * 10, "c" * 5], batch_size=2))

    assert _lines(_uploads, "run_b") == [{
        "kind": "zep", "purpose": "graph", "operation": "episode",
        "episodes": 3, "data_bytes": 366, "episode_credits": 4,
    }]


def test_items_recovered_after_a_retryable_add_error_are_recorded(_uploads, monkeypatch):
    from app.services import graph_builder as graph_builder_module

    monkeypatch.setattr(graph_builder_module.time, "sleep", lambda _seconds: None)
    error = ZepApiError(status_code=503, body={"message": "unavailable"})
    builder = _builder(_BuilderBatch(add_error=error))

    submission = _in_scope("run_b", "graph", lambda: builder.add_text_batches(
        "g", ["a" * 400, "b" * 10]))

    assert submission.item_count == 2
    assert _lines(_uploads, "run_b") == [{
        "kind": "zep", "purpose": "graph", "operation": "episode",
        "episodes": 2, "data_bytes": 410, "episode_credits": 3,
    }]


def test_process_confirmed_by_reconciliation_records_the_items(_uploads):
    builder = _builder(_BuilderBatch(process_error=TimeoutError("lost"), status_after="queued"))

    _in_scope("run_b", "graph", lambda: builder.add_text_batches("g", ["a" * 10]))

    assert [line["episodes"] for line in _lines(_uploads, "run_b")] == [1]


@pytest.mark.parametrize("status", ["draft", None])
def test_unprocessed_draft_is_not_recorded(_uploads, status):
    builder = _builder(_BuilderBatch(process_error=TimeoutError("lost"), status_after=status))

    with pytest.raises(RuntimeError):
        _in_scope("run_b", "graph", lambda: builder.add_text_batches("g", ["a" * 10]))

    assert _lines(_uploads, "run_b") == []


def test_invalid_batch_is_not_recorded(_uploads):
    """An invalid batch never starts processing; the builder's wait reports it later."""
    builder = _builder(_BuilderBatch(process_error=TimeoutError("lost"), status_after="invalid"))

    _in_scope("run_b", "graph", lambda: builder.add_text_batches("g", ["a" * 10]))

    assert _lines(_uploads, "run_b") == []


def test_unconfirmed_add_is_not_recorded(_uploads, monkeypatch):
    from app.services import graph_builder as graph_builder_module

    monkeypatch.setattr(graph_builder_module.time, "sleep", lambda _seconds: None)
    batch = _BuilderBatch(add_error=ZepApiError(status_code=503, body={}))
    batch.list_items = lambda **_kwargs: SimpleNamespace(items=[], next_cursor=None)
    builder = _builder(batch)

    with pytest.raises(RuntimeError):
        _in_scope("run_b", "graph", lambda: builder.add_text_batches("g", ["a" * 10]))

    assert _lines(_uploads, "run_b") == []


# --- simulation memory updates ----------------------------------------------------------

def test_memory_updater_records_under_the_run_that_started_it(_uploads, monkeypatch):
    from app.services import zep_graph_memory_updater as updater_module
    from app.services.zep_graph_memory_updater import AgentActivity, ZepGraphMemoryUpdater

    client = zep.instrument_zep_client(SimpleNamespace(graph=SimpleNamespace(
        add=lambda **_kwargs: SimpleNamespace(uuid_="ep-1"),
        episode=SimpleNamespace(get=lambda **_kwargs: SimpleNamespace(processed=True)),
    )))
    monkeypatch.setattr(updater_module, "get_zep_client", lambda _key: client)
    updater = ZepGraphMemoryUpdater("graph-1", api_key="k", simulation_id="sim-1")
    updater.SEND_INTERVAL = 0

    _in_scope("run_sim", "simulation", updater.start)
    # Activities arrive and the updater stops outside the request that started it.
    updater.add_activity(AgentActivity(
        platform="twitter", agent_id=1, agent_name="Agent 1", action_type="CREATE_POST",
        action_args={"content": SECRET_TEXT}, round_num=1,
        timestamp="2026-07-22T12:00:00+08:00",
    ))
    updater.stop()

    lines = _lines(_uploads, "run_sim")
    assert [(line["purpose"], line["operation"], line["episodes"]) for line in lines] \
        == [("simulation", "episode", 1)]
    assert lines[0]["data_bytes"] > 0
    assert SECRET_TEXT not in (_uploads / "usage" / "run_sim.jsonl").read_text()
