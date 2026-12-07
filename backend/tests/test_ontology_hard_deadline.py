"""The ontology limits are wall-clock limits. Added 2026-12-07 (Mirai app fork); see
MODIFICATIONS.md.

Two gaps in the first version (test_ontology_deadline.py):

- The SDK timeout applies to each read of the reply, so a provider that keeps sending
  bytes (keep-alive whitespace, a slow trickle) held a call past its limit.
- The request deadline was measured from the start of the view, so time the request spent
  waiting for a free server thread was not counted.

No test here makes a network call: the HTTP transport and the clock are fakes.
"""

import io
import os
import runpy
import threading
import time
from collections import deque
from types import SimpleNamespace

import httpx
import openai
import pytest
from gunicorn.util import load_class
from gunicorn.workers.gthread import ThreadWorker

from app import create_app
from app.api import graph as graph_api
from app.models.project import ProjectManager
from app.utils.llm_client import LLMClient
from app.utils.llm_limits import DEFAULT_LLM_TIMEOUT_SECONDS, DEFAULT_ONTOLOGY_DEADLINE_SECONDS

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    return clock


class Runaway(Exception):
    """The fake provider gives up: the client read far past every limit."""


class EndlessBody(httpx.SyncByteStream):
    """A reply that sends one keep-alive byte per fake second and never ends."""

    def __init__(self, clock, give_up_at):
        self.clock = clock
        self.give_up_at = give_up_at
        self.chunks = 0
        self.closed = False

    def __iter__(self):
        while True:
            if self.clock.now >= self.give_up_at:
                raise Runaway("the client kept reading past every limit")
            self.clock.now += 1.0
            self.chunks += 1
            yield b" "

    def close(self):
        self.closed = True


def test_a_provider_that_sends_bytes_forever_is_cut_at_the_call_limit(clock, monkeypatch):
    start = clock.now
    body = EndlessBody(clock, give_up_at=start + 10_000)
    sent = []

    def handle_request(self, request):
        sent.append(request)
        return httpx.Response(200, headers={"content-type": "application/json"}, stream=body)

    # Every HTTP transport the SDK could build answers from the fake; nothing leaves the
    # process.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    client = LLMClient(
        api_key="k", base_url="http://llm.invalid/v1", model="m", timeout=180, max_retries=0
    )

    with pytest.raises(openai.APITimeoutError):
        client.chat_json(
            messages=[{"role": "user", "content": "x"}],
            max_tokens=None,
            deadline=start + DEFAULT_ONTOLOGY_DEADLINE_SECONDS,
        )

    assert len(sent) == 1
    # Cut at the per-call limit (180 s < 540 s left), not when the provider stopped.
    assert clock.now - start <= DEFAULT_LLM_TIMEOUT_SECONDS + 1
    assert body.closed


def test_the_call_limit_is_the_time_left_when_less_than_the_per_call_limit(clock, monkeypatch):
    start = clock.now
    body = EndlessBody(clock, give_up_at=start + 10_000)
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda self, request: httpx.Response(200, stream=body),
    )
    client = LLMClient(
        api_key="k", base_url="http://llm.invalid/v1", model="m", timeout=180, max_retries=0
    )

    with pytest.raises(openai.APITimeoutError):
        client.chat_json(messages=[{"role": "user", "content": "x"}], deadline=start + 40)

    assert 40 <= clock.now - start <= 41


def test_a_call_that_hangs_is_abandoned_at_its_wall_clock_limit(monkeypatch):
    """A connection that stalls past the SDK's own timeouts: the caller still gets its
    answer when the call limit passes (real time, kept short)."""
    release = threading.Event()

    class HangingCompletions:
        def create(self, **kwargs):
            release.wait(30)
            raise AssertionError("should have been abandoned")

    class HangingOpenAI:
        chat = SimpleNamespace(completions=HangingCompletions())

        def with_options(self, *, timeout):
            return self

    client = object.__new__(LLMClient)
    client.model = "m"
    client.client = HangingOpenAI()
    client.timeout = 0.3
    started = time.monotonic()
    try:
        with pytest.raises(openai.APITimeoutError):
            client.chat_json(
                messages=[{"role": "user", "content": "x"}], deadline=time.monotonic() + 60
            )
        assert time.monotonic() - started < 5
    finally:
        release.set()


def test_the_call_keeps_the_callers_context(monkeypatch):
    """Usage recording and the run id on log lines are context variables: the call made
    under the wall-clock limit must still see them."""
    import contextvars

    marker = contextvars.ContextVar("marker", default=None)
    seen = []

    class Completions:
        def create(self, **kwargs):
            seen.append(marker.get())
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"a": 1}'))]
            )

    class Fake:
        chat = SimpleNamespace(completions=Completions())

        def with_options(self, *, timeout):
            return self

    client = object.__new__(LLMClient)
    client.model = "m"
    client.client = Fake()
    client.timeout = 180.0
    token = marker.set("run-1")
    try:
        assert client.chat_json(
            messages=[{"role": "user", "content": "x"}], deadline=time.monotonic() + 60
        ) == {"a": 1}
    finally:
        marker.reset(token)
    assert seen == ["run-1"]


# --- (b) time spent waiting for a server thread counts --------------------------------


class QueuedPool:
    """A thread pool with no free thread: work waits until the test runs it."""

    def __init__(self):
        self.waiting = []

    def submit(self, fn, *args):
        self.waiting.append((fn, args))
        return SimpleNamespace(add_done_callback=lambda callback: None)


class FakeConn:
    def init(self):
        pass


def _configured_worker_class():
    settings = runpy.run_path(os.path.join(BACKEND, "gunicorn.conf.py"))
    return load_class(settings["worker_class"], section="gunicorn.workers")


def test_queue_time_counts_toward_the_ontology_deadline(clock, tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINE_ONTOLOGY_DEADLINE_SECONDS", raising=False)
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    seen = {}

    class RecordingGenerator:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return {"entity_types": [], "edge_types": [], "analysis_summary": ""}

    monkeypatch.setattr(graph_api, "OntologyGenerator", RecordingGenerator)
    app = create_app()
    app.config.update(TESTING=True)

    def serve(worker, conn):
        # Stands in for gunicorn parsing the request and calling the app on this thread.
        app.test_client().post(
            "/api/graph/ontology/generate",
            data={
                "simulation_requirement": "Simulate the discussion.",
                "files": (io.BytesIO(b"A short source document."), "source.md"),
            },
            content_type="multipart/form-data",
        )
        return (False, conn)

    monkeypatch.setattr(ThreadWorker, "handle", serve)
    worker = object.__new__(_configured_worker_class())
    worker.tpool = QueuedPool()
    worker.futures = deque()

    accepted = clock.now
    worker.enqueue_req(FakeConn())
    clock.now += 120  # every server thread is busy for two minutes
    fn, args = worker.tpool.waiting.pop()
    fn(*args)

    assert seen["deadline"] == accepted + DEFAULT_ONTOLOGY_DEADLINE_SECONDS


def test_without_a_queue_stamp_the_deadline_runs_from_the_view_start(clock, tmp_path, monkeypatch):
    """The dev server and the test client have no worker stamp: the view start is used."""
    monkeypatch.delenv("ENGINE_ONTOLOGY_DEADLINE_SECONDS", raising=False)
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    seen = {}

    class RecordingGenerator:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return {"entity_types": [], "edge_types": [], "analysis_summary": ""}

    monkeypatch.setattr(graph_api, "OntologyGenerator", RecordingGenerator)
    app = create_app()
    app.config.update(TESTING=True)
    app.test_client().post(
        "/api/graph/ontology/generate",
        data={
            "simulation_requirement": "Simulate the discussion.",
            "files": (io.BytesIO(b"A short source document."), "source.md"),
        },
        content_type="multipart/form-data",
    )
    assert seen["deadline"] == clock.now + DEFAULT_ONTOLOGY_DEADLINE_SECONDS
