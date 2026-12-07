"""The ontology request ends before the caller gives up on it. Added 2026-11-29 (Mirai
app fork); see MODIFICATIONS.md.

The calling service waits 660 s for POST /api/graph/ontology/generate, then retries and may
replace a project still at `created`. gunicorn's gthread worker never kills a slow request
and the OpenAI SDK's defaults allow 600 s per call plus 2 retries, so the engine bounds the
step itself: each LLM call has ENGINE_LLM_TIMEOUT_SECONDS (default 180) and no SDK retries,
and the whole request has ENGINE_ONTOLOGY_DEADLINE_SECONDS (default 540) from its start.
"""

import io
from types import SimpleNamespace

import pytest

from app import create_app
from app.api import graph as graph_api
from app.models.project import ProjectManager, ProjectStatus
from app.services import ontology_generator as ontology_module
from app.services.ontology_generator import OntologyGenerator
from app.utils import llm_client as llm_module
from app.utils import llm_limits
from app.utils.llm_client import LLMClient, LLMResponseError


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def _response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))]
    )


class FakeOpenAI:
    """Records the timeout each request is sent with; `advance` moves the clock per call."""

    def __init__(self, results, clock, advance=0.0, timeout=None):
        self.results = list(results)
        self.clock = clock
        self.advance = advance
        self.timeout = timeout
        self.sent_timeouts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def with_options(self, *, timeout):
        copy = FakeOpenAI.__new__(FakeOpenAI)
        copy.__dict__ = dict(self.__dict__)
        copy.timeout = timeout
        copy.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: self._create(_t=timeout, **kw)))
        return copy

    def _create(self, _t=None, **kwargs):
        self.sent_timeouts.append(_t if _t is not None else self.timeout)
        self.clock.now += self.advance
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _client(fake, timeout=180.0):
    client = object.__new__(LLMClient)
    client.model = "compatible-model"
    client.client = fake
    client.timeout = timeout
    return client


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(llm_module.time, "monotonic", clock)
    return clock


def test_the_client_passes_its_timeout_and_retries_to_the_sdk(monkeypatch):
    seen = {}

    class RecordingOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(llm_module, "OpenAI", RecordingOpenAI)
    LLMClient(api_key="k", base_url="http://llm", model="m", timeout=120, max_retries=0)
    assert seen["timeout"] == 120
    assert seen["max_retries"] == 0

    seen.clear()
    LLMClient(api_key="k", base_url="http://llm", model="m")
    assert "timeout" not in seen and "max_retries" not in seen  # SDK defaults, as before


def test_the_ontology_client_has_a_timeout_and_no_sdk_retries(monkeypatch):
    seen = {}

    class RecordingOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(llm_module, "OpenAI", RecordingOpenAI)
    monkeypatch.setattr(ontology_module.Config, "LLM_API_KEY", "k")
    monkeypatch.delenv("ENGINE_LLM_TIMEOUT_SECONDS", raising=False)
    OntologyGenerator()
    assert seen["timeout"] == 180
    assert seen["max_retries"] == 0

    monkeypatch.setenv("ENGINE_LLM_TIMEOUT_SECONDS", "90")
    OntologyGenerator()
    assert seen["timeout"] == 90


@pytest.mark.parametrize("raw", ["", "abc", "0", "-5", "nan", "inf"])
def test_bad_settings_fall_back_to_the_defaults(monkeypatch, raw):
    monkeypatch.setenv("ENGINE_LLM_TIMEOUT_SECONDS", raw)
    monkeypatch.setenv("ENGINE_ONTOLOGY_DEADLINE_SECONDS", raw)
    assert llm_limits.llm_timeout_seconds() == 180
    assert llm_limits.ontology_deadline_seconds() == 540


def test_each_call_gets_at_most_the_time_left(clock):
    fake = FakeOpenAI([_response('{"a": 1'), _response('{"a": 1}')], clock, advance=100.0)
    result = _client(fake).chat_json(
        messages=[{"role": "user", "content": "x"}], max_attempts=2, deadline=clock.now + 250
    )
    assert result == {"a": 1}
    # First call: the client timeout (180 < 250). Second: only 150 s are left.
    assert fake.sent_timeouts == [180.0, 150.0]


def test_no_call_starts_once_the_deadline_has_passed(clock):
    fake = FakeOpenAI([_response('{"a": 1'), _response('{"a": 1}')], clock, advance=300.0)
    with pytest.raises(LLMResponseError, match="ran out of time"):
        _client(fake).chat_json(
            messages=[{"role": "user", "content": "x"}], max_attempts=2, deadline=clock.now + 250
        )
    assert len(fake.sent_timeouts) == 1


def test_without_a_deadline_requests_are_sent_as_before(clock):
    sequence = SimpleNamespace(calls=[])

    def create(**kwargs):
        sequence.calls.append(kwargs)
        return _response('{"a": 1}')

    client = object.__new__(LLMClient)
    client.model = "compatible-model"
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert client.chat_json(messages=[{"role": "user", "content": "x"}]) == {"a": 1}
    assert len(sequence.calls) == 1


def _post_ontology(client):
    return client.post(
        "/api/graph/ontology/generate",
        data={
            "simulation_requirement": "Simulate the discussion.",
            "files": (io.BytesIO(b"A short source document."), "source.md"),
        },
        content_type="multipart/form-data",
    )


def test_the_route_gives_the_generator_a_deadline_from_the_request_start(tmp_path, monkeypatch):
    clock = Clock(5000.0)
    monkeypatch.setattr(graph_api.time, "monotonic", clock)
    monkeypatch.delenv("ENGINE_ONTOLOGY_DEADLINE_SECONDS", raising=False)
    seen = {}

    class RecordingGenerator:
        def generate(self, **kwargs):
            seen.update(kwargs)
            raise LLMResponseError("Ontology generation ran out of time")

    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(graph_api, "OntologyGenerator", RecordingGenerator)
    app = create_app()
    app.config.update(TESTING=True)
    response = _post_ontology(app.test_client())

    assert seen["deadline"] == 5000.0 + 540
    assert response.status_code == 502
    project = ProjectManager.get_project(response.json["data"]["project_id"])
    assert project.status == ProjectStatus.FAILED


def test_a_timed_out_call_fails_the_project_with_a_clear_message(tmp_path, monkeypatch):
    import httpx
    import openai

    class TimingOutGenerator:
        def generate(self, **kwargs):
            raise openai.APITimeoutError(request=httpx.Request("POST", "http://llm"))

    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(graph_api, "OntologyGenerator", TimingOutGenerator)
    app = create_app()
    app.config.update(TESTING=True)
    response = _post_ontology(app.test_client())

    assert response.status_code == 502
    assert response.json["error"] == "Ontology generation timed out"
    project = ProjectManager.get_project(response.json["data"]["project_id"])
    assert project.status == ProjectStatus.FAILED
