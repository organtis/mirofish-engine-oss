"""AGENT_MEMORY_WINDOW (Mirai app fork, 2026-11-20): OASIS agents' prompts stay bounded.

camel-oasis 0.2.5 gives every SocialAgent an unbounded memory, so prompts grew every round
of a run. These tests run real OASIS agents
against a recording stub model.
"""

import asyncio
import importlib
import json
import sys

import pytest
from camel.models.stub_model import StubModel
from camel.types import (
    ChatCompletion,
    ChatCompletionMessage,
    Choice,
    CompletionUsage,
    ModelType,
)
from oasis import ActionType, generate_reddit_agent_graph

from app.services import agent_memory
from app.services.agent_memory import (
    DEFAULT_WINDOW,
    TrimmedHistoryMemory,
    agent_memory_window,
    cap_agent_memory,
)


class RecordingModel(StubModel):
    """Answers every turn with `calls_per_turn` tool calls and records each request."""

    def __init__(self, calls_per_turn=1):
        super().__init__(ModelType.STUB)
        self.requests = []
        self.calls_per_turn = calls_per_turn

    async def _arun(self, messages, response_format=None, tools=None):
        self.requests.append([dict(m) for m in messages])
        n = len(self.requests)
        tool_calls = [
            {
                "id": f"call_{n}_{i}",
                "type": "function",
                "function": {
                    "name": "create_post",
                    "arguments": json.dumps({"content": f"post {n}.{i}"}),
                },
            }
            for i in range(self.calls_per_turn)
        ]
        return ChatCompletion(
            id=f"stub_{n}",
            model="stub",
            object="chat.completion",
            created=0,
            choices=[
                Choice(
                    finish_reason="tool_calls",
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant", content=None, tool_calls=tool_calls
                    ),
                    logprobs=None,
                )
            ],
            usage=CompletionUsage(completion_tokens=5, prompt_tokens=5, total_tokens=10),
        )


def _graph(tmp_path, model, agents=2):
    return asyncio.run(_agraph(tmp_path, model, agents))


async def _agraph(tmp_path, model, agents=2):
    profiles = [
        {
            "username": f"user{i}",
            "realname": f"User {i}",
            "bio": f"bio {i}",
            "persona": f"PERSONA-{i}: a commuter who cares about schedules",
            "mbti": "INTJ",
            "gender": "other",
            "age": 30,
            "country": "Nowhere",
        }
        for i in range(agents)
    ]
    path = tmp_path / "reddit_profiles.json"
    path.write_text(json.dumps(profiles), encoding="utf-8")
    return await generate_reddit_agent_graph(
        profile_path=str(path),
        model=model,
        available_actions=[ActionType.CREATE_POST, ActionType.DO_NOTHING],
    )


def _run_turns(agent, turns):
    """Runs the agent's real observe-act turn, with the platform replaced by fakes."""
    feeds = iter(f"FEED-{t}" for t in range(turns))

    async def feed():
        return next(feeds)

    async def perform_action(message, type):
        return {"success": True, "post_id": 1}

    agent.env.to_text_prompt = feed
    agent.env.action.perform_action = perform_action

    async def run():
        for _ in range(turns):
            result = await agent.perform_action_by_llm()
            assert not isinstance(result, Exception), result

    asyncio.run(run())


def _assert_valid_context(messages, persona, feed):
    assert messages[0]["role"] == "system"
    assert persona in messages[0]["content"]
    assert messages[1]["role"] == "user", "the window must start at a whole turn"
    assert feed in messages[-1]["content"], "the current feed is always sent"
    called = set()
    for m in messages:
        for call in m.get("tool_calls") or []:
            called.add(call["id"])
        if m["role"] == "tool":
            assert m["tool_call_id"] in called, "a tool result lost the call it answers"


# --- window setting ------------------------------------------------------------------

def test_window_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("AGENT_MEMORY_WINDOW", raising=False)
    assert agent_memory_window() == DEFAULT_WINDOW


@pytest.mark.parametrize("raw,expected", [("8", 8), (" 20 ", 20), ("1", 1)])
def test_window_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("AGENT_MEMORY_WINDOW", raw)
    assert agent_memory_window() == expected


@pytest.mark.parametrize("raw", ["0", "off", "None", "OFF"])
def test_window_can_be_turned_off(monkeypatch, raw):
    monkeypatch.setenv("AGENT_MEMORY_WINDOW", raw)
    assert agent_memory_window() is None


@pytest.mark.parametrize("raw", ["-3", "abc", "1.5"])
def test_invalid_window_falls_back_to_default(monkeypatch, raw):
    monkeypatch.setenv("AGENT_MEMORY_WINDOW", raw)
    assert agent_memory_window() == DEFAULT_WINDOW


# --- agents --------------------------------------------------------------------------

def test_cap_gives_every_agent_a_windowed_memory(tmp_path):
    graph = _graph(tmp_path, RecordingModel(), agents=3)
    assert cap_agent_memory(graph, 6) == 3
    for _, agent in graph.get_agents():
        assert isinstance(agent.memory, TrimmedHistoryMemory)
        assert agent.memory._window_size == 6
        # The system message (persona) is still the first record.
        first = agent.memory.retrieve()[0].memory_record
        assert "PERSONA-" in first.message.content


def test_no_window_leaves_oasis_memory_alone(tmp_path):
    graph = _graph(tmp_path, RecordingModel())
    before = [agent.memory for _, agent in graph.get_agents()]
    assert cap_agent_memory(graph, None) == 0
    assert [agent.memory for _, agent in graph.get_agents()] == before


def test_uncapped_prompts_grow_every_turn(tmp_path):
    """The upstream behaviour the cap fixes."""
    model = RecordingModel()
    graph = _graph(tmp_path, model, agents=1)
    _run_turns(graph.get_agent(0), 8)
    sizes = [len(r) for r in model.requests]
    assert sizes == sorted(sizes) and sizes[-1] == 2 + 4 * 7


def _is_prefix(shorter, longer):
    return longer[: len(shorter)] == shorter


@pytest.mark.parametrize("calls_per_turn", [1, 2, 7])
@pytest.mark.parametrize("window", [1, 4, 5, 7, 13, 16])
def test_capped_prompts_stay_bounded_and_valid(tmp_path, window, calls_per_turn):
    model = RecordingModel(calls_per_turn)
    graph = _graph(tmp_path, model, agents=1)
    cap_agent_memory(graph, window)
    turns = 14
    _run_turns(graph.get_agent(0), turns)
    assert len(model.requests) == turns
    per_turn = 2 + 2 * calls_per_turn  # feed, call + result per call, closing message
    for t, messages in enumerate(model.requests):
        # A cut keeps at most half the window, rounded to the next whole turn.
        assert len(messages) - 1 <= max(window, 1)
        _assert_valid_context(messages, "PERSONA-0", f"FEED-{t}")
    # Later turns still see earlier ones when the window has room for them.
    if window // 2 >= per_turn + 1:
        assert "FEED-12" in json.dumps(model.requests[-1])


# Windows whose half holds at least one earlier turn (smaller ones cut on every call).
@pytest.mark.parametrize(
    "window,calls_per_turn", [(10, 1), (13, 1), (16, 1), (24, 1), (16, 2), (24, 2)]
)
def test_prompts_are_append_only_between_cuts(tmp_path, window, calls_per_turn):
    """Prompt caching: each prompt extends the previous one, except at a cut, and a cut
    removes about half the window at once, so most calls reuse the cached prefix."""
    model = RecordingModel(calls_per_turn)
    graph = _graph(tmp_path, model, agents=1)
    cap_agent_memory(graph, window)
    turns = 30
    _run_turns(graph.get_agent(0), turns)
    requests = model.requests
    system = requests[0][0]
    cuts = 0
    for before, after in zip(requests, requests[1:]):
        assert after[0] == system, "the system message never changes"
        if not _is_prefix(before, after):
            cuts += 1
            # A cut drops at least the turn it adds (about half the window at once).
            assert len(after) <= len(before)
    per_turn = 2 + 2 * calls_per_turn
    turns_between_cuts = max(1, (window - window // 2) // per_turn)
    assert 1 <= cuts <= turns // turns_between_cuts + 1
    appended = (len(requests) - 1) - cuts
    assert appended >= 0.5 * (len(requests) - 1)


def test_default_window_cycles_through_one_to_three_earlier_turns(tmp_path):
    model = RecordingModel()
    graph = _graph(tmp_path, model, agents=1)
    cap_agent_memory(graph, DEFAULT_WINDOW)
    _run_turns(graph.get_agent(0), 10)
    history = [len(r) - 1 for r in model.requests]
    assert history == [1, 5, 9, 13, 5, 9, 13, 5, 9, 13]


# --- simulation scripts --------------------------------------------------------------

class _Built(Exception):
    pass


def _is_capped(memory, window):
    # The scripts load agent_memory.py by path, so its class is not this module's class.
    return type(memory).__name__ == "TrimmedHistoryMemory" and memory._window_size == window


def _import_script(monkeypatch, name):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


def _stop_at_make(module, monkeypatch, seen):
    def make(agent_graph, **kwargs):
        seen.extend(agent.memory for _, agent in agent_graph.get_agents())
        raise _Built()

    monkeypatch.setattr(module.oasis, "make", make)


def _fake_builder(tmp_path):
    async def build(profile_path, model, available_actions):
        return await _agraph(tmp_path / "g", RecordingModel())

    (tmp_path / "g").mkdir()
    return build


@pytest.mark.parametrize("platform", ["twitter", "reddit"])
def test_parallel_script_caps_agents_before_the_run(monkeypatch, tmp_path, platform):
    monkeypatch.setenv("AGENT_MEMORY_WINDOW", "5")
    module = _import_script(monkeypatch, "run_parallel_simulation")
    monkeypatch.setattr(module, "create_model", lambda *a, **k: RecordingModel())
    monkeypatch.setattr(module, f"generate_{platform}_agent_graph", _fake_builder(tmp_path))
    (tmp_path / "twitter_profiles.csv").write_text("", encoding="utf-8")
    (tmp_path / "reddit_profiles.json").write_text("[]", encoding="utf-8")
    seen = []
    _stop_at_make(module, monkeypatch, seen)
    run = getattr(module, f"run_{platform}_simulation")
    with pytest.raises(_Built):
        asyncio.run(run({"agent_configs": []}, str(tmp_path)))
    assert seen and all(_is_capped(m, 5) for m in seen)


@pytest.mark.parametrize(
    "script,builder,profile",
    [
        ("run_twitter_simulation", "generate_twitter_agent_graph", "twitter_profiles.csv"),
        ("run_reddit_simulation", "generate_reddit_agent_graph", "reddit_profiles.json"),
    ],
)
def test_single_platform_scripts_cap_agents(monkeypatch, tmp_path, script, builder, profile):
    monkeypatch.setenv("AGENT_MEMORY_WINDOW", "4")
    module = _import_script(monkeypatch, script)
    monkeypatch.setattr(module, builder, _fake_builder(tmp_path))
    (tmp_path / profile).write_text("", encoding="utf-8")
    config = tmp_path / "simulation_config.json"
    config.write_text(json.dumps({"time_config": {}, "agent_configs": []}), encoding="utf-8")
    runner_cls = next(
        v for k, v in vars(module).items() if k.endswith("SimulationRunner") and isinstance(v, type)
    )
    runner = runner_cls(str(config), wait_for_commands=False)
    monkeypatch.setattr(runner, "_create_model", lambda: RecordingModel())
    seen = []
    _stop_at_make(module, monkeypatch, seen)
    with pytest.raises(_Built):
        asyncio.run(runner.run(max_rounds=1))
    assert seen and all(_is_capped(m, 4) for m in seen)


def test_module_loads_by_path_without_the_app_package(tmp_path):
    """The scripts load it by path; it must not need (or import) `app`."""
    import subprocess

    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('m', {agent_memory.__file__!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "assert not any(n == 'app' or n.startswith('app.') for n in sys.modules)\n"
        "print(m.agent_memory_window())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "AGENT_MEMORY_WINDOW": "7"},
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "7"


def test_a_reset_memory_starts_its_history_again(tmp_path):
    """A cut index left over from before clear() must not slice the new history."""
    model = RecordingModel(calls_per_turn=2)
    graph = _graph(tmp_path, model, agents=1)
    cap_agent_memory(graph, 8)
    agent = graph.get_agent(0)
    _run_turns(agent, 4)
    assert agent.memory._history_start > 0
    agent.reset()  # ChatAgent.reset -> init_messages -> memory.clear()
    assert agent.memory._history_start == 0
    model.requests.clear()
    _run_turns(agent, 3)
    for t, messages in enumerate(model.requests):
        _assert_valid_context(messages, "PERSONA-0", f"FEED-{t}")
