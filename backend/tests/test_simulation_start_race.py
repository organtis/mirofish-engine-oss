"""Concurrent /start and /prepare requests for one simulation (Mirai app fork,
2026-11-24; see MODIFICATIONS.md).

The run-state check and the start (or the config rewrite) must be one step: two
requests that both pass the check must not both launch a runner process, and a
config rewrite must not land under a run that started in between.
"""

import json
import threading
import time
from types import SimpleNamespace

import pytest
from flask import Flask

from app.api import simulation as simulation_api
from app.services import simulation_runner as runner_module
from app.services.simulation_manager import SimulationStatus
from app.services.simulation_runner import (
    RunnerStatus,
    SimulationRunState,
    SimulationRunner,
)

SIM_ID = "sim-start-race"


@pytest.fixture
def runner_env(monkeypatch, tmp_path):
    """A real SimulationRunner on a temp dir; only the subprocess and monitor are fake."""
    runs_dir = tmp_path / "runs"
    scripts_dir = tmp_path / "scripts"
    sim_dir = runs_dir / SIM_ID
    sim_dir.mkdir(parents=True)
    scripts_dir.mkdir()
    (sim_dir / "simulation_config.json").write_text(
        json.dumps({"time_config": {"total_simulation_hours": 1, "minutes_per_round": 60}}),
        encoding="utf-8",
    )
    for name in ("run_parallel_simulation.py", "run_twitter_simulation.py"):
        (scripts_dir / name).write_text("pass\n", encoding="utf-8")

    launches = []
    env = SimpleNamespace(launches=launches, gate=None)

    class SlowProcess:
        pid = 4242

        def __init__(self, *_args, **_kwargs):
            launches.append(time.monotonic())
            if env.gate is not None:
                # Stay in the launch until the test opens the gate.
                env.gate.wait(timeout=5)
            else:
                # Launching the real runner takes a while; widen the race window.
                time.sleep(0.3)

        def poll(self):
            return None

    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(runs_dir))
    monkeypatch.setattr(SimulationRunner, "SCRIPTS_DIR", str(scripts_dir))
    monkeypatch.setattr(runner_module.subprocess, "Popen", SlowProcess)
    monkeypatch.setattr(
        SimulationRunner,
        "_monitor_simulation",
        classmethod(lambda _cls, *_args, **_kwargs: None),
    )
    monkeypatch.setattr(
        SimulationRunner,
        "_sync_simulation_status",
        classmethod(lambda _cls, *_args, **_kwargs: None),
    )
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _simulation_id: None),
    )

    yield env

    log_file = SimulationRunner._stdout_files.pop(SIM_ID, None)
    if log_file is not None:
        log_file.close()
    for registry in (
        SimulationRunner._run_states,
        SimulationRunner._processes,
        SimulationRunner._monitor_threads,
        SimulationRunner._action_queues,
        SimulationRunner._stderr_files,
        SimulationRunner._graph_memory_enabled,
    ):
        registry.pop(SIM_ID, None)


def _stub_manager(monkeypatch, simulation, **extra):
    manager = SimpleNamespace(
        get_simulation=lambda _simulation_id: simulation,
        _save_simulation_state=lambda _state: None,
        **extra,
    )
    monkeypatch.setattr(simulation_api, "SimulationManager", lambda: manager)
    return manager


def _call(view, path, body):
    app = Flask(__name__)
    with app.test_request_context(path, method="POST", json=body):
        result = view()
    if isinstance(result, tuple):
        response, status = result
    else:
        response, status = result, result.status_code
    return status, response.get_json()


def _run_concurrently(*calls):
    results = [None] * len(calls)

    def worker(index, call):
        results[index] = call()

    threads = [
        threading.Thread(target=worker, args=(index, call))
        for index, call in enumerate(calls)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)
    return results


def test_concurrent_force_starts_launch_exactly_one_runner(monkeypatch, runner_env):
    """Two forced restarts of a finished run: both see a finished run, and before this
    fix the second one's log cleanup erased the first one's STARTING claim, so both
    launched a runner process."""
    simulation = SimpleNamespace(
        simulation_id=SIM_ID,
        project_id="proj-1",
        graph_id=None,
        status=SimulationStatus.COMPLETED,
    )
    _stub_manager(monkeypatch, simulation)
    SimulationRunner._run_states[SIM_ID] = SimulationRunState(
        simulation_id=SIM_ID, runner_status=RunnerStatus.COMPLETED
    )

    # Let both requests pass the "is it running?" check before either acts.
    both_checked = threading.Barrier(2)

    def checked_prepared(_simulation_id):
        try:
            both_checked.wait(timeout=1)
        except threading.BrokenBarrierError:
            pass  # only one request got this far
        return True, {}

    monkeypatch.setattr(simulation_api, "_check_simulation_prepared", checked_prepared)

    real_cleanup = SimulationRunner.cleanup_simulation_logs.__func__
    cleanup_calls = []
    cleanup_guard = threading.Lock()

    def staggered_cleanup(cls, simulation_id):
        with cleanup_guard:
            cleanup_calls.append(simulation_id)
            second = len(cleanup_calls) > 1
        if second:
            # The second request cleans up while the first is launching.
            time.sleep(0.15)
        return real_cleanup(cls, simulation_id)

    monkeypatch.setattr(
        SimulationRunner, "cleanup_simulation_logs", classmethod(staggered_cleanup)
    )

    body = {"simulation_id": SIM_ID, "force": True, "platform": "parallel"}
    results = _run_concurrently(
        lambda: _call(simulation_api.start_simulation, "/api/simulation/start", body),
        lambda: _call(simulation_api.start_simulation, "/api/simulation/start", body),
    )

    statuses = sorted(status for status, _ in results)
    assert len(runner_env.launches) == 1
    assert statuses == [200, 409]
    assert SimulationRunner.get_run_state(SIM_ID).runner_status == RunnerStatus.RUNNING


def test_concurrent_plain_starts_launch_exactly_one_runner(monkeypatch, runner_env):
    simulation = SimpleNamespace(
        simulation_id=SIM_ID,
        project_id="proj-1",
        graph_id=None,
        status=SimulationStatus.READY,
    )
    _stub_manager(monkeypatch, simulation)

    # The first request to launch stays in the launch until the other one has answered,
    # so the two requests certainly overlap.
    runner_env.gate = threading.Event()

    def start():
        try:
            return _call(simulation_api.start_simulation, "/api/simulation/start", body)
        finally:
            runner_env.gate.set()  # the request still launching cannot get here first

    body = {"simulation_id": SIM_ID, "platform": "parallel"}
    results = _run_concurrently(start, start)

    statuses = sorted(status for status, _ in results)
    assert len(runner_env.launches) == 1
    assert statuses == [200, 409]


def test_prepare_time_rewrite_cannot_land_under_a_run_started_meanwhile(
    monkeypatch, runner_env
):
    """/prepare with mode time checks that no run is active, then rewrites the config.
    A /start between the check and the rewrite must not end up running while the
    config changes under it."""
    simulation = SimpleNamespace(
        simulation_id=SIM_ID,
        project_id="proj-1",
        graph_id=None,
        status=SimulationStatus.READY,
    )
    prepare_checked = threading.Event()
    start_finished = threading.Event()
    rewrites = []

    def apply_fixed_time(simulation_id, _fixed_time):
        prepare_checked.set()
        # Give a concurrent /start every chance to run in between.
        start_finished.wait(timeout=2)
        run_state = SimulationRunner._run_states.get(simulation_id)
        rewrites.append(run_state.runner_status if run_state else None)

    _stub_manager(monkeypatch, simulation, apply_fixed_time=apply_fixed_time)
    monkeypatch.setattr(
        simulation_api, "_check_simulation_prepared", lambda _simulation_id: (True, {})
    )

    def prepare():
        return _call(
            simulation_api.prepare_simulation,
            "/api/simulation/prepare",
            {"simulation_id": SIM_ID, "simulated_hours": 1, "minutes_per_round": 60},
        )

    def start():
        prepare_checked.wait(timeout=2)
        try:
            return _call(
                simulation_api.start_simulation,
                "/api/simulation/start",
                {"simulation_id": SIM_ID, "platform": "parallel"},
            )
        finally:
            start_finished.set()

    (prepare_status, _), (start_status, _) = _run_concurrently(prepare, start)

    active = {
        RunnerStatus.STARTING,
        RunnerStatus.RUNNING,
        RunnerStatus.PAUSED,
        RunnerStatus.STOPPING,
    }
    assert prepare_status == 200
    assert start_status == 409
    assert runner_env.launches == []
    assert len(rewrites) == 1 and rewrites[0] not in active


@pytest.fixture
def prepare_env(monkeypatch):
    """/prepare with every outside call faked: the entity count read is slow, and the
    background preparation blocks until the test releases it."""
    simulation = SimpleNamespace(
        simulation_id=SIM_ID,
        project_id="proj-1",
        graph_id="graph-1",
        status=SimulationStatus.CREATED,
        entities_count=0,
        entity_types=[],
        config_generated=False,
    )
    release = threading.Event()
    prepare_calls = []

    def prepare_simulation(**kwargs):
        prepare_calls.append(kwargs["simulation_id"])
        release.wait(timeout=5)
        return SimpleNamespace(
            status=SimulationStatus.READY, error=None, to_simple_dict=lambda: {}
        )

    _stub_manager(monkeypatch, simulation, prepare_simulation=prepare_simulation)
    monkeypatch.setattr(
        simulation_api, "_check_simulation_prepared", lambda _simulation_id: (False, {})
    )
    monkeypatch.setattr(
        simulation_api.ProjectManager,
        "get_project",
        classmethod(lambda _cls, _project_id: SimpleNamespace(simulation_requirement="x")),
    )
    monkeypatch.setattr(
        simulation_api.ProjectManager,
        "get_extracted_text",
        classmethod(lambda _cls, _project_id: ""),
    )

    class SlowReader:
        def filter_defined_entities(self, **_kwargs):
            time.sleep(0.2)
            return SimpleNamespace(filtered_count=3, entity_types={"Person"})

    monkeypatch.setattr(simulation_api, "ZepEntityReader", SlowReader)

    yield SimpleNamespace(prepare_calls=prepare_calls, release=release)

    release.set()
    getattr(simulation_api, "_active_prepare_tasks", {}).pop(SIM_ID, None)


def _prepare(body):
    return _call(simulation_api.prepare_simulation, "/api/simulation/prepare", body)


def _wait_for_task(task_id, timeout=5):
    from app.models.task import TaskManager, TaskStatus

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = TaskManager().get_task(task_id)
        if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
            return task
        time.sleep(0.02)
    raise AssertionError("preparation task did not finish")


def test_concurrent_prepares_start_exactly_one_preparation(prepare_env):
    body = {"simulation_id": SIM_ID}
    results = _run_concurrently(lambda: _prepare(body), lambda: _prepare(body))
    time.sleep(0.2)  # let any second background preparation reach the manager

    assert [status for status, _ in results] == [200, 200]
    datas = [payload["data"] for _, payload in results]
    assert all(data["status"] == "preparing" for data in datas)
    assert all(data["already_prepared"] is False for data in datas)
    assert datas[0]["task_id"] == datas[1]["task_id"]
    assert prepare_env.prepare_calls == [SIM_ID]


def test_prepare_after_a_finished_preparation_starts_a_new_one(prepare_env):
    body = {"simulation_id": SIM_ID, "force_regenerate": True}
    status, first = _prepare(body)
    assert status == 200
    prepare_env.release.set()
    _wait_for_task(first["data"]["task_id"])

    status, second = _prepare(body)
    assert status == 200
    assert second["data"]["status"] == "preparing"
    assert second["data"]["task_id"] != first["data"]["task_id"]
    _wait_for_task(second["data"]["task_id"])
    assert prepare_env.prepare_calls == [SIM_ID, SIM_ID]


def _task(task_id):
    from app.models.task import TaskManager

    return TaskManager().get_task(task_id)


def test_prepare_after_a_failed_preparation_starts_a_new_one(prepare_env, monkeypatch):
    from app.models.task import TaskStatus

    body = {"simulation_id": SIM_ID}
    _, first = _prepare(body)
    first_id = first["data"]["task_id"]
    _task(first_id).status = TaskStatus.FAILED

    _, second = _prepare(body)
    assert second["data"]["status"] == "preparing"
    assert second["data"]["task_id"] != first_id
    prepare_env.release.set()
    _wait_for_task(second["data"]["task_id"])


def test_restart_replaces_an_abandoned_preparation(prepare_env):
    """The caller restarts a preparation whose progress stopped (same request, no
    force_regenerate). A task that has not moved for longer than the abandon limit is
    replaced; the old thread then writes nothing and leaves the new task alone."""
    from app.models.task import TaskStatus

    body = {"simulation_id": SIM_ID, "simulated_hours": 1, "minutes_per_round": 60}
    _, first = _prepare(body)
    first_id = first["data"]["task_id"]
    # A fresh task is joined.
    _, joined = _prepare(body)
    assert joined["data"]["task_id"] == first_id

    _task(first_id).updated_monotonic = time.monotonic() - 60 * (
        simulation_api.DEFAULT_PREPARE_ABANDON_MINUTES + 1
    )
    status, second = _prepare(body)
    second_id = second["data"]["task_id"]
    assert status == 200 and second["data"]["status"] == "preparing"
    assert second_id != first_id
    assert _task(first_id).status == TaskStatus.FAILED
    # A caller polling the old task can follow it to the new one.
    assert _task(first_id).result == {"replaced_by": second_id}

    prepare_env.release.set()
    assert _wait_for_task(second_id).status == TaskStatus.COMPLETED
    time.sleep(0.1)
    # The old thread finished too, but its result did not overwrite its failed task.
    assert _task(first_id).status == TaskStatus.FAILED


def test_abandon_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("ENGINE_PREPARE_ABANDON_MINUTES", "3")
    assert simulation_api._prepare_abandon_minutes() == 3
    monkeypatch.setenv("ENGINE_PREPARE_ABANDON_MINUTES", "nope")
    assert (
        simulation_api._prepare_abandon_minutes()
        == simulation_api.DEFAULT_PREPARE_ABANDON_MINUTES
    )


def test_force_regenerate_replaces_a_running_preparation(prepare_env):
    from app.models.task import TaskStatus

    _, first = _prepare({"simulation_id": SIM_ID})
    first_id = first["data"]["task_id"]
    _, second = _prepare({"simulation_id": SIM_ID, "force_regenerate": True})
    assert second["data"]["task_id"] != first_id
    assert _task(first_id).status == TaskStatus.FAILED
    prepare_env.release.set()
    assert _wait_for_task(second["data"]["task_id"]).status == TaskStatus.COMPLETED


def test_invalid_prepare_input_is_rejected_while_a_preparation_runs(prepare_env):
    _prepare({"simulation_id": SIM_ID})
    status, _ = _prepare({"simulation_id": SIM_ID, "simulated_hours": "1", "minutes_per_round": 60})
    assert status == 400
    status, _ = _prepare({"simulation_id": SIM_ID, "max_agents": 0})
    assert status == 400


def test_joining_with_different_parameters_is_logged(prepare_env, monkeypatch):
    messages = []
    monkeypatch.setattr(
        simulation_api.logger, "info", lambda msg, *args, **_kw: messages.append(msg % args)
    )
    _, first = _prepare({"simulation_id": SIM_ID, "max_agents": 5})
    _, joined = _prepare({"simulation_id": SIM_ID, "max_agents": 7})
    assert joined["data"]["task_id"] == first["data"]["task_id"]
    assert any("different parameters" in message for message in messages)


def test_fixed_time_prepare_gets_409_while_a_start_holds_the_lock(monkeypatch):
    simulation = SimpleNamespace(simulation_id=SIM_ID, status=SimulationStatus.READY)
    rewrites = []
    _stub_manager(
        monkeypatch, simulation, apply_fixed_time=lambda *args: rewrites.append(args)
    )
    monkeypatch.setattr(
        simulation_api, "_check_simulation_prepared", lambda _simulation_id: (True, {})
    )
    lock = simulation_api._simulation_start_lock(SIM_ID)
    assert lock.acquire(blocking=False)
    try:
        status, _ = _prepare(
            {"simulation_id": SIM_ID, "simulated_hours": 1, "minutes_per_round": 60}
        )
    finally:
        lock.release()
    assert status == 409
    assert rewrites == []


@pytest.mark.parametrize("runner_status", [RunnerStatus.RUNNING, RunnerStatus.STARTING])
def test_force_regenerate_is_refused_under_an_active_run(
    prepare_env, monkeypatch, runner_status
):
    monkeypatch.setattr(
        simulation_api.SimulationRunner,
        "get_run_state",
        classmethod(lambda _cls, _id: SimpleNamespace(runner_status=runner_status)),
    )
    status, _ = _prepare(
        {
            "simulation_id": SIM_ID,
            "force_regenerate": True,
            "simulated_hours": 1,
            "minutes_per_round": 60,
        }
    )
    assert status == 409
    assert prepare_env.prepare_calls == []


def test_force_regenerate_gets_409_while_a_start_holds_the_lock(prepare_env):
    lock = simulation_api._simulation_start_lock(SIM_ID)
    assert lock.acquire(blocking=False)
    try:
        status, _ = _prepare({"simulation_id": SIM_ID, "force_regenerate": True})
    finally:
        lock.release()
    assert status == 409
    assert prepare_env.prepare_calls == []


def test_superseded_preparation_stops_writing(tmp_path, monkeypatch):
    """A preparation thread that is no longer current writes neither state, profiles nor
    config, and does not mark the simulation failed."""
    from app.services import simulation_manager as manager_module
    from app.services.simulation_manager import (
        PreparationGuard,
        PreparationSuperseded,
        SimulationManager,
        SimulationState,
    )

    current = [True]

    class Entity:
        uuid = "e1"
        name = "Entity"

        def get_entity_type(self):
            return "Person"

    class Reader:
        def filter_defined_entities(self, **_kwargs):
            return SimpleNamespace(
                entities=[Entity()], entity_types={"Person"}, filtered_count=1
            )

    saved_profiles = []

    class Generator:
        def __init__(self, **_kwargs):
            pass

        def generate_profiles_from_entities(self, **_kwargs):
            current[0] = False  # replaced while generating
            return [SimpleNamespace(name="A")]

        def save_profiles(self, **kwargs):
            saved_profiles.append(kwargs)

    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(manager_module, "ZepEntityReader", Reader)
    monkeypatch.setattr(manager_module, "OasisProfileGenerator", Generator)
    manager = SimulationManager()
    manager._save_simulation_state(
        SimulationState(simulation_id=SIM_ID, project_id="p", graph_id="g")
    )
    state_file = tmp_path / SIM_ID / "state.json"

    with pytest.raises(PreparationSuperseded):
        manager.prepare_simulation(
            simulation_id=SIM_ID,
            simulation_requirement="x",
            document_text="",
            guard=PreparationGuard(lambda: current[0], threading.Lock()),
        )

    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert persisted["status"] == "preparing"
    assert persisted["profiles_count"] == 0
    assert saved_profiles == []
    assert not (tmp_path / SIM_ID / "simulation_config.json").exists()


def test_profile_generation_stops_once_superseded(tmp_path):
    from app.services.oasis_profile_generator import (
        OasisAgentProfile,
        OasisProfileGenerator,
    )

    calls = []
    stop = [False]
    generator = OasisProfileGenerator.__new__(OasisProfileGenerator)
    generator.graph_id = None

    def generate_profile_from_entity(entity, user_id, **_kwargs):
        calls.append(user_id)
        stop[0] = True
        time.sleep(0.05)  # the collector sees the first result before the queue drains
        return OasisAgentProfile(
            user_id=user_id, user_name=f"u{user_id}", name=f"Agent {user_id}", bio="b", persona="p"
        )

    generator.generate_profile_from_entity = generate_profile_from_entity
    generator._print_generated_profile = lambda *_args: None

    class Entity:
        def __init__(self, index):
            self.uuid = f"e{index}"
            self.name = f"Entity {index}"

        def get_entity_type(self):
            return "Person"

    output = tmp_path / "reddit_profiles.json"
    generator.generate_profiles_from_entities(
        entities=[Entity(index) for index in range(6)],
        parallel_count=1,
        realtime_output_path=str(output),
        should_stop=lambda: stop[0],
    )
    assert len(calls) < 6
    assert not output.exists()


def _config_entities(count):
    from app.services.zep_entity_reader import EntityNode

    return [
        EntityNode(
            uuid=f"e{index}", name=f"Entity {index}", labels=["Entity", "Person"],
            summary="s", attributes={},
        )
        for index in range(count)
    ]


def _stub_config_llm(monkeypatch, generator, on_call):
    """The config generator with its LLM calls faked; on_call(n) runs before call n."""
    calls = []

    def call_llm(prompt, system_prompt):
        calls.append(prompt)
        on_call(len(calls))
        return {}

    monkeypatch.setattr(generator, "_call_llm_with_retry", call_llm)
    return calls


def test_config_generation_reports_progress_between_llm_calls(tmp_path, monkeypatch):
    """Simulation config takes 2 + ceil(agents / 15) LLM calls; the task's progress must
    move between them, so a slow but healthy run is not taken for abandoned."""
    from app.services import simulation_manager as manager_module
    from app.services.simulation_config_generator import SimulationConfigGenerator
    from app.services.simulation_manager import SimulationManager, SimulationState

    entities = _config_entities(31)  # 3 agent batches: 5 LLM calls in all
    real_generator = SimulationConfigGenerator(api_key="test-key")
    config_progress = []
    llm_calls = _stub_config_llm(monkeypatch, real_generator, lambda _n: None)

    class Reader:
        def filter_defined_entities(self, **_kwargs):
            return SimpleNamespace(
                entities=entities, entity_types={"Person"}, filtered_count=len(entities)
            )

    class Generator:
        def __init__(self, **_kwargs):
            pass

        def generate_profiles_from_entities(self, **_kwargs):
            from app.services.oasis_profile_generator import OasisAgentProfile

            return [
                OasisAgentProfile(
                    user_id=index, user_name=f"u{index}", name=f"Agent {index}",
                    bio="b", persona="p",
                )
                for index in range(len(entities))
            ]

        def save_profiles(self, **_kwargs):
            pass

    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(manager_module, "ZepEntityReader", Reader)
    monkeypatch.setattr(manager_module, "OasisProfileGenerator", Generator)
    monkeypatch.setattr(manager_module, "SimulationConfigGenerator", lambda: real_generator)
    manager = SimulationManager()
    manager._save_simulation_state(
        SimulationState(simulation_id=SIM_ID, project_id="p", graph_id="g")
    )

    def progress(stage, value, _message, **_kwargs):
        if stage == "generating_config":
            config_progress.append((value, len(llm_calls)))

    manager.prepare_simulation(
        simulation_id=SIM_ID,
        simulation_requirement="x",
        document_text="",
        progress_callback=progress,
    )

    assert len(llm_calls) == 5
    # A progress report before each LLM call, inside the 30-70 part of the stage.
    calls_reported = {calls for _value, calls in config_progress}
    assert {0, 1, 2, 3, 4} <= calls_reported
    values = [value for value, _calls in config_progress if 30 <= value <= 70]
    assert values == sorted(values) and len(set(values)) >= 5


def test_replaced_preparation_makes_no_further_config_llm_calls(monkeypatch):
    from app.services.simulation_config_generator import SimulationConfigGenerator
    from app.services.simulation_manager import PreparationSuperseded

    current = [True]
    generator = SimulationConfigGenerator(api_key="test-key")

    def on_call(count):
        if count == 2:
            current[0] = False  # replaced during the second call

    calls = _stub_config_llm(monkeypatch, generator, on_call)

    def progress(_step, _total, _message):
        if not current[0]:
            raise PreparationSuperseded(SIM_ID)

    with pytest.raises(PreparationSuperseded):
        generator.generate_config(
            simulation_id=SIM_ID, project_id="p", graph_id="g",
            simulation_requirement="x", document_text="",
            entities=_config_entities(31), progress_callback=progress,
        )
    assert len(calls) == 2


def test_config_llm_client_has_a_timeout(monkeypatch):
    from app.services.simulation_config_generator import SimulationConfigGenerator

    monkeypatch.delenv("ENGINE_LLM_TIMEOUT_SECONDS", raising=False)
    assert SimulationConfigGenerator(api_key="k").client.timeout == 180
    monkeypatch.setenv("ENGINE_LLM_TIMEOUT_SECONDS", "45")
    assert SimulationConfigGenerator(api_key="k").client.timeout == 45
    monkeypatch.setenv("ENGINE_LLM_TIMEOUT_SECONDS", "zero")
    assert SimulationConfigGenerator(api_key="k").client.timeout == 180
    for value in ("inf", "nan", "-inf"):
        monkeypatch.setenv("ENGINE_LLM_TIMEOUT_SECONDS", value)
        assert SimulationConfigGenerator(api_key="k").client.timeout == 180


def test_config_llm_client_leaves_retries_to_the_app():
    """The app retries each config call 3 times; SDK retries on top would multiply the
    time one hung step can take."""
    from app.services.simulation_config_generator import SimulationConfigGenerator

    assert SimulationConfigGenerator(api_key="k").client.max_retries == 0


def test_replaced_preparation_stops_between_config_llm_retries(monkeypatch):
    from app.services import simulation_config_generator as config_module
    from app.services.simulation_config_generator import SimulationConfigGenerator
    from app.services.simulation_manager import PreparationSuperseded

    current = [True]
    attempts = []

    def failing_call(*_args, **_kwargs):
        attempts.append(1)
        current[0] = False  # replaced while the first attempt runs
        raise TimeoutError("timed out")

    monkeypatch.setattr(config_module, "create_chat_completion", failing_call)
    monkeypatch.setattr(config_module.time, "sleep", lambda _seconds: None)
    generator = SimulationConfigGenerator(api_key="k")
    with pytest.raises(PreparationSuperseded):
        generator.generate_config(
            simulation_id=SIM_ID, project_id="p", graph_id="g",
            simulation_requirement="x", document_text="",
            entities=_config_entities(1), should_stop=lambda: not current[0],
        )
    assert len(attempts) == 1


def test_replacement_waits_for_a_write_in_progress_and_blocks_later_ones():
    """The old thread's check-and-write and the registry swap exclude each other: a
    write that passed its check finishes before the swap, and none starts after it."""
    from app.services.simulation_manager import PreparationGuard, PreparationSuperseded

    simulation_api._active_prepare_tasks[SIM_ID] = "old-task"
    lock = simulation_api._prepare_write_lock(SIM_ID)
    guard = PreparationGuard(
        lambda: simulation_api._active_prepare_tasks.get(SIM_ID) == "old-task", lock
    )
    order = []
    in_write = threading.Event()
    try:
        def old_thread():
            with guard.write():
                in_write.set()
                time.sleep(0.2)
                order.append("old write")

        writer = threading.Thread(target=old_thread)
        writer.start()
        in_write.wait(timeout=2)
        simulation_api._replace_prepare_task(SIM_ID, "new-task", ("params",))
        order.append("swap")
        writer.join(timeout=2)

        assert order == ["old write", "swap"]
        with pytest.raises(PreparationSuperseded):
            with guard.write():
                order.append("late write")
        assert "late write" not in order
    finally:
        simulation_api._active_prepare_tasks.pop(SIM_ID, None)
        simulation_api._active_prepare_params.pop(SIM_ID, None)


def test_profile_generation_lets_a_replacement_through(tmp_path):
    """PreparationSuperseded from the progress callback ends profile generation; it is
    not logged as a failed entity and replaced by a fallback profile."""
    from app.services import oasis_profile_generator as generator_module
    from app.services.oasis_profile_generator import (
        OasisAgentProfile,
        OasisProfileGenerator,
    )
    from app.services.simulation_manager import PreparationSuperseded

    calls = []
    fallbacks = []
    generator = OasisProfileGenerator.__new__(OasisProfileGenerator)
    generator.graph_id = None

    def generate_profile_from_entity(entity, user_id, **_kwargs):
        calls.append(user_id)
        time.sleep(0.05)
        return OasisAgentProfile(
            user_id=user_id, user_name=f"u{user_id}", name=f"Agent {user_id}", bio="b", persona="p"
        )

    generator.generate_profile_from_entity = generate_profile_from_entity
    generator._print_generated_profile = lambda *_args: None
    real_fallback = generator._fallback_profile

    def fallback(*args):
        fallbacks.append(args[0])
        return real_fallback(*args)

    generator._fallback_profile = fallback
    errors = []
    original_error = generator_module.logger.error
    generator_module.logger.error = lambda msg, *a, **k: errors.append(msg)

    def progress(_current, _total, _message):
        raise PreparationSuperseded(SIM_ID)

    try:
        with pytest.raises(PreparationSuperseded):
            generator.generate_profiles_from_entities(
                entities=_config_entities(6), parallel_count=1, progress_callback=progress,
                realtime_output_path=str(tmp_path / "reddit_profiles.json"),
            )
    finally:
        generator_module.logger.error = original_error
    assert fallbacks == []
    assert errors == []
    assert len(calls) < 6


def test_prepare_simulation_stops_config_llm_calls_once_replaced(tmp_path, monkeypatch):
    """Through SimulationManager.prepare_simulation(guard=...): replaced during config
    LLM call 2, the preparation makes no further config call and writes no config."""
    from app.services import simulation_manager as manager_module
    from app.services.oasis_profile_generator import OasisAgentProfile
    from app.services.simulation_config_generator import SimulationConfigGenerator
    from app.services.simulation_manager import (
        PreparationGuard,
        PreparationSuperseded,
        SimulationManager,
        SimulationState,
    )

    entities = _config_entities(31)  # 5 config LLM calls when not replaced
    current = [True]
    real_generator = SimulationConfigGenerator(api_key="test-key")

    def on_call(count):
        if count == 2:
            current[0] = False

    llm_calls = _stub_config_llm(monkeypatch, real_generator, on_call)

    class Reader:
        def filter_defined_entities(self, **_kwargs):
            return SimpleNamespace(
                entities=entities, entity_types={"Person"}, filtered_count=len(entities)
            )

    class Generator:
        def __init__(self, **_kwargs):
            pass

        def generate_profiles_from_entities(self, **_kwargs):
            return [
                OasisAgentProfile(
                    user_id=index, user_name=f"u{index}", name=f"Agent {index}",
                    bio="b", persona="p",
                )
                for index in range(len(entities))
            ]

        def save_profiles(self, **_kwargs):
            pass

    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(manager_module, "ZepEntityReader", Reader)
    monkeypatch.setattr(manager_module, "OasisProfileGenerator", Generator)
    monkeypatch.setattr(manager_module, "SimulationConfigGenerator", lambda: real_generator)
    manager = SimulationManager()
    manager._save_simulation_state(
        SimulationState(simulation_id=SIM_ID, project_id="p", graph_id="g")
    )

    with pytest.raises(PreparationSuperseded):
        manager.prepare_simulation(
            simulation_id=SIM_ID,
            simulation_requirement="x",
            document_text="",
            guard=PreparationGuard(lambda: current[0], threading.Lock()),
        )
    assert len(llm_calls) == 2
    assert not (tmp_path / SIM_ID / "simulation_config.json").exists()
