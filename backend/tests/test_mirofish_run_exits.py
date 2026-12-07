"""Runs exit after their last round, and run the mode's rounds. Added 2026-11-16 (Mirai
app fork); see MODIFICATIONS.md."""

import json

import pytest

from app.services import simulation_runner as runner_module
from app.services.simulation_manager import SimulationManager
from app.services.simulation_runner import SimulationRunner


@pytest.mark.parametrize("hours, minutes, rounds", [(72, 180, 24), (168, 180, 56), (504, 300, 100)])
def test_start_runs_the_modes_rounds_and_exits_after_them(tmp_path, monkeypatch, hours, minutes, rounds):
    sim_id = f"sim_rounds_{rounds}"  # the runner caches run state per id, class-wide
    sim_dir = tmp_path / sim_id
    sim_dir.mkdir()
    # An LLM-proposed config, then the app's mode applied on top.
    (sim_dir / "simulation_config.json").write_text(
        json.dumps({"time_config": {"total_simulation_hours": 500, "minutes_per_round": 30}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    SimulationManager().apply_fixed_time(sim_id, (hours, minutes))

    launched = []

    class FakeProcess:
        pid = 4242

        def poll(self):
            return None

    def fake_popen(cmd, **kwargs):
        launched.append(cmd)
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

    # The runner keeps class-wide registries; leave nothing behind for other tests (the
    # shutdown tests walk every registered process).
    registries = [
        value for name, value in vars(SimulationRunner).items()
        if name.startswith("_") and isinstance(value, dict)
    ]
    try:
        state = SimulationRunner.start_simulation(sim_id, platform="parallel", max_rounds=rounds)
    finally:
        for registry in registries:
            entry = registry.pop(sim_id, None)
            if hasattr(entry, "close") and hasattr(entry, "write"):
                entry.close()  # the runner really opened simulation.log in tmp_path

    assert state.total_rounds == rounds
    assert state.total_simulation_hours == hours
    cmd = launched[0]
    assert "--no-wait" in cmd
    assert cmd[cmd.index("--max-rounds") + 1] == str(rounds)
