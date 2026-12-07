"""Removes a project's simulation and report folders. Added 2026-11-20 (Mirai app fork,
privacy); see MODIFICATIONS.md.

A project delete used to remove only `uploads/projects/<project>` and its Zep graph. A
simulation folder (`uploads/simulations/<sim>`: config with the scenario text, agent
profiles, simulation databases, logs) names its project in `state.json`, and a report
(`uploads/reports/<report>/` or the old `<report>.json` / `.md` files) names its
simulation in `meta.json`. Both are found by those links and removed with the project.

Safety: ids are checked against a strict pattern before they are joined to a path,
symlinks are never followed or removed through, and every path is checked to sit directly
inside its base folder. Idempotent: reports go before their simulation, so a repeat after
a partial failure still finds them.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

from ..models.task import TaskManager, TaskStatus
from ..utils.logger import get_logger
from ..utils.safe_paths import child_path as _child
from ..utils.safe_paths import is_safe_id
from ..utils.safe_paths import remove_file as _remove_file
from ..utils.safe_paths import remove_tree as _remove_tree
from ..utils.safe_paths import sweep_doomed as _sweep_doomed
from .report_agent import ReportManager
from .simulation_manager import SimulationManager
from .simulation_runner import RunnerStatus, SimulationRunner

logger = get_logger('mirofish.project_cleanup')


def _simulations_dir() -> str:
    return SimulationManager.SIMULATION_DATA_DIR


def _reports_dir() -> str:
    return ReportManager.REPORTS_DIR


def _read_json(path: str) -> Optional[dict]:
    # Never through a symlink: a link could point anywhere.
    if os.path.islink(path) or not os.path.isfile(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _real_dirs(base: str) -> Iterable[str]:
    """Names of the real (non-symlink) folders directly inside base whose names are ids."""
    if not os.path.isdir(base):
        return []
    names = []
    for name in os.listdir(base):
        path = _child(base, name)
        if path and os.path.isdir(path) and not os.path.islink(path):
            names.append(name)
    return names


def find_project_simulations(project_id: str) -> List[str]:
    """Ids of the simulation folders whose state.json names this project."""
    if not is_safe_id(project_id):
        return []
    base = _simulations_dir()
    found = []
    for name in _real_dirs(base):
        state = _read_json(os.path.join(base, name, 'state.json'))
        if state and state.get('project_id') == project_id:
            found.append(name)
    return sorted(found)


def _find_reports(simulation_ids: List[str]) -> Dict[str, List[str]]:
    """Report folders and old-format report files that name one of these simulations."""
    wanted = set(simulation_ids)
    base = _reports_dir()
    folders: List[str] = []
    files: List[str] = []
    if not wanted or not os.path.isdir(base):
        return {"folders": folders, "files": files}
    for name in _real_dirs(base):
        meta = _read_json(os.path.join(base, name, 'meta.json'))
        if meta and meta.get('simulation_id') in wanted:
            folders.append(name)
    for entry in os.listdir(base):
        if not entry.endswith('.json'):
            continue
        report_id = entry[: -len('.json')]
        path = _child(base, report_id)
        if not path:
            continue
        meta = _read_json(path + '.json')
        if meta and meta.get('simulation_id') in wanted:
            files.append(report_id)
    return {"folders": sorted(folders), "files": sorted(files)}


_ACTIVE_RUNNER = {
    RunnerStatus.STARTING,
    RunnerStatus.RUNNING,
    RunnerStatus.PAUSED,
    RunnerStatus.STOPPING,
}
_ACTIVE_TASKS = {TaskStatus.PENDING.value, TaskStatus.PROCESSING.value}


class SimulationBusyError(RuntimeError):
    pass


def active_simulations(simulation_ids: Iterable[str]) -> List[str]:
    """
    The simulations something in this engine process is still writing into: a prepare or
    report task, the OASIS process, its monitor, finalization, or a run state the runner
    itself treats as active (the same rule as a new start and the graph delete use; the
    caller's stop moves a stale one on).
    """
    wanted = set(simulation_ids)
    active = set()
    if not wanted:
        return []
    for task in TaskManager().list_tasks():
        simulation_id = (task.get('metadata') or {}).get('simulation_id')
        if simulation_id in wanted and task.get('status') in _ACTIVE_TASKS:
            active.add(simulation_id)
    for simulation_id in wanted:
        process = SimulationRunner._processes.get(simulation_id)
        if process is not None and process.poll() is None:
            active.add(simulation_id)
        monitor = SimulationRunner._monitor_threads.get(simulation_id)
        if monitor is not None and monitor.is_alive():
            active.add(simulation_id)
        lock = SimulationRunner._finalization_lock(simulation_id)
        if not lock.acquire(blocking=False):
            active.add(simulation_id)
            continue
        try:
            state = SimulationRunner.get_run_state(simulation_id)
            if state and state.runner_status in _ACTIVE_RUNNER:
                active.add(simulation_id)
        finally:
            lock.release()
    return sorted(active)


def _forget(simulation_id: str) -> None:
    """Drops in-memory state for a removed simulation, so nothing serves it from cache."""
    SimulationRunner._run_states.pop(simulation_id, None)
    SimulationRunner._graph_memory_enabled.pop(simulation_id, None)


def delete_project_runs(
    project_id: str, simulation_ids: Optional[List[str]] = None
) -> Dict[str, List[str]]:
    """
    Removes every simulation folder of the project and every report of those simulations.
    Returns what was removed. Unsafe ids remove nothing. The caller checks
    active_simulations first; a run that started finalizing since raises
    SimulationBusyError (reports may be gone by then, the simulation is kept).
    """
    removed: Dict[str, List[str]] = {"simulations": [], "reports": []}
    if not is_safe_id(project_id):
        return removed
    _sweep_doomed(_reports_dir())
    _sweep_doomed(_simulations_dir())
    if simulation_ids is None:
        simulation_ids = find_project_simulations(project_id)
    if not simulation_ids:
        return removed

    reports = _find_reports(simulation_ids)
    reports_base = _reports_dir()
    for report_id in reports["folders"]:
        if _remove_tree(reports_base, report_id):
            removed["reports"].append(report_id)
    for report_id in reports["files"]:
        gone = _remove_file(reports_base, report_id, 'json')
        gone = _remove_file(reports_base, report_id, 'md') or gone
        if gone:
            removed["reports"].append(report_id)

    simulations_base = _simulations_dir()
    for simulation_id in simulation_ids:
        # Held while the folder goes, so a finalizing run cannot write into it. Never
        # waited for: the caller holds the graph lock, which finalization can take.
        lock = SimulationRunner._finalization_lock(simulation_id)
        if not lock.acquire(blocking=False):
            raise SimulationBusyError(f"Simulation still finishing: {simulation_id}")
        try:
            if _remove_tree(simulations_base, simulation_id):
                removed["simulations"].append(simulation_id)
            _forget(simulation_id)
        finally:
            lock.release()

    logger.info(
        "Removed project runs: project=%s simulations=%d reports=%d",
        project_id,
        len(removed["simulations"]),
        len(removed["reports"]),
    )
    return removed
