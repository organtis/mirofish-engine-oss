"""Bounded retention for engine logs and finished tasks. Added 2026-11-20 (Mirai app
fork, privacy); see MODIFICATIONS.md.

The engine's log files carry user text (entity and project names, model output snippets)
and were never pruned; finished tasks kept their progress messages (entity names) in
memory for the life of the process. Log files now live at most ENGINE_LOG_RETENTION_DAYS
(default 14, provisional) days, pruned at startup and at each daily rollover; finished
tasks are dropped 24 hours after they finished.
"""

import logging
import os
import time
from datetime import datetime, timedelta
from logging.handlers import TimedRotatingFileHandler

import pytest

from app.models.task import TaskManager, TaskStatus
from app.utils import logger as engine_logger

DAY = 24 * 3600


def _file(directory, name, age_days, now):
    path = directory / name
    path.write_text("[2026-11-01] INFO entity 'Acme Corp' processed\n")
    os.utime(path, (now - age_days * DAY, now - age_days * DAY))
    return path


# --- retention setting ----------------------------------------------------------------

def test_retention_defaults_to_14_days(monkeypatch):
    monkeypatch.delenv("ENGINE_LOG_RETENTION_DAYS", raising=False)
    assert engine_logger.log_retention_days() == 14


@pytest.mark.parametrize("value,expected", [
    ("7", 7), (" 30 ", 30), ("0", 14), ("-3", 14), ("abc", 14), ("", 14),
])
def test_retention_reads_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("ENGINE_LOG_RETENTION_DAYS", value)
    assert engine_logger.log_retention_days() == expected


# --- pruning --------------------------------------------------------------------------

def test_prune_removes_only_old_engine_log_files(tmp_path):
    now = time.time()
    old_legacy = _file(tmp_path, "2026-10-01.log", 20, now)
    old_legacy_backup = _file(tmp_path, "2026-10-01.log.3", 20, now)
    old_rotated = _file(tmp_path, "engine.log.2026-10-02", 15, now)
    recent_legacy = _file(tmp_path, "2026-11-15.log", 2, now)
    recent_rotated = _file(tmp_path, "engine.log.2026-11-18", 1, now)
    active = _file(tmp_path, "engine.log", 30, now)  # the open file is never removed
    unrelated = _file(tmp_path, "notes.txt", 30, now)

    removed = engine_logger.prune_logs(str(tmp_path), 14, now=now)

    assert sorted(os.path.basename(p) for p in removed) == [
        "2026-10-01.log", "2026-10-01.log.3", "engine.log.2026-10-02",
    ]
    for path in (old_legacy, old_legacy_backup, old_rotated):
        assert not path.exists()
    for path in (recent_legacy, recent_rotated, active, unrelated):
        assert path.exists()


def test_prune_never_follows_symlinks(tmp_path):
    now = time.time()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = _file(outside, "keep.txt", 30, now)
    logs = tmp_path / "logs"
    logs.mkdir()
    os.symlink(target, logs / "2026-01-01.log")
    engine_logger.prune_logs(str(logs), 14, now=now)
    assert target.exists()


def test_prune_of_a_missing_directory_is_a_no_op(tmp_path):
    assert engine_logger.prune_logs(str(tmp_path / "missing"), 14) == []


# --- the handler ----------------------------------------------------------------------

def test_handler_rotates_daily_and_prunes_at_startup(tmp_path):
    now = time.time()
    old = _file(tmp_path, "2026-10-01.log", 20, now)
    handler = engine_logger.build_file_handler(str(tmp_path), 14)
    try:
        assert isinstance(handler, TimedRotatingFileHandler)
        assert handler.when == "MIDNIGHT"
        assert handler.backupCount == 13  # today's file plus 13 earlier days
        assert os.path.basename(handler.baseFilename) == "engine.log"
        assert not old.exists()
    finally:
        handler.close()


def test_rollover_prunes_old_files(tmp_path):
    handler = engine_logger.build_file_handler(str(tmp_path), 14)
    try:
        old = _file(tmp_path, "2026-10-01.log", 20, time.time())
        handler.doRollover()
        assert not old.exists()
    finally:
        handler.close()


def test_all_engine_loggers_share_one_file_handler():
    first = engine_logger.setup_logger("mirofish.test_retention_a")
    second = engine_logger.setup_logger("mirofish.test_retention_b")
    file_handlers = [
        [h for h in lg.handlers if isinstance(h, logging.FileHandler)] for lg in (first, second)
    ]
    assert len(file_handlers[0]) == 1 and len(file_handlers[1]) == 1
    assert file_handlers[0][0] is file_handlers[1][0]
    assert isinstance(file_handlers[0][0], TimedRotatingFileHandler)


# --- finished tasks -------------------------------------------------------------------

@pytest.fixture
def tasks(monkeypatch):
    manager = TaskManager()
    monkeypatch.setattr(manager, "_tasks", {})
    return manager


def _age(manager, task_id, hours):
    manager.get_task(task_id).updated_at = datetime.now() - timedelta(hours=hours)
    manager.get_task(task_id).created_at = datetime.now() - timedelta(hours=hours + 1)


def test_finished_tasks_are_dropped_a_day_after_they_finish(tasks):
    done_old = tasks.create_task("graph_build")
    tasks.complete_task(done_old, {"entities": ["Acme Corp"]})
    _age(tasks, done_old, 25)
    failed_old = tasks.create_task("report")
    tasks.fail_task(failed_old, "Acme Corp lookup failed")
    _age(tasks, failed_old, 25)
    done_recent = tasks.create_task("graph_build")
    tasks.complete_task(done_recent, {})
    _age(tasks, done_recent, 2)
    running_old = tasks.create_task("simulation_prepare")
    tasks.update_task(running_old, status=TaskStatus.PROCESSING, message="Acme Corp")
    _age(tasks, running_old, 48)
    # Long-running task that started long ago but finished recently: kept.
    done_late = tasks.create_task("report")
    tasks.complete_task(done_late, {})
    tasks.get_task(done_late).created_at = datetime.now() - timedelta(hours=30)

    tasks.create_task("ontology")  # creating a task prunes

    remaining = {t["task_id"] for t in tasks.list_tasks()}
    assert done_old not in remaining
    assert failed_old not in remaining
    assert {done_recent, running_old, done_late} <= remaining


# --- review follow-up: gunicorn forks workers from a master that already built the handler

def _stale_inherited_handler(tmp_path):
    """A handler as a replacement worker inherits it: rollover time in the past, the
    stream still open on the file an earlier worker already rotated away."""
    handler = engine_logger.build_file_handler(str(tmp_path), 14)
    base = handler.baseFilename
    handler.stream.write("old worker\n")
    handler.stream.flush()
    rotated = handler.rotation_filename(
        base + "." + time.strftime(handler.suffix, time.localtime(time.time() - 2 * DAY))
    )
    os.rename(base, rotated)
    handler.rolloverAt = int(time.time()) - DAY
    return handler, base, rotated


def _emit(handler, message):
    handler.handle(logging.LogRecord("mirofish", logging.INFO, __file__, 1, message, None, None))


def test_reopen_after_fork_writes_to_the_live_file(tmp_path):
    handler, base, rotated = _stale_inherited_handler(tmp_path)
    try:
        handler.reopen()
        _emit(handler, "new worker line")
        assert "new worker line" in open(base).read()
        assert "new worker line" not in open(rotated).read()
        assert handler.rolloverAt > time.time()
    finally:
        handler.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_reopens_the_shared_handler(tmp_path, monkeypatch):
    handler, base, rotated = _stale_inherited_handler(tmp_path)
    monkeypatch.setattr(engine_logger, "_shared_handler", handler)
    try:
        pid = os.fork()
        if pid == 0:  # child: what a replacement gunicorn worker does
            try:
                _emit(handler, "line from the forked worker")
            finally:
                os._exit(0)
        os.waitpid(pid, 0)
        assert "line from the forked worker" in open(base).read()
        assert "line from the forked worker" not in open(rotated).read()
    finally:
        handler.close()
