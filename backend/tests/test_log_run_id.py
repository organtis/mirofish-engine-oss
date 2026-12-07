"""Engine log lines carry the caller's run id. Added 2026-11-27 (Mirai app fork); see
MODIFICATIONS.md."""

import logging
import os
import subprocess
import sys
import threading

import pytest

from app import create_app
from app.utils import logger as engine_logger
from app.utils import usage

TOKEN = "t" * 40
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def capture():
    log = engine_logger.get_logger("mirofish.test_run_id")
    handler = _Capture()
    log.addHandler(handler)
    yield log, handler
    log.removeHandler(handler)


@pytest.fixture(autouse=True)
def _no_process_scope(monkeypatch):
    monkeypatch.setattr(usage, "_process_scope", None)


def _app(log):
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=TOKEN)

    @app.route("/api/test/log")
    def log_line():
        log.info("in request")
        worker = threading.Thread(target=usage.bind_context(lambda: log.info("in worker")))
        worker.start()
        worker.join()
        return {"ok": True}

    return app


def _auth(**extra):
    return {"Authorization": f"Bearer {TOKEN}", **extra}


def _runs(handler):
    return {r.getMessage(): r.run_id for r in handler.records}


def test_request_and_worker_thread_lines_carry_the_run_id(capture):
    log, handler = capture
    _app(log).test_client().get("/api/test/log", headers=_auth(**{"X-MiroFish-Run": "sim_4f2a"}))
    assert _runs(handler) == {"in request": "sim_4f2a", "in worker": "sim_4f2a"}


def test_lines_without_a_run_show_a_dash(capture):
    log, handler = capture
    _app(log).test_client().get("/api/test/log", headers=_auth())
    assert _runs(handler) == {"in request": "-", "in worker": "-"}


def test_invalid_header_is_not_logged(capture):
    log, handler = capture
    _app(log).test_client().get("/api/test/log", headers=_auth(**{"X-MiroFish-Run": "bad id!"}))
    assert set(_runs(handler).values()) == {"-"}


def test_run_id_is_gone_after_the_request(capture):
    log, handler = capture
    _app(log).test_client().get("/api/test/log", headers=_auth(**{"X-MiroFish-Run": "sim_1"}))
    log.info("after")
    assert _runs(handler)["after"] == "-"


def test_an_unbound_thread_has_no_run(capture):
    log, handler = capture
    tokens = usage.set_scope("sim_2", "graph")
    try:
        worker = threading.Thread(target=lambda: log.info("unbound"))
        worker.start()
        worker.join()
        log.info("bound")
    finally:
        usage.reset_scope(tokens)
    assert _runs(handler) == {"unbound": "-", "bound": "sim_2"}


def test_engine_log_format_shows_the_run_id(capture):
    log, handler = capture
    tokens = usage.set_scope("sim_3", "report")
    try:
        log.info("formatted")
    finally:
        usage.reset_scope(tokens)
    log.info("formatted without run")
    file_handler = engine_logger._shared_file_handler()
    lines = [file_handler.format(r) for r in handler.records]
    assert "[run=sim_3]" in lines[0]
    assert "[run=-]" in lines[1]


def test_format_tolerates_records_from_elsewhere():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "msg", None, None)
    if hasattr(record, "run_id"):
        del record.run_id
    assert "[run=-]" in engine_logger._shared_file_handler().format(record)


def _child(tmp_path, env_run):
    """What a simulation script does at startup, in a fresh interpreter: load the usage
    recorder by path, take the scope from the environment, then write the main log."""
    code = (
        "import importlib.util, os, sys\n"
        "backend = sys.argv[1]\n"
        "spec = importlib.util.spec_from_file_location('mirofish_usage', "
        "os.path.join(backend, 'app', 'utils', 'usage.py'))\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "mod.install_from_env()\n"
        "sys.path.insert(0, os.path.join(backend, 'scripts'))\n"
        "from action_logger import SimulationLogManager\n"
        "SimulationLogManager(sys.argv[2]).info('round done')\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MIROFISH_USAGE_")}
    if env_run:
        env.update({usage.RUN_ENV: env_run, usage.PURPOSE_ENV: "simulation",
                    usage.DIR_ENV: str(tmp_path / "usage")})
    subprocess.run([sys.executable, "-c", code, BACKEND, str(tmp_path)], env=env,
                   cwd=str(tmp_path), capture_output=True, text=True, check=True)
    return (tmp_path / "simulation.log").read_text(encoding="utf-8")


def test_simulation_subprocess_log_carries_the_run_id(tmp_path):
    text = _child(tmp_path, "sim_child")
    assert "[run=sim_child]" in text and "round done" in text


def test_simulation_subprocess_without_a_run_shows_a_dash(tmp_path):
    text = _child(tmp_path, None)
    assert "[run=-]" in text and "round done" in text
