"""Per-stage models for the report and the prepare reasoning. Added 2026-11-20 (Mirai app fork); see MODIFICATIONS.md."""

import os
import subprocess
import sys

import pytest

from app.config import Config


def _config_value(tmp_path, name, extra):
    """Read in a fresh interpreter, so reloading app.config cannot leak into other tests."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
    env.update({"LLM_MODEL_NAME": "main-model", **extra})
    # cwd without a .env file, so override=True loading cannot change the result
    out = subprocess.run(
        [sys.executable, "-c", f"from app.config import Config; print(Config.{name})"],
        cwd=tmp_path,
        env={**env, "PYTHONPATH": os.getcwd()},
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("name", ["LLM_REPORT_MODEL_NAME", "LLM_PREPARE_MODEL_NAME"])
def test_stage_models_default_to_the_main_model_and_can_be_split(tmp_path, name):
    assert _config_value(tmp_path, name, {}) == "main-model"
    assert _config_value(tmp_path, name, {name: ""}) == "main-model"
    assert _config_value(tmp_path, name, {name: "stage-model"}) == "stage-model"


@pytest.fixture
def split_models(monkeypatch):
    monkeypatch.setattr(Config, "LLM_MODEL_NAME", "main-model")
    monkeypatch.setattr(Config, "LLM_AGENT_MODEL_NAME", "agent-model")
    monkeypatch.setattr(Config, "LLM_REPORT_MODEL_NAME", "report-model")
    monkeypatch.setattr(Config, "LLM_PREPARE_MODEL_NAME", "prepare-model")
    monkeypatch.setattr(Config, "LLM_API_KEY", "k")
    monkeypatch.setattr(Config, "ZEP_API_KEY", "z")


def test_report_agent_and_its_tools_use_the_report_model(monkeypatch, split_models):
    from app.services import report_agent as module
    from app.services import zep_tools

    monkeypatch.setattr(zep_tools, "get_zep_client", lambda key: object())
    monkeypatch.setattr(module.ReportAgent, "_interviews_available", staticmethod(lambda sid: False))
    agent = module.ReportAgent(graph_id="g", simulation_id="s", simulation_requirement="r")
    assert agent.llm.model == "report-model"
    assert agent.zep_tools.llm is agent.llm


def test_retrieval_tools_alone_use_the_report_model(monkeypatch, split_models):
    from app.services import zep_tools

    monkeypatch.setattr(zep_tools, "get_zep_client", lambda key: object())
    assert zep_tools.ZepToolsService().llm.model == "report-model"


def test_ontology_and_simulation_config_use_the_prepare_model(split_models):
    from app.services.ontology_generator import OntologyGenerator
    from app.services.simulation_config_generator import SimulationConfigGenerator

    assert OntologyGenerator().llm_client.model == "prepare-model"
    assert SimulationConfigGenerator().model_name == "prepare-model"


def test_profiles_keep_the_agent_model(monkeypatch, split_models):
    from app.services.oasis_profile_generator import OasisProfileGenerator

    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    assert OasisProfileGenerator().model_name == "agent-model"
