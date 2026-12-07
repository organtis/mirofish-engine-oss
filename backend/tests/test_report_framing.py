"""Report framing and tools (Mirai app fork).

Upstream prompts let a report be titled "A Forecast of…" and say "The simulation
predicts…", and tell readers interviews failed because the simulation had already exited.
"""

import re

from app.services import report_agent as ra

PROHIBITION_MARKER = "绝不把模拟称为预测"


def _prediction_mentions_outside_the_rule(text: str) -> list[str]:
    lines = [line for line in text.splitlines() if "预测" in line or "预报" in line]
    return [line for line in lines if PROHIBITION_MARKER not in line and "不是预测" not in line
            and "不做预测" not in line and "不得称之为预测" not in line and "不是对现实世界的预测" not in line]


def test_prompts_frame_the_report_as_a_simulation():
    for name in ["PLAN_SYSTEM_PROMPT", "PLAN_USER_PROMPT_TEMPLATE", "SECTION_SYSTEM_PROMPT_TEMPLATE",
                 "CHAT_SYSTEM_PROMPT_TEMPLATE"]:
        text = getattr(ra, name)
        assert "未来预测报告" not in text, name
        assert _prediction_mentions_outside_the_rule(text) == [], (name, _prediction_mentions_outside_the_rule(text))
    for name in ["PLAN_SYSTEM_PROMPT", "SECTION_SYSTEM_PROMPT_TEMPLATE"]:
        text = getattr(ra, name)
        assert PROHIBITION_MARKER in text, name
        assert re.search(r"forecast", text), name


class _Stub:
    pass


def _agent(monkeypatch, alive: bool):
    monkeypatch.setattr(ra.ReportAgent, "_interviews_available", staticmethod(lambda _sid: alive))
    return ra.ReportAgent(graph_id="g", simulation_id="s", simulation_requirement="r",
                          llm_client=_Stub(), zep_tools=_Stub())


def test_no_interview_tool_without_a_running_simulation(monkeypatch):
    agent = _agent(monkeypatch, alive=False)
    assert "interview_agents" not in agent.tools
    assert "interview_agents" not in agent._get_tools_description()
    assert "interview_agents" not in agent._interview_advice()
    refusal = agent._execute_tool("interview_agents", {"interview_topic": "x"})
    assert "offline" not in refusal.lower() and "离线" not in refusal


def test_interview_tool_is_offered_while_the_simulation_runs(monkeypatch):
    agent = _agent(monkeypatch, alive=True)
    assert "interview_agents" in agent.tools
    assert "interview_agents" in agent._interview_advice()


def test_section_prompt_formats_with_and_without_interviews(monkeypatch):
    for alive in (False, True):
        agent = _agent(monkeypatch, alive=alive)
        prompt = ra.SECTION_SYSTEM_PROMPT_TEMPLATE.format(
            report_title="t", report_summary="s", simulation_requirement="r", section_title="c",
            tools_description=agent._get_tools_description(), interview_advice=agent._interview_advice(),
        )
        assert ("interview_agents" in prompt) == alive
