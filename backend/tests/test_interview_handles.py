"""The report agent's interview tool names agents by handle, never by the real entity
(Mirai app fork, 2026-11-27; see MODIFICATIONS.md). All names below are invented."""

REAL = "Northbridge Ferry Company"
HANDLE = "northbridgeferry_318"

def _tools(llm):
    from app.services.zep_tools import ZepToolsService

    tools = ZepToolsService.__new__(ZepToolsService)
    tools._llm_client = llm
    return tools


def test_interview_selection_lists_agents_by_handle():
    seen = {}

    class LLM:
        def chat_json(self, messages, temperature=None):
            seen["prompt"] = messages[-1]["content"]
            return {"selected_indices": [0], "reasoning": "ok"}

    profiles = [
        {"realname": REAL, "username": HANDLE, "bio": "Runs the island ferries."},
        {"realname": "Valdoria Port Authority", "username": "", "bio": ""},
    ]
    _tools(LLM())._select_agents_for_interview(profiles, "delays", "", 2)
    assert HANDLE in seen["prompt"]
    assert REAL not in seen["prompt"] and "Valdoria Port Authority" not in seen["prompt"]
    assert "Agent_1" in seen["prompt"]


def test_an_interview_is_credited_to_the_handle_never_the_real_name():
    from app.services.zep_tools import interview_agent_name

    assert interview_agent_name({"realname": REAL, "username": HANDLE}, 3) == HANDLE
    assert interview_agent_name({"realname": REAL, "username": " "}, 3) == "Agent_3"
