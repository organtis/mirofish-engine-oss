"""The report never describes how it was written (Mirai app fork, 2026-12-06).

A report told readers that "the 20-post samples do not show the full 589-post
record", that opening posts "appear in rounds 0, 7 and 8" and what "the panorama search
returned". All of it came from what the writer was shown: tool results that counted the
posts in total and on show, labelled each post with its engine round, and printed graph
statistics, plus prompts that named the tools without saying the reader never sees them.
The writer now sees simulated time instead of rounds, no counts of the record, and a rule
against method talk. All names below are invented.
"""

import re

from app.services import report_agent as ra
from app.services import simulation_activity as sa
from app.services.zep_tools import (
    InsightForgeResult,
    InterviewResult,
    NodeInfo,
    PanoramaResult,
    SearchResult,
)

# interview_agents is left out of the rule: it is named only when it is offered.
TOOL_NAMES = ["simulation_activity", "insight_forge", "panorama_search", "quick_search"]


def _post(name, round_num, text, platform="twitter", kind="CREATE_POST"):
    return sa.Post(name=name, round_num=round_num, platform=platform, kind=kind, text=text)


def _record(n=589):
    posts = [_post("harbour_clinic_214", 0, "A four-day week starts at the harbour next month.")]
    for i in range(1, n):
        posts.append(_post(f"agent_{i % 40}", 1 + i % 40, f"Reply number {i} about Friday cover.",
                           kind="CREATE_COMMENT"))
    return posts


def test_activity_results_do_not_count_the_record_or_the_sample():
    text = sa.search_posts(_record(), "Friday cover", limit=20)
    assert "589" not in text
    assert "20 shown" not in text and "shown)" not in text
    assert not re.search(r"\bin total\b", text)


def test_activity_results_give_simulated_time_not_rounds():
    posts = [
        _post("harbour_clinic_214", 0, "A four-day week starts at the harbour next month."),
        _post("northbridge_462", 9, "Who covers the Friday sailings then?", kind="CREATE_COMMENT"),
        _post("valdoria_865", 34, "Caregivers need the written reasons most.", kind="CREATE_COMMENT"),
    ]
    text = sa.search_posts(posts, "Friday", limit=10, minutes_per_round=60)
    assert not re.search(r"\bround\b", text, re.I), text
    assert "opening post" in text
    # Round 9 starts 8 simulated hours in; round 34 starts 33 hours in (Day 2, 09:00).
    assert "Day 1, 08:00" in text
    assert "Day 2, 09:00" in text
    # Platform names are engine detail too.
    assert "twitter" not in text.lower()


def test_overview_has_no_rounds_or_record_size():
    text = sa.overview(_record(), minutes_per_round=60)
    assert "589" not in text
    assert not re.search(r"\brounds?\b", text, re.I), text


def test_opening_posts_are_one_post_across_platforms_and_old_relogs():
    opening = "A four-day week starts at the harbour next month."
    actions = [
        {"action_type": "CREATE_POST", "agent_name": "harbour_clinic_214", "round_num": 0,
         "platform": "twitter", "action_args": {"content": opening}},
        {"action_type": "CREATE_POST", "agent_name": "harbour_clinic_214", "round_num": 0,
         "platform": "reddit", "action_args": {"content": opening}},
        # Runs recorded before the fix logged each opening post again in a later round.
        {"action_type": "CREATE_POST", "agent_name": "harbour_clinic_214", "round_num": 7,
         "platform": "twitter", "action_args": {"content": opening}},
        {"action_type": "CREATE_POST", "agent_name": "harbour_clinic_214", "round_num": 8,
         "platform": "reddit", "action_args": {"content": opening}},
        {"action_type": "CREATE_COMMENT", "agent_name": "northbridge_462", "round_num": 8,
         "platform": "reddit", "action_args": {"content": "Who covers Fridays?"}},
    ]
    posts = sa.posts_from_actions(actions)
    assert [p.text for p in posts].count(opening) == 1
    assert posts[0].round_num == 0
    assert any(p.text == "Who covers Fridays?" for p in posts)


def test_a_later_post_with_new_words_is_kept():
    actions = [
        {"action_type": "CREATE_POST", "agent_name": "northbridge_462", "round_num": 3,
         "platform": "twitter", "action_args": {"content": "Fridays again."}},
        {"action_type": "CREATE_POST", "agent_name": "northbridge_462", "round_num": 5,
         "platform": "twitter", "action_args": {"content": "Fridays again."}},
    ]
    # Only opening posts are collapsed: an agent may repeat itself later in the run.
    assert len(sa.posts_from_actions(actions)) == 2


def test_writing_prompts_forbid_method_talk():
    for name in ["PLAN_SYSTEM_PROMPT", "SECTION_SYSTEM_PROMPT_TEMPLATE"]:
        text = getattr(ra, name)
        assert ra.METHOD_TALK_RULE in text, name
    rule = ra.METHOD_TALK_RULE
    for tool in TOOL_NAMES:
        assert tool in rule
    for english in ["round", "sample", "search"]:
        assert english in rule
    assert "Final Answer" in ra.REACT_OBSERVATION_TEMPLATE
    assert "工具名称" in ra.REACT_OBSERVATION_TEMPLATE


def test_plan_prompt_shows_no_graph_counts():
    assert "{total_nodes}" not in ra.PLAN_USER_PROMPT_TEMPLATE
    assert "{total_edges}" not in ra.PLAN_USER_PROMPT_TEMPLATE


def test_graph_tool_results_print_no_statistics():
    search = SearchResult(facts=["Ireland has a right to request remote work."], edges=[],
                          nodes=[], query="q", total_count=317)
    insight = InsightForgeResult(query="q", simulation_requirement="r", sub_queries=["s"],
                                 semantic_facts=["fact"], total_facts=211, total_entities=93,
                                 total_relationships=478)
    panorama = PanoramaResult(query="q", all_nodes=[NodeInfo("u", "Harbour", ["Entity", "Org"], "", {})],
                              active_facts=["fact"], total_nodes=641, total_edges=1289,
                              active_count=377, historical_count=58)
    interview = InterviewResult(interview_topic="t", interview_questions=[], total_agents=50,
                                interviewed_count=5)
    for result, numbers in [(search, ["317"]), (insight, ["211", "93", "478"]),
                            (panorama, ["641", "1289", "377", "58"]), (interview, ["50"])]:
        text = result.to_text()
        for n in numbers:
            assert not re.search(rf"\b{n}\b", text), (type(result).__name__, n, text)
        assert "预测" not in text, text
        assert "模拟结果原文" not in text, text


def test_report_agent_formats_times_with_the_runs_round_length(monkeypatch):
    class _Stub:
        pass

    monkeypatch.setattr(ra.ReportAgent, "_interviews_available", staticmethod(lambda _sid: False))
    agent = ra.ReportAgent(graph_id="g", simulation_id="s", simulation_requirement="r",
                           llm_client=_Stub(), zep_tools=_Stub())
    agent._posts = [_post("northbridge_462", 3, "Who covers the Friday sailings then?")]
    agent._minutes_per_round = 120
    text = agent._execute_tool("simulation_activity", {"query": "Friday"})
    # Round 3 starts 2 rounds of 120 minutes in.
    assert "Day 1, 04:00" in text, text
