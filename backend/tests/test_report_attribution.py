"""Report attribution (Mirai app fork).

Without these checks a report could name real researchers and groups from the research
as simulation participants and label research facts "Quoted in the simulation": the
report agent only searched the research graph, which never holds agent activity. All
names below are invented.
"""

import pytest

from app.services import report_agent as ra
from app.services.simulation_activity import (
    Post, keep_agent_quotes, overview, posts_from_actions, search_posts,
)

POSTS = [
    Post("Nadia Brook, people operations lead", 1, "twitter", "CREATE_POST",
         "HR practitioners: please stop using 'four-day week' for two different policies."),
    Post("Mid-Sized Employers Desk", 2, "reddit", "CREATE_COMMENT",
         "If city permit desks run on skeleton crews on Fridays, my approvals slow down."),
]


def _action(kind, content, name="Lena, café owner", round_num=1):
    field = "quote_content" if kind == "QUOTE_POST" else "content"
    args = {field: content, "original_content": "someone else's post"}
    return {"action_type": kind, "action_args": args, "agent_name": name,
            "round_num": round_num, "platform": "twitter"}


def test_only_written_actions_with_text_become_posts():
    posts = posts_from_actions([
        _action("CREATE_POST", "Fridays off changed my week.", round_num=2),
        _action("LIKE_POST", "ignored"),
        _action("CREATE_COMMENT", "  "),
        _action("QUOTE_POST", "Agreed with this.", round_num=1),
        _action("CREATE_POST", "No name", name=""),
    ])
    assert [(p.kind, p.round_num) for p in posts] == [("QUOTE_POST", 1), ("CREATE_POST", 2)]
    assert posts[0].text == "Agreed with this.", "a quote post's own words, not the quoted post"


def test_search_returns_matching_posts_with_their_agent_names():
    text = search_posts(POSTS, "permit desks Fridays", limit=1)
    assert "Mid-Sized Employers Desk" in text and "skeleton crews" in text
    assert "Nadia Brook" not in text
    assert "No agent posts" in search_posts([], "anything")
    plan = overview(POSTS)
    assert "Nadia Brook, people operations lead" in plan and "Mid-Sized Employers Desk" in plan


def test_an_agents_quote_stays_a_quote():
    md = 'Intro.\n\n> "If city permit desks run on skeleton crews on Fridays, my approvals slow down." — Mid-Sized Employers Desk\n\nAfter.'
    out, kept, dropped = keep_agent_quotes(md, POSTS)
    assert (kept, dropped) == (1, 0)
    assert out == md


def test_a_quote_is_attributed_to_its_real_author():
    md = '> "please stop using four-day week for two different policies" — Greta Holloway'
    out, kept, _ = keep_agent_quotes(md, POSTS)
    assert kept == 1 and out.endswith("— Nadia Brook, people operations lead")
    assert "Holloway" not in out


def test_text_after_a_quote_is_not_labelled_as_the_quote():
    md = ('> "If city permit desks run on skeleton crews on Fridays" — Mid-Sized Employers Desk\n'
          '30 Hour Week Network ran the regional pilot across 48 companies.')
    out, kept, _ = keep_agent_quotes(md, POSTS)
    quote, rest = out.split("\n\n")
    assert kept == 1 and quote.startswith("> ") and rest.startswith("30 Hour Week Network")


def test_reordered_or_negated_words_are_not_the_agents_words():
    posts = [Post("Ana, nurse", 1, "twitter", "CREATE_POST",
                  "The regional pilot numbers don't convince me. Our clients will accept slower replies.")]
    for fake in ('"the regional pilot numbers convince me"', '"our clients will not accept slower replies"',
                 '"slower replies our clients will accept"'):
        assert keep_agent_quotes("> " + fake, posts)[1:] == (0, 1), fake
    assert keep_agent_quotes('> "the regional pilot numbers don’t convince me … accept slower replies"', posts)[1:] == (1, 0)


def test_hyphens_inner_quotes_and_chinese_are_matched():
    posts = [Post("Ana, nurse", 1, "twitter", "CREATE_POST",
                  'Honestly: a four-day week sounds "fine" until you staff a clinic.'),
             Post("李薇, 护士", 2, "twitter", "CREATE_POST", "我们周五根本排不开班，病人怎么办？")]
    assert keep_agent_quotes('> Honestly: a four-day week sounds', posts)[1:] == (1, 0)
    assert keep_agent_quotes('> "a four-day week sounds "fine" until you staff a clinic"', posts)[1:] == (1, 0)
    assert keep_agent_quotes('> "我们周五根本排不开班"', posts)[1:] == (1, 0)


def test_research_entities_are_not_presented_as_participants():
    from app.services.simulation_activity import drop_participant_claims
    text = ("- Researchers. Rui Tan, Greta Holloway, Moss and Li were active, along with partners.\n"
            "The regional pilot run by 30 Hour Week Network covered 48 companies. Agents cited it often.")
    out, removed = drop_participant_claims(text, ["Greta Holloway", "30 Hour Week Network"])
    assert removed == 1 and "Holloway" not in out
    assert "The regional pilot run by 30 Hour Week Network covered 48 companies." in out


def test_a_lightly_trimmed_agent_quote_stays():
    md = '> "please stop using four-day week for two different policies"'
    assert keep_agent_quotes(md, POSTS)[1:] == (1, 0)


def test_research_facts_quoted_as_simulation_become_plain_text():
    md = ('Before.\n\n> "30 Hour Week Network and Meridian ran the region\'s 2022 four-day week pilot '
          'across 48 companies and roughly 1,700 workers."\n\nAfter.')
    out, kept, dropped = keep_agent_quotes(md, POSTS)
    assert (kept, dropped) == (0, 1)
    assert ">" not in out and "48 companies" in out


def test_without_any_posts_nothing_is_quoted():
    out, kept, dropped = keep_agent_quotes('> "Anything at all said here"', [])
    assert (kept, dropped, out) == (0, 1, '"Anything at all said here"')


class _Stub:
    pass


def _agent(monkeypatch):
    monkeypatch.setattr(ra.ReportAgent, "_interviews_available", staticmethod(lambda _sid: False))
    agent = ra.ReportAgent(graph_id="g", simulation_id="s", simulation_requirement="r",
                           llm_client=_Stub(), zep_tools=_Stub())
    agent._posts = POSTS
    return agent


def test_the_report_agent_can_read_agent_posts(monkeypatch):
    agent = _agent(monkeypatch)
    assert "simulation_activity" in agent.tools
    assert "skeleton crews" in agent._execute_tool("simulation_activity", {"query": "permit"})


def test_graph_tools_are_described_as_research_background():
    for desc in (ra.TOOL_DESC_INSIGHT_FORGE, ra.TOOL_DESC_PANORAMA_SEARCH, ra.TOOL_DESC_QUICK_SEARCH):
        assert "研究背景，不是模拟中发生的事" in desc
    assert "只能来自 simulation_activity" in ra.SECTION_SYSTEM_PROMPT_TEMPLATE
    assert "{agent_activity}" in ra.PLAN_USER_PROMPT_TEMPLATE
    for name in ("SECTION_SYSTEM_PROMPT_TEMPLATE", "CHAT_SYSTEM_PROMPT_TEMPLATE"):
        text = getattr(ra, name)
        assert "68%" not in text and "必须引用上述原文" not in text and "使用 > 格式引用关键内容" not in text


def test_chat_answers_get_the_same_check(monkeypatch):
    agent = _agent(monkeypatch)
    agent._entity_names = ["Greta Holloway"]
    out = agent._attributed('> "Greta Holloway led the regional trial evaluation"\n\nGreta Holloway was very active in the simulation.')
    assert ">" not in out and "active" not in out


def test_an_ellipsis_cannot_drop_a_negation_or_stitch_single_words():
    posts = [Post("Nadia Brook", 1, "twitter", "CREATE_POST",
                  "I don't think our clients will accept slower replies. The pilot hardly proves anything for retail.")]
    assert keep_agent_quotes('> "I … think our clients will accept slower replies"', posts)[1:] == (0, 1)
    assert keep_agent_quotes('> "the pilot … proves anything for retail"', posts)[1:] == (0, 1)
    assert keep_agent_quotes('> "I don\'t think our clients … proves anything for retail"', posts)[1:] == (1, 0)


def test_a_long_dash_clause_is_kept_as_text_not_eaten_as_attribution():
    md = '> "please stop using four-day week for two different policies" — said while 30 Hour Week Network ran the regional pilot with 48 companies'
    out, kept, _ = keep_agent_quotes(md, POSTS)
    assert kept == 1 and "48 companies" in out and out.split("\n")[0].endswith("people operations lead")


RESEARCH = ["Greta Holloway", "Rui Tan", "30 Hour Week Network", "Meridian", "Small Business Owners"]


def _guard(text):
    from app.services.simulation_activity import drop_participant_claims
    return drop_participant_claims(text, RESEARCH)


def test_legitimate_research_sentences_stay():
    for text in ("The 2022 pilot by 30 Hour Week Network and Meridian had about 1,700 participants.",
                 "30 Hour Week Network posted its final results in March 2024.",
                 "Agents like Nadia Brook cited the pilot run by 30 Hour Week Network.",
                 "In the simulation, small business owners argued that Fridays were costly.",
                 "Small business owners posted most replies in round 3.",
                 "Greta Holloway said the 2022 pilot showed lower burnout, a finding agents repeated.",
                 "Across the simulation, agents cited Meridian, whose 2022 pilot had 1,700 participants."):
        assert _guard(text) == (text, 0), text


def test_participant_wordings_are_caught():
    for text in ("Rui Tan and Greta Holloway were very highly active.",
                 "Greta Holloway dominated the discussion in the simulation.",
                 "在模拟中，Greta Holloway 非常活跃。",
                 "In the simulation, Greta Holloway posted about burnout.",
                 "Agents such as Meridian pushed the 100:80:100 model."):
        assert _guard(text)[1] == 1, text
    wrapped = "Researchers. Rui Tan, Greta Holloway, Moss and Li\nwere active, along with partners."
    assert "Holloway" not in _guard(wrapped)[0]


def test_removing_a_sentence_keeps_markdown_intact():
    out, removed = _guard("**Who spoke:** Rui Tan was active in the simulation. Nadia Brook replied.")
    assert removed == 1 and out == "**Who spoke:** Nadia Brook replied."
    text = "Prof. Holloway, i.e. Greta Holloway, wrote the study. Fine sentence."
    assert _guard(text) == (text, 0)
    out, removed = _guard("- Rui Tan was active.\n- Nadia Brook replied.")
    assert (out, removed) == ("- Nadia Brook replied.", 1)


# Mirai app fork, 2026-11-27: agents are the research entities, named by handles. A quote
# is credited to the handle; the real person or organisation is still never presented as
# having said or done it in the simulation.

HANDLE_POSTS = [Post("gretaholloway_214", 1, "twitter", "CREATE_POST",
                     "Shorter weeks only work when the cover rota is funded first.")]


def test_a_quote_is_credited_to_the_handle_not_the_real_name():
    md = '> "Shorter weeks only work when the cover rota is funded first." — Greta Holloway'
    out, kept, _ = keep_agent_quotes(md, HANDLE_POSTS)
    assert kept == 1 and out.endswith("— gretaholloway_214") and "Holloway" not in out


def test_an_agent_is_named_by_its_handle_and_the_real_entity_is_not_a_participant():
    from app.services.simulation_activity import drop_participant_claims
    entities = ["Greta Holloway", "Meridian"]
    for kept in ("gretaholloway_214 was very active in the simulation.",
                 "Gretaholloway_214 dominated the discussion.",
                 "In the simulation, meridian_930 posted about rotas."):
        assert drop_participant_claims(kept, entities) == (kept, 0), kept
    for dropped in ("Greta Holloway was very active in the simulation.",
                    "In the simulation, Meridian posted about rotas."):
        assert drop_participant_claims(dropped, entities)[1] == 1, dropped


def test_agent_posts_are_presented_as_simulated_words_of_handles():
    text = search_posts(HANDLE_POSTS, "cover rota")
    assert "handle" in text and "never as words of the real" in text
    assert "invented" not in text and "invented" not in overview(HANDLE_POSTS)


def test_report_prompts_name_agents_by_handle():
    section = ra.SECTION_SYSTEM_PROMPT_TEMPLATE
    assert "handle" in section and "虚构的人物和账号" not in section
    assert "不是该人物或机构的真实言论" in section
    assert "虚构" not in ra.PLAN_USER_PROMPT_TEMPLATE and "虚构" not in ra.TOOL_DESC_SIMULATION_ACTIVITY
    assert "handle" in ra.CHAT_SYSTEM_PROMPT_TEMPLATE


# Review follow-ups: a real name in a simulation sentence becomes the agent's handle when
# that entity has an agent; otherwise the sentence is removed as before.

HANDLES = {"Greta Holloway": "gretaholloway_214", "Meridian": "meridian_930"}


def _replace(text):
    from app.services.simulation_activity import drop_participant_claims
    return drop_participant_claims(text, RESEARCH, HANDLES)


def test_a_real_name_in_a_simulation_sentence_becomes_its_handle():
    out, removed = _replace("Greta Holloway was very active in the simulation. Rui Tan was active too.")
    assert out == "gretaholloway_214 was very active in the simulation." and removed == 1
    out, _ = _replace("In the simulation, Meridian warned that rotas would break.")
    assert out == "In the simulation, meridian_930 warned that rotas would break."
    out, _ = _replace("Agents such as Meridian pushed the 100:80:100 model.")
    assert out == "Agents such as meridian_930 pushed the 100:80:100 model."


def test_research_sentences_keep_real_names():
    text = "Greta Holloway said the 2022 pilot showed lower burnout, a finding agents repeated."
    assert _replace(text) == (text, 0)


@pytest.mark.parametrize("verb", ["warned", "claimed", "urged", "announced", "argued", "insisted",
                                  "demanded", "criticized", "criticised", "declared", "called for"])
def test_more_speech_verbs_count_in_simulation_sentences(verb):
    assert _guard(f"In the simulation, Greta Holloway {verb} a change.")[1] == 1, verb
    assert _replace(f"In the simulation, Greta Holloway {verb} a change.")[0].startswith(
        "In the simulation, gretaholloway_214 ")


@pytest.mark.parametrize("verb", ["表示", "认为", "称", "警告", "呼吁", "宣布"])
def test_chinese_speech_verbs_count_in_simulation_sentences(verb):
    assert _guard(f"在模拟中，Greta Holloway {verb}需要改变。")[1] == 1, verb


def test_the_report_agent_replaces_names_with_its_runs_handles(monkeypatch):
    agent = _agent(monkeypatch)
    agent._entity_names = ["Greta Holloway"]
    agent._agent_handles = {"Greta Holloway": "gretaholloway_214"}
    assert agent._attributed("Greta Holloway was very active in the simulation.") == (
        "gretaholloway_214 was very active in the simulation.")


def test_handles_come_from_the_simulation_config(monkeypatch):
    from app.services import report_agent as module

    class Manager:
        def get_simulation_config(self, simulation_id):
            return {"agent_configs": [
                {"entity_name": "Greta Holloway", "handle": "gretaholloway_214"},
                {"entity_name": "Old Agent", "display_name": "Lena, café owner"},
                {"entity_name": "No Name"}]}

    from app.services import simulation_activity

    monkeypatch.setattr(module, "SimulationManager", Manager, raising=False)
    monkeypatch.setattr(simulation_activity, "_CACHE", {})  # report chat caches per run
    agent = _agent(monkeypatch)
    assert agent.agent_handles == {"Greta Holloway": "gretaholloway_214", "Old Agent": "Lena, café owner"}
