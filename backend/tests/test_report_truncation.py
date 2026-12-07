"""A section reply cut at the token limit is continued (Mirai app fork).

Without it a section could end mid-word ("Longer chec", "alongside the earl").
"""

from app.services import report_agent as ra
from app.services.agent_identity import readable_role


class _LLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.last_finish_reason = None

    def chat(self, messages, temperature, max_tokens):
        self.calls.append((messages, max_tokens))
        text, self.last_finish_reason = self.replies.pop(0)
        return text


class _Stub:
    pass


def _agent(monkeypatch, llm):
    monkeypatch.setattr(ra.ReportAgent, "_interviews_available", staticmethod(lambda _sid: False))
    return ra.ReportAgent(graph_id="g", simulation_id="s", simulation_requirement="r",
                          llm_client=llm, zep_tools=_Stub())


def test_a_cut_reply_is_continued_where_it_stopped(monkeypatch):
    llm = _LLM([("Final Answer: Longer chec", "length"), ("klists went to the forum.", "stop")])
    out = _agent(monkeypatch, llm)._chat_complete([{"role": "user", "content": "write"}], 0.5)
    assert out == "Final Answer: Longer checklists went to the forum."
    continuation = llm.calls[1][0]
    assert continuation[-2] == {"role": "assistant", "content": "Final Answer: Longer chec"}
    assert all(max_tokens == ra.ReportAgent.SECTION_MAX_TOKENS for _, max_tokens in llm.calls)


def test_a_complete_reply_is_not_continued_and_continuing_is_bounded(monkeypatch):
    llm = _LLM([("Final Answer: done.", "stop")])
    assert _agent(monkeypatch, llm)._chat_complete([], 0.5) == "Final Answer: done."
    assert len(llm.calls) == 1
    llm = _LLM([("a", "length"), ("b", "length"), ("c", "length"), ("d", "stop")])
    assert _agent(monkeypatch, llm)._chat_complete([], 0.5) == "abc"


def test_role_labels_are_cut_at_a_word_boundary():
    label = readable_role("Volunteer workplace advocacy and peer education network")
    assert label == "Volunteer workplace advocacy and peer"
    assert readable_role("Civil society policy advocacy and public affairs") == "Civil society policy advocacy and public"
    assert len(readable_role("A" * 60)) == 40


class _RawLLM(_LLM):
    """Returns cleaned text but keeps the raw text, like LLMClient."""

    def chat(self, messages, temperature, max_tokens):
        self.calls.append((messages, max_tokens))
        raw, self.last_finish_reason = self.replies.pop(0)
        self.last_raw_text = raw
        return raw.strip()


def test_a_restarted_final_answer_does_not_discard_the_first_part(monkeypatch):
    llm = _LLM([("Final Answer: Long section. Longer chec", "length"),
                ("Final Answer: klists went to the forum.", "stop")])
    out = _agent(monkeypatch, llm)._chat_complete([], 0.5)
    assert out.split("Final Answer:")[-1].strip() == "Long section. Longer checklists went to the forum."


def test_line_breaks_at_the_cut_are_kept_and_repeats_dropped(monkeypatch):
    llm = _RawLLM([("Final Answer: The forum agreed.\n\n", "max_tokens"), ("## Risks\nNone.", "stop")])
    assert _agent(monkeypatch, llm)._chat_complete([], 0.5) == "Final Answer: The forum agreed.\n\n## Risks\nNone."
    joined = ra.ReportAgent._join_continuation("…the city published its baseline figures", " published its baseline figures in March.")
    assert joined == "…the city published its baseline figures in March."
    assert ra.ReportAgent._join_continuation("a", '<tool_call>{"name": "x"}</tool_call>b') == "ab"


def test_filler_words_are_not_left_at_the_end_of_a_label():
    assert readable_role("Head of the regional department for the city council") == "Head of the regional department"
    assert readable_role("The " + "x" * 50) == "Participant"
