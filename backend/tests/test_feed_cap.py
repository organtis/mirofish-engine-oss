"""FEED_MAX_COMMENTS_PER_POST (Mirai app fork, 2026-11-20): the OASIS feed stays bounded.

camel-oasis 0.2.5 attaches every comment of each post to the Reddit feed, indented, so
the observation grew with the run whatever the agent remembered. These tests run OASIS's
real Reddit platform (SQLite in a temp folder) and real agents against a stub model.
"""

import asyncio
import importlib
import json
import subprocess
import sys

import pytest
from oasis.social_agent.agent_environment import SocialEnvironment
from oasis.social_platform.platform import Platform
from oasis.social_platform.platform_utils import PlatformUtils

from app.services import feed_cap
from app.services.agent_memory import DEFAULT_WINDOW, cap_agent_memory
from app.services.feed_cap import (
    DEFAULT_MAX_COMMENTS,
    cap_comments,
    compact_json,
    feed_max_comments,
)
from test_agent_memory import RecordingModel, _assert_valid_context, _graph, _is_prefix

UPSTREAM_ADD_COMMENTS = PlatformUtils._add_comments_to_posts
UPSTREAM_GET_POSTS_ENV = SocialEnvironment.get_posts_env


@pytest.fixture(autouse=True)
def _restore_oasis():
    feed_cap.uninstall()
    yield
    feed_cap.uninstall()
    assert PlatformUtils._add_comments_to_posts is UPSTREAM_ADD_COMMENTS
    assert SocialEnvironment.get_posts_env is UPSTREAM_GET_POSTS_ENV


# --- setting -------------------------------------------------------------------------

def test_default_when_unset(monkeypatch):
    monkeypatch.delenv("FEED_MAX_COMMENTS_PER_POST", raising=False)
    assert feed_max_comments() == DEFAULT_MAX_COMMENTS


@pytest.mark.parametrize("raw,expected", [("3", 3), (" 12 ", 12), ("1", 1)])
def test_limit_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("FEED_MAX_COMMENTS_PER_POST", raw)
    assert feed_max_comments() == expected


@pytest.mark.parametrize("raw", ["0", "off", "None", "OFF"])
def test_limit_can_be_turned_off(monkeypatch, raw):
    monkeypatch.setenv("FEED_MAX_COMMENTS_PER_POST", raw)
    assert feed_max_comments() is None


@pytest.mark.parametrize("raw", ["-2", "abc", "2.5"])
def test_invalid_limit_falls_back_to_default(monkeypatch, raw):
    monkeypatch.setenv("FEED_MAX_COMMENTS_PER_POST", raw)
    assert feed_max_comments() == DEFAULT_MAX_COMMENTS


def test_off_patches_nothing():
    assert feed_cap.install(None) is False
    assert PlatformUtils._add_comments_to_posts is UPSTREAM_ADD_COMMENTS
    assert SocialEnvironment.get_posts_env is UPSTREAM_GET_POSTS_ENV


def test_install_twice_only_changes_the_limit():
    assert feed_cap.install(5) and feed_cap.install(2)
    patched = PlatformUtils._add_comments_to_posts
    assert patched is not UPSTREAM_ADD_COMMENTS
    assert PlatformUtils.__dict__["_mirofish_feed_originals"]["add_comments"] is (
        UPSTREAM_ADD_COMMENTS
    )
    assert PlatformUtils.__dict__["_mirofish_feed_limit"] == 2


# --- helpers -------------------------------------------------------------------------

def test_cap_keeps_the_newest_comments_in_posting_order():
    comments = [{"comment_id": i, "content": f"c{i}"} for i in (4, 1, 7, 3, 9, 2)]
    posts = [
        {"post_id": 1, "content": "p", "comments": comments},
        {"post_id": 2, "content": "q", "comments": []},
    ]
    out = cap_comments(posts, 3)
    assert [c["comment_id"] for c in out[0]["comments"]] == [4, 7, 9]
    assert out[0]["num_comments"] == 6
    assert out[1]["comments"] == [] and out[1]["num_comments"] == 0
    assert list(out[0]) == ["post_id", "content", "num_comments", "comments"]
    assert len(posts[0]["comments"]) == 6, "the input is not changed"


def test_compact_json_keeps_text_readable_and_falls_back_for_bad_unicode():
    assert compact_json([{"a": "çğü 四天"}]) == '[{"a":"çğü 四天"}]'
    text = compact_json([{"a": "x\ud800"}])  # a lone surrogate cannot be sent as UTF-8
    text.encode("utf-8")
    assert json.loads(text) == [{"a": "x\ud800"}]


# --- real Reddit platform ------------------------------------------------------------

POSTS = 5
USERS = 3
COMMENT = "I think the four-day week needs a pilot with shift workers first. " * 3


def _platform(tmp_path):
    # OASIS's Reddit platform as oasis.make builds it (oasis/environment/env.py).
    return Platform(
        db_path=str(tmp_path / "reddit.db"),
        recsys_type="reddit",
        allow_self_rating=True,
        show_score=True,
        max_rec_post_len=100,
        refresh_rec_post_count=5,
    )


class _Action:
    """SocialAction.refresh without the channel: asks the platform directly."""

    def __init__(self, platform, agent_id):
        self.platform = platform
        self.agent_id = agent_id

    async def refresh(self):
        return await self.platform.refresh(self.agent_id)


async def _seed(platform):
    for u in range(USERS):
        await platform.sign_up(u, (f"user{u}", f"User {u}", "bio"))
    for p in range(POSTS):
        await platform.create_post(p % USERS, f"Post {p}: the city moves to a four-day week.")
    await platform.update_rec_table()


async def _comment_round(platform, round_no):
    """Every user comments on every post once."""
    for p in range(1, POSTS + 1):
        for u in range(USERS):
            await platform.create_comment(u, (p, f"r{round_no} u{u}: {COMMENT}"))
    await platform.update_rec_table()


def _observations(tmp_path, rounds):
    tmp_path.mkdir(parents=True, exist_ok=True)

    async def run():
        platform = _platform(tmp_path)
        await _seed(platform)
        env = SocialEnvironment(_Action(platform, 0))
        sizes, last = [], None
        for r in range(rounds):
            await _comment_round(platform, r)
            last = await env.get_posts_env()
            sizes.append(len(last))
        platform.db.close()
        return sizes, last

    return asyncio.run(run())


def _posts_of(observation):
    prefix = "After refreshing, you see some posts "
    assert observation.startswith(prefix)
    return json.loads(observation[len(prefix):])


def test_upstream_feed_grows_every_round(tmp_path):
    """The behaviour the cap fixes."""
    sizes, last = _observations(tmp_path, 12)
    assert sizes == sorted(sizes) and sizes[-1] > 8 * sizes[0]
    assert all(len(p["comments"]) == 12 * USERS for p in _posts_of(last))
    assert "\n    " in last, "upstream indents the JSON"


def test_capped_feed_stays_bounded_as_comments_accumulate(tmp_path):
    feed_cap.install(5)
    rounds = 40  # 120 comments per post by the end
    sizes, last = _observations(tmp_path, rounds)
    # Once each post has more than five comments, the observation stops growing.
    steady = sizes[2:]
    assert max(steady) - min(steady) < 0.05 * max(steady)
    posts = _posts_of(last)
    assert len(posts) == POSTS
    for post in posts:
        assert post["num_comments"] == rounds * USERS
        shown = [c["content"] for c in post["comments"]]
        assert len(shown) == 5
        # The newest five: last round's three comments and two of the round before.
        assert [s.split(":")[0] for s in shown] == [
            f"r{rounds - 2} u1", f"r{rounds - 2} u2",
            f"r{rounds - 1} u0", f"r{rounds - 1} u1", f"r{rounds - 1} u2",
        ]
        assert set(post["comments"][0]) == {
            "comment_id", "post_id", "user_id", "content", "created_at", "score"
        }
    assert "\n" not in last, "compact JSON"


def test_capped_feed_is_much_smaller_than_upstream(tmp_path):
    upstream, _ = _observations(tmp_path / "a", 12)
    feed_cap.install(5)
    capped, _ = _observations(tmp_path / "b", 12)
    assert capped[-1] < upstream[-1] / 4
    # Fewer than five comments: same posts and comments, only the indent is gone.
    assert capped[0] < upstream[0]


def test_search_and_trend_results_are_capped_too(tmp_path):
    feed_cap.install(2)

    async def run():
        platform = _platform(tmp_path)
        await _seed(platform)
        for r in range(4):
            await _comment_round(platform, r)
        found = await platform.search_posts(0, "four-day")
        trend = await platform.trend(0)
        platform.db.close()
        return found, trend

    found, trend = asyncio.run(run())
    for result in (found, trend):
        assert result["success"], result
        assert all(len(p["comments"]) == 2 and p["num_comments"] == 12 for p in result["posts"])


def test_prompts_stay_append_only_between_cuts_with_the_real_feed(tmp_path):
    """The memory cap's prefix stability still holds with real, capped feed observations,
    and the prompt stays bounded while the threads keep growing."""
    feed_cap.install(5)
    model = RecordingModel()
    graph = _graph(tmp_path, model, agents=1)
    cap_agent_memory(graph, DEFAULT_WINDOW)
    agent = graph.get_agent(0)
    turns = 30

    async def run():
        platform = _platform(tmp_path)
        await _seed(platform)
        env = SocialEnvironment(_Action(platform, 0))
        round_no = 0

        async def feed():
            nonlocal round_no
            await _comment_round(platform, round_no)  # other agents keep commenting
            round_no += 1
            return f"FEED-{round_no - 1} " + await env.get_posts_env()

        async def perform_action(message, type):
            return {"success": True, "post_id": 1}

        agent.env.to_text_prompt = feed
        agent.env.action.perform_action = perform_action
        for _ in range(turns):
            result = await agent.perform_action_by_llm()
            assert not isinstance(result, Exception), result
        platform.db.close()

    asyncio.run(run())
    requests = model.requests
    assert len(requests) == turns
    system = requests[0][0]
    cuts = 0
    for t, (before, after) in enumerate(zip(requests, requests[1:]), start=1):
        assert after[0] == system
        _assert_valid_context(after, "PERSONA-0", f"FEED-{t} ")
        if not _is_prefix(before, after):
            cuts += 1
    assert history_cycle(requests) == [1, 5, 9, 13] + [5, 9, 13] * 8 + [5, 9]
    assert cuts == 9
    # Bounded: the largest prompt late in the run is no larger than early on.
    size = [len(json.dumps(r, ensure_ascii=False)) for r in requests]
    assert max(size[20:]) <= 1.05 * max(size[3:10])


def history_cycle(requests):
    return [len(r) - 1 for r in requests]


# --- simulation scripts --------------------------------------------------------------

def _import_script(monkeypatch, name):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.syspath_prepend("scripts")
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


SCRIPTS = ["run_parallel_simulation", "run_reddit_simulation", "run_twitter_simulation"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_install_the_cap_at_startup(monkeypatch, script):
    monkeypatch.setenv("FEED_MAX_COMMENTS_PER_POST", "3")
    _import_script(monkeypatch, script)
    assert PlatformUtils._add_comments_to_posts is not UPSTREAM_ADD_COMMENTS
    assert SocialEnvironment.get_posts_env is not UPSTREAM_GET_POSTS_ENV
    assert PlatformUtils.__dict__["_mirofish_feed_limit"] == 3


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_leave_the_feed_alone_when_off(monkeypatch, script):
    monkeypatch.setenv("FEED_MAX_COMMENTS_PER_POST", "off")
    _import_script(monkeypatch, script)
    assert PlatformUtils._add_comments_to_posts is UPSTREAM_ADD_COMMENTS
    assert SocialEnvironment.get_posts_env is UPSTREAM_GET_POSTS_ENV


def test_module_loads_by_path_without_the_app_package(tmp_path):
    """The scripts load it by path; it must not need (or import) `app`."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('m', {feed_cap.__file__!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "assert not any(n == 'app' or n.startswith('app.') for n in sys.modules)\n"
        "print(m.feed_max_comments())\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "FEED_MAX_COMMENTS_PER_POST": "4"},
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "4"


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_patches_nothing(limit):
    assert feed_cap.install(limit) is False
    assert PlatformUtils._add_comments_to_posts is UPSTREAM_ADD_COMMENTS
