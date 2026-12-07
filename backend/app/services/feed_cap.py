"""Mirai app fork, 2026-11-20 (see MODIFICATIONS.md): bound the OASIS feed observation.

With the agent memory cap (agent_memory.py) the prompt still grew with the run, because
the feed itself grows: camel-oasis 0.2.5's `refresh` shows 5 posts on Reddit, and
`PlatformUtils._add_comments_to_posts` attaches **every** comment of each post. The
observation (`SocialEnvironment.get_posts_env`) serialises them with
`json.dumps(..., indent=4)`. So long threads make every later feed observation larger.

`install` patches the two OASIS functions at class level, in the simulation process (the
platform and the agents run in the same process, so the patch reaches both):

- `_add_comments_to_posts` keeps at most `FEED_MAX_COMMENTS_PER_POST` comments per post,
  the **newest** ones (highest `comment_id`, i.e. inserted last), still in posting order.
  Each post gains `num_comments`, the post's total, so an agent knows a thread is longer
  than what it sees. Newest rather than highest score: score favours the first comments
  (they collect likes for longest, and every refresh shows them again), so a long thread
  would show the same early replies for the rest of the run; the newest keep the
  discussion moving, which is what the simulation is measuring.
  The same function feeds `refresh`, `search_posts` and `trend`, so their posts carry at
  most N comments too (a search still returns every matching post: OASIS sets no limit
  there; `trend` shows one post), and their trace rows (`refresh` and `trend` record the posts; MiroFish
  filters `refresh` out and never reads the posts back) are smaller.
- `get_posts_env` serialises the posts as compact JSON (no indent, non-ASCII kept as
  UTF-8 instead of `\\uXXXX` escapes). The text only goes into the agent's user message
  and the `social.agent` log (the single-platform scripts open it as UTF-8; the parallel
  script turns it off); no code parses it.
  Text that cannot be encoded as UTF-8 (a lone surrogate) falls back to ASCII escapes.

Twitter: MiroFish's Twitter agents have no comment action, and its `refresh` shows a fixed
number of posts (recommended plus followed), so its feed was already bounded; it gets the
compact JSON and `num_comments` (0) too.

`FEED_MAX_COMMENTS_PER_POST` (env): unset or invalid: DEFAULT_MAX_COMMENTS (provisional,
see MODIFICATIONS.md). `0`, `off` or `none`: nothing is patched (upstream behaviour,
including the indented JSON).

Package code is not changed. Imports only OASIS and the standard library: the simulation
scripts load this file by path, without importing the `app` package.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("mirofish.feed_cap")

MAX_COMMENTS_ENV = "FEED_MAX_COMMENTS_PER_POST"

# Provisional: five posts with five comments each keep a Reddit feed to a few thousand
# tokens, while a thread still shows its current exchange.
DEFAULT_MAX_COMMENTS = 5

_UNLIMITED = ("0", "off", "none")

# Saved on the patched OASIS class, not in this module: the scripts load this file by path
# and tests import it as `app.services.feed_cap`, so two copies of the module can exist in
# one process and must see the same originals and limit.
_ORIGINALS_ATTR = "_mirofish_feed_originals"
_LIMIT_ATTR = "_mirofish_feed_limit"


def feed_max_comments() -> Optional[int]:
    """Comments shown per post, or None for no limit (upstream behaviour)."""
    raw = os.environ.get(MAX_COMMENTS_ENV, "").strip().lower()
    if not raw:
        return DEFAULT_MAX_COMMENTS
    if raw in _UNLIMITED:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 1:
        logger.warning(
            f"{MAX_COMMENTS_ENV} is not a whole number of comments; using {DEFAULT_MAX_COMMENTS}"
        )
        return DEFAULT_MAX_COMMENTS
    return value


def cap_comments(posts: List[Dict[str, Any]], max_comments: int) -> List[Dict[str, Any]]:
    """Each post with at most `max_comments` of its newest comments and its total count."""
    capped = []
    for post in posts:
        comments = post.get("comments")
        if not isinstance(comments, list):
            capped.append(post)
            continue
        newest = sorted(comments, key=_comment_order)[-max_comments:]
        out = {k: v for k, v in post.items() if k != "comments"}
        out["num_comments"] = len(comments)
        out["comments"] = newest
        capped.append(out)
    return capped


def _comment_order(comment: Any) -> int:
    # comment_id is SQLite's autoincrement key, so it orders comments by insertion even
    # where created_at is a coarse sandbox time.
    try:
        return int(comment.get("comment_id"))
    except (AttributeError, TypeError, ValueError):
        return -1


def compact_json(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(value, separators=(",", ":"))
    return text


def _capped_add_comments_to_posts(self: Any, posts_results: Any) -> List[Dict[str, Any]]:
    cls = type(self)
    posts = getattr(cls, _ORIGINALS_ATTR)["add_comments"](self, posts_results)
    limit = getattr(cls, _LIMIT_ATTR, None)
    if limit is None:
        return posts
    return cap_comments(posts, limit)


async def _compact_get_posts_env(self: Any) -> str:
    # Same as SocialEnvironment.get_posts_env in camel-oasis 0.2.5, with compact JSON.
    posts = await self.action.refresh()
    if posts["success"]:
        posts_env = compact_json(posts["posts"])
        posts_env = self.posts_env_template.substitute(posts=posts_env)
    else:
        posts_env = "After refreshing, there are no existing posts."
    return posts_env


def install(max_comments: Optional[int]) -> bool:
    """Patch OASIS's feed in this process. Call before the first round. Returns whether
    the feed is capped (False, and nothing patched, when max_comments is None or below
    1). Calling
    it again only changes the limit."""
    if max_comments is None or max_comments < 1:
        return False
    from oasis.social_agent.agent_environment import SocialEnvironment
    from oasis.social_platform.platform_utils import PlatformUtils

    if _ORIGINALS_ATTR not in PlatformUtils.__dict__:
        setattr(PlatformUtils, _ORIGINALS_ATTR, {
            "add_comments": PlatformUtils._add_comments_to_posts,
            "get_posts_env": SocialEnvironment.get_posts_env,
        })
        PlatformUtils._add_comments_to_posts = _capped_add_comments_to_posts
        SocialEnvironment.get_posts_env = _compact_get_posts_env
    setattr(PlatformUtils, _LIMIT_ATTR, max_comments)
    logger.info(f"OASIS feed: at most {max_comments} comments per post, compact JSON")
    return True


def install_from_env() -> Optional[int]:
    """Simulation subprocess startup. Returns the limit in force (None: upstream feed).
    A failure is logged and leaves OASIS's feed as it is; the run goes on."""
    try:
        limit = feed_max_comments()
        return limit if install(limit) else None
    except Exception as error:
        logger.warning(f"feed cap not installed: {type(error).__name__}: {error}")
        return None


def uninstall() -> None:
    """Restore OASIS's own functions (tests)."""
    from oasis.social_agent.agent_environment import SocialEnvironment
    from oasis.social_platform.platform_utils import PlatformUtils

    originals = PlatformUtils.__dict__.get(_ORIGINALS_ATTR)
    if not originals:
        return
    PlatformUtils._add_comments_to_posts = originals["add_comments"]
    SocialEnvironment.get_posts_env = originals["get_posts_env"]
    delattr(PlatformUtils, _ORIGINALS_ATTR)
    if _LIMIT_ATTR in PlatformUtils.__dict__:
        delattr(PlatformUtils, _LIMIT_ATTR)
