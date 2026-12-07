"""Mirai app fork, 2026-11-16 (see MODIFICATIONS.md): choose the Twitter feed ranker.

OASIS's default Twitter platform ranks feeds with Twitter/twhin-bert-base, a BERT model
that needs a lot of memory once loaded and more while it embeds posts, which can exhaust
a memory-limited container.
OASIS_TWITTER_RECSYS=random ranks feeds with no model (posts from followed accounts plus a
random sample).
Unset or anything else keeps OASIS's default.

OASIS's "twitter" ranker is deliberately not offered: in camel-oasis 0.2.5 it raises
KeyError 'post_id' on trace rows and encodes text in nested per-user,
per-post loops, far too slow for a run with a time limit.
"""

import os
from typing import Any

LIGHT_TWITTER_RECSYS = ("random",)


def twitter_recsys_override() -> str | None:
    value = os.environ.get("OASIS_TWITTER_RECSYS", "").strip().lower()
    return value if value in LIGHT_TWITTER_RECSYS else None


def twitter_platform(db_path: str) -> Any:
    """The `platform` argument for oasis.make: OASIS's default, or the same Twitter
    settings with a lighter ranker."""
    import oasis

    recsys = twitter_recsys_override()
    if recsys is None:
        return oasis.DefaultPlatformType.TWITTER
    from oasis.social_platform.channel import Channel
    from oasis.social_platform.platform import Platform

    # Same settings as OASIS's DefaultPlatformType.TWITTER, ranker aside.
    return Platform(
        db_path=db_path,
        channel=Channel(),
        recsys_type=recsys,
        refresh_rec_post_count=2,
        max_rec_post_len=2,
        following_post_count=3,
    )
