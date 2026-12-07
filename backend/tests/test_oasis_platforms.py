"""OASIS_TWITTER_RECSYS (Mirai app fork): a model-free feed ranker instead of BERT."""

import oasis
from oasis.social_platform.platform import Platform
from oasis.social_platform.typing import RecsysType

from app.services.oasis_platforms import twitter_platform, twitter_recsys_override


def test_default_keeps_oasis_twitter(monkeypatch):
    monkeypatch.delenv("OASIS_TWITTER_RECSYS", raising=False)
    assert twitter_platform("/tmp/x.db") == oasis.DefaultPlatformType.TWITTER


def test_unknown_values_keep_the_default(monkeypatch):
    # "twitter" is broken upstream (KeyError 'post_id'), so it is not accepted.
    for value in ["", "twhin-bert", "reddit", "twitter", "bogus"]:
        monkeypatch.setenv("OASIS_TWITTER_RECSYS", value)
        assert twitter_recsys_override() is None, value


def test_light_ranker_builds_a_twitter_platform(monkeypatch, tmp_path):
    monkeypatch.setenv("OASIS_TWITTER_RECSYS", "Random")
    platform = twitter_platform(str(tmp_path / "t.db"))
    assert isinstance(platform, Platform)
    assert platform.recsys_type == RecsysType.RANDOM
    assert platform.max_rec_post_len == 2
