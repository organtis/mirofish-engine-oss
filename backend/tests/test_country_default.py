"""Regression (2026-12-07): agents built without the model, and profiles exported without a
country, were given the country "中国" (China). OASIS puts the country into the agent's
prompt ("... from {country}."), so an English run's local newspaper was told it was from
China, in Chinese. A missing country must not become China. All names are invented.
"""

import json
import re

import pytest

from app.services.oasis_profile_generator import OasisAgentProfile, OasisProfileGenerator

CJK = re.compile("[぀-ヿ㐀-䶿一-鿿가-힯]")


def _generator():
    return object.__new__(OasisProfileGenerator)


@pytest.mark.parametrize("entity_type", ["MediaOutlet", "SocialMediaPlatform", "University",
                                         "GovernmentAgency", "NGO", "Organization"])
def test_rule_based_institutions_are_not_from_china(entity_type):
    data = _generator()._generate_profile_rule_based(
        entity_name="Northbridge Times", entity_type=entity_type,
        entity_summary="A regional newspaper.", entity_attributes={})
    country = str(data.get("country") or "")
    assert not CJK.search(country)
    assert country not in ("China", "中国")


def test_an_exported_profile_without_a_country_is_not_from_china(tmp_path):
    profile = OasisAgentProfile(user_id=0, user_name="northbridge_times_462",
                                name="Northbridge Times", bio="A regional newspaper.",
                                persona="A regional newspaper.")
    path = tmp_path / "reddit_profiles.json"
    _generator()._save_reddit_json([profile], str(path))
    country = json.loads(path.read_text(encoding="utf-8"))[0]["country"]
    assert country and not CJK.search(country)
    assert country not in ("China", "中国")


def test_a_country_from_the_model_is_kept(tmp_path):
    profile = OasisAgentProfile(user_id=0, user_name="northbridge_times_462",
                                name="Northbridge Times", bio="A regional newspaper.",
                                persona="A regional newspaper.", country="Türkiye")
    path = tmp_path / "reddit_profiles.json"
    _generator()._save_reddit_json([profile], str(path))
    assert json.loads(path.read_text(encoding="utf-8"))[0]["country"] == "Türkiye"
