"""Regression (2026-12-07, production run cmxdgdqv…): an agent's tagline came back in
Chinese in an English run. The profile prompt is upstream's Chinese text with a Chinese
example tagline, and the model sometimes copies that script. A tagline in a script the
run's language does not use must not reach the agent list. All names are invented.
"""

from app.services.agent_identity import tagline
from app.utils.locale import set_locale


def setup_function(_):
    set_locale("en")


def test_a_chinese_tagline_in_an_english_run_falls_back_to_the_bio():
    assert tagline("港口城市的财经新闻记者", "A financial reporter. Covers markets.", "Journalist") == (
        "A financial reporter.")


def test_a_chinese_tagline_and_bio_in_an_english_run_fall_back_to_the_type():
    assert tagline("港口城市的财经新闻记者", "一名财经记者。", "FinancialJournalist") == "Financial journalist"


def test_a_tagline_with_a_few_chinese_characters_is_also_dropped():
    assert tagline("Harbour 财经 reporter", "A financial reporter.", None) == "A financial reporter."


def test_latin_taglines_with_accents_are_kept():
    assert tagline("İstanbul ulaşım muhabiri", None, None) == "İstanbul ulaşım muhabiri"


def test_a_chinese_run_keeps_its_chinese_tagline():
    set_locale("zh")
    assert tagline("港口城市的地区报纸", None, None) == "港口城市的地区报纸"
