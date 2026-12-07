"""Agent handles and one-line descriptions (Mirai app fork).

Agents are the research graph's entities and go by a short handle made from the entity's
name, its words separated by underscores, an underscore and three digits
("northbridge_times_462"). All names below are invented.
"""

import time

import pytest

from app.services.agent_identity import (
    HANDLE_PATTERN,
    apply_agent_identity,
    assign_handles,
    handle_base,
    handle_number,
    readable_role,
    strip_made_up_note,
    tagline,
)


def _handles(*entities):
    return assign_handles([dict(e) for e in entities])


# ── Handles ──

def test_a_handle_is_the_name_slug_an_underscore_and_three_digits():
    [handle] = _handles({"name": "Northbridge Times", "uuid": "n-1"})
    assert handle == f"northbridge_times_{handle_number('n-1')}"
    assert HANDLE_PATTERN.fullmatch(handle) and len(handle) <= 21
    assert 100 <= handle_number("n-1") <= 999


def test_short_names_and_countries():
    assert handle_base("KNN") == "knn"
    assert handle_base("Valdoria") == "valdoria"
    assert handle_base("The Daily Lantern") == "the_daily_lantern"


def test_handles_are_deterministic_from_the_entity():
    first = _handles({"name": "Northbridge Times", "uuid": "n-1"}, {"name": "Valdoria", "uuid": "n-2"})
    again = _handles({"name": "Valdoria", "uuid": "n-2"}, {"name": "Northbridge Times", "uuid": "n-1"})
    assert first == list(reversed(again)), "same entity, same handle, whatever the order"
    # Without a uuid the name seeds the digits.
    assert _handles({"name": "Valdoria"}) == _handles({"name": "Valdoria"})


def test_handles_are_unique_within_a_run():
    # Same name and seed: the digits count up.
    handles = _handles(*[{"name": "Harbour Clinic", "uuid": "same"} for _ in range(5)])
    assert len(set(handles)) == 5
    assert all(h.startswith("harbour_clinic_") for h in handles)
    # Names that fold to the same slug.
    a, b = _handles({"name": "Café Nord", "uuid": "x"}, {"name": "cafe nord", "uuid": "x"})
    assert a != b and a.startswith("cafe_nord_") and b.startswith("cafe_nord_")


def test_a_full_set_of_numbers_moves_to_four_digits():
    handles = _handles(*[{"name": "Lumen", "uuid": "u"} for _ in range(905)])
    assert len(set(handles)) == 905
    assert all(HANDLE_PATTERN.fullmatch(h) for h in handles)
    assert handles[-1].startswith("lumen_") and len(handles[-1]) == len("lumen_") + 4


def test_handles_are_lowercase_ascii_and_at_most_21_characters():
    names = [
        "Ministère de l'Économie et des Finances",
        "Şirket Ağı Iğdır",
        "Straße & Söhne GmbH",
        "Øresund Bridge Consortium",
        "Объединённая энергетическая компания",
        "北京海岳能源集团",
        "",
        "   ",
        "!!!",
        "x" * 200,
        "Ana-María O'Neill",
    ]
    handles = _handles(*[{"name": n, "uuid": str(i), "entity_type": "Company"} for i, n in enumerate(names)])
    for name, handle in zip(names, handles):
        assert HANDLE_PATTERN.fullmatch(handle), (name, handle)
        assert len(handle) <= 21, (name, handle)
        assert handle == handle.lower() and handle.isascii()
        assert "__" not in handle and not handle.startswith("_"), (name, handle)


def test_accents_are_folded_and_other_alphabets_transliterated():
    assert handle_base("Café Nord") == "cafe_nord"
    assert handle_base("Iğdır Kooperatifi") == "igdir_kooperatifi"
    assert handle_base("Straße") == "strasse"
    assert handle_base("Газпром") == "gazprom"


def test_a_name_without_latin_letters_uses_its_entity_type():
    assert handle_base("北京海岳能源集团", "GovernmentAgency") == "government_agency"
    assert handle_base("海岳能源", "MediaOutlet") == "media_outlet"
    assert handle_base("海岳能源", "Entity") == "agent"
    assert handle_base("海岳能源", None) == "agent"


def test_long_names_are_shortened_readably():
    # An acronym written in the name wins.
    assert handle_base("Northern Rail Passenger Authority (NRPA)") == "nrpa"
    # Initials of an organisation's main words.
    assert handle_base("Central Bank of the Northern Isles") == "cbni"
    # A person: first and last name, else the last name.
    assert handle_base("Ana Maria Lopez Garcia", is_person=True) == "ana_garcia"
    assert handle_base("Bartholomew Alexandrovich Konstantinopolous", is_person=True) == "konstantinopolous"
    # Two long words: the leading words that fit, or the first word cut.
    assert handle_base("Internationalisation Committee") == "internationalisat"
    assert len(handle_base("Supercalifragilistic Expialidocious")) <= 17


def test_the_words_of_a_name_are_separated_by_underscores():
    assert handle_base("Port Authority") == "port_authority"
    assert handle_base("Ana-María O'Neill") == "ana_maria_o_neill"
    # The underscores count toward the 17 characters: a name that only fitted without
    # them is shortened, here to its leading words.
    assert handle_base("Valdoria Harbour Trust") == "vht"
    assert handle_base("Valdoria Harbourmasters") == "valdoria"
    # A cut never leaves an underscore at the end.
    assert handle_base("海岳", "InternationalOrganization") == "international_org"
    assert handle_base("海岳", "InternationalOrgUnit") == "international_org"
    assert handle_base("2024 2025") == "n2024_2025"


def test_a_shortened_base_never_ends_in_an_underscore():
    # "the_daily_lantern" is 17 characters; with four digits it is cut to 16, which ends
    # at the last word's start, not at "the_daily_".
    handles = _handles(*[{"name": "The Daily Lantern", "uuid": "u"} for _ in range(901)])
    assert all(HANDLE_PATTERN.fullmatch(h) for h in handles)
    handles = _handles(*[{"name": "Northbridge Times X", "uuid": "u"} for _ in range(901)])
    assert all("__" not in h and HANDLE_PATTERN.fullmatch(h) for h in handles), handles[-1]


def test_the_pattern_rejects_malformed_handles():
    for bad in ["northbridge__times_462", "_northbridge_462", "northbridge_462_", "northbridge462",
                "a_very_long_name_here_462", "Northbridge_462", "northbridge_46"]:
        assert not HANDLE_PATTERN.fullmatch(bad), bad
    for good in ["cnn_462", "northbridge_times_462", "the_daily_lantern_1000", "n2024_2025_123"]:
        assert HANDLE_PATTERN.fullmatch(good), good


# ── One-line description ──

def test_a_tagline_is_one_short_line():
    assert tagline("Regional news network covering the harbour towns", "bio", "MediaOutlet") == (
        "Regional news network covering the harbour towns")
    assert tagline("  Two\nlines  ", None, None) == "Two lines"
    long = "word " * 60
    line = tagline(long, None, None)
    assert len(line) <= 100 and line.endswith("…") and "\n" not in line


def test_a_tagline_falls_back_to_the_bio_then_the_type():
    assert tagline(None, "A regional news network. It covers harbour towns and ports.", "MediaOutlet") == (
        "A regional news network.")
    assert tagline("", "", "GovernmentAgency") == "Government agency"
    assert tagline(None, None, None) == "Participant"


def test_a_made_up_note_is_dropped_from_a_tagline():
    assert tagline("Harbour news network (fictional)", None, None) == "Harbour news network"
    assert tagline("(fictional)", "A port authority.", None) == "A port authority."


def test_the_config_gets_handles_and_taglines_by_agent_id():
    class P:
        def __init__(self, user_id, user_name, tagline):
            self.user_id, self.user_name, self.tagline = user_id, user_name, tagline

    config = {"agent_configs": [{"agent_id": 0, "entity_name": "Valdoria"}, {"agent_id": 1}, {"agent_id": 5}]}
    apply_agent_identity(config, [P(1, "knn_214", "News network"), P(0, "valdoria_865", ""), None])
    assert config["agent_configs"][0] == {"agent_id": 0, "entity_name": "Valdoria", "handle": "valdoria_865"}
    assert config["agent_configs"][1] == {"agent_id": 1, "handle": "knn_214", "tagline": "News network"}
    assert config["agent_configs"][2] == {"agent_id": 5}


# ── Kept from the earlier persona checks ──

@pytest.mark.parametrize("text,expected", [
    ("Working Time Futures Lab (fictional research collective)", "Working Time Futures Lab"),
    ("Lena, café owner (fictional)", "Lena, café owner"),
    ("Lena (Invented), café owner", "Lena, café owner"),
    ("Lena, baker [made-up]", "Lena, baker"),
    ("Lena, baker (hypothetical persona)", "Lena, baker"),
    ("Lena, baker (not a real person)", "Lena, baker"),
    ("Lena, panadera (ficticia)", "Lena, panadera"),
    ("Lena, boulangère (personnage fictif)", "Lena, boulangère"),
    ("Lena, Bäckerin (erfunden)", "Lena, Bäckerin"),
    ("李娜，咖啡店店主（虚构）", "李娜，咖啡店店主"),
    ("Лена, пекарь (вымышленный)", "Лена, пекарь"),
    ("Dr. Lena (fictional).", "Dr. Lena."),
    ("Lena (fictionalised)", "Lena"),
])
def test_made_up_notes_are_stripped(text, expected):
    assert strip_made_up_note(text) == expected


@pytest.mark.parametrize("text", [
    "Northbridge Group (UK)",
    "Lena (she/her), baker",
    "Inventors Circle (Leeds)",
    "李娜（虚拟现实研究员）",
    "Lena, agent (not real estate)",
    "Fake News Watch (anti-fake coalition)",
    "Lena (who writes about invented languages)",
])
def test_other_brackets_are_kept(text):
    assert strip_made_up_note(text) == text


def test_stripping_a_note_takes_linear_time():
    start = time.perf_counter()
    assert strip_made_up_note(" " * 50000 + "x") == " " * 50000 + "x"
    strip_made_up_note("(" * 20000 + " " * 20000)
    assert time.perf_counter() - start < 0.5


def test_readable_role_labels():
    assert readable_role("GovernmentAgency") == "Government agency"
    assert readable_role("MediaOutlet") == "Media outlet"
    assert readable_role("NGO") == "NGO"
    assert readable_role("PublicFigure") == "Public figure"
    assert readable_role("Entity") == "Participant"
    assert readable_role(None) == "Participant"


# ── Review follow-ups ──

def test_handles_have_an_underscore_before_the_digits():
    assert HANDLE_PATTERN.fullmatch("northbridge_462")
    assert HANDLE_PATTERN.fullmatch("lumen_1000")
    assert HANDLE_PATTERN.fullmatch("north_bridge_462"), "words are separated too"
    assert not HANDLE_PATTERN.fullmatch("northbridge462"), "the form before 2026-11-28"
    assert not HANDLE_PATTERN.fullmatch("northbridge_46")
    assert not HANDLE_PATTERN.fullmatch("Northbridge_462")


def test_a_long_base_and_four_digits_still_fit_21_characters():
    handles = _handles(*[{"name": "Internationalisation Committee", "uuid": "u"} for _ in range(901)])
    assert handles[0].startswith("internationalisat_") and len(handles[0]) == 21
    assert handles[-1] == "internationalisa_1000"
    assert all(HANDLE_PATTERN.fullmatch(h) and len(h) <= 21 for h in handles)


def test_a_fallback_handle_never_carries_a_real_name():
    # A name with no Latin letters: the handle is built from the type or "agent" only.
    [typed, untyped] = _handles({"name": "北京海岳能源集团", "uuid": "a", "entity_type": "GovernmentAgency"},
                                {"name": "海岳能源", "uuid": "b"})
    assert typed.startswith("government_agency_") and untyped.startswith("agent_")
    assert HANDLE_PATTERN.fullmatch(typed) and HANDLE_PATTERN.fullmatch(untyped)


def test_a_bracketed_acronym_wins_and_shouting_is_not_an_acronym():
    assert handle_base("ABC Northern Rail Passenger Authority (NRPA)") == "nrpa"
    # All-caps words are shouting, not an acronym: initials are used instead.
    assert handle_base("HARBOUR TOWNS PASSENGER FERRY ALLIANCE") == "htpfa"
    # A real acronym inside mixed-case text still counts.
    assert handle_base("Valdoria Shipping Workers Union of the North KVSU") == "kvsu"


def test_a_numeric_base_gets_a_letter():
    assert handle_base("2024") == "n2024"
    [handle] = _handles({"name": "2024", "uuid": "y"})
    assert handle.startswith("n2024_") and not handle[0].isdigit()


def test_collisions_resolve_by_uuid_whatever_the_order():
    # Two uuids whose digits collide: which one keeps its number must not depend on the
    # order the graph returned the entities in.
    seen = {}
    for i in range(5000):
        n = handle_number(f"u{i}")
        if n in seen:
            first, second = seen[n], f"u{i}"
            break
        seen[n] = f"u{i}"
    a = {"name": "Harbour Clinic", "uuid": first}
    b = {"name": "Harbour Clinic", "uuid": second}
    ab = _handles(a, b)
    ba = _handles(b, a)
    assert ab == list(reversed(ba)), "each entity keeps the same handle in either order"
    assert ab[0] != ab[1]


def test_handle_of_prefers_handle_then_old_display_name_then_username():
    from app.services.agent_identity import handle_of

    assert handle_of({"handle": "h_100", "display_name": "Lena"}, {"username": "u"}) == "h_100"
    # A run prepared before handles: its action log names agents by display name.
    assert handle_of({"display_name": "Lena, café owner"}, {"username": "lena_cafe_123"}) == "Lena, café owner"
    assert handle_of({}, {"username": "u_200"}) == "u_200"
    assert handle_of({}, None) == ""


def test_every_persona_ends_with_the_simulated_account_note():
    from app.services.agent_identity import with_simulation_note

    text = with_simulation_note("Covers the port.", "Northbridge Times")
    assert text.startswith("Covers the port. ")
    assert "simulated account modelled on Northbridge Times" in text
    assert "official voice" in text and "quotes" in text
    assert with_simulation_note(text, "Northbridge Times") == text, "added once"


def test_realtime_profiles_carry_handle_and_tagline():
    from app.services.agent_identity import with_identity_fields

    profiles = [
        {"user_id": 0, "username": "northbridgetimes_462", "name": "Northbridge Times", "tagline": "Paper"},
        {"user_id": "1", "username": "portauthority_118", "name": "Port Authority"},
        {"user_id": 2, "name": "No username"},
    ]
    configs = [{"agent_id": 1, "handle": "portauthority_118", "tagline": "Runs the port"}]
    out = with_identity_fields(profiles, configs)
    assert [(p["handle"], p["tagline"]) for p in out] == [
        ("northbridgetimes_462", "Paper"), ("portauthority_118", "Runs the port"), (None, None)]
    assert out[0]["name"] == "Northbridge Times", "name stays for OASIS"
