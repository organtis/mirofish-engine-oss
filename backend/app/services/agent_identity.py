"""Mirai app fork, 2026-11-27 (see MODIFICATIONS.md): how an agent is named.

Agents are the research graph's entities, as upstream builds them: an organisation, a
place or a public figure in the research becomes an agent modelled on it. Each agent goes
by a short handle made from its entity's name, an underscore and three digits
("northbridge_times_462"; 2026-11-28, before that "northbridgetimes462", and the words of
the name joined without a separator until later that day: "northbridgetimes_462"), and
the handle is what names the agent everywhere: the live feed, the agent list, report
quotes and questions to agents. What an agent says is simulated, so it is credited to
the handle, never to the real organisation or person the agent is modelled on.

Handles are lowercase ASCII letters and digits, the words of the name separated by an
underscore and one more underscore before the digits, at most 21 characters, the part
before the digits never all digits, unique
within a run and deterministic: the same entity (by graph uuid) gets the same handle in
every run; when two entities' handles collide, the one with the smaller uuid keeps it,
whatever order the graph returned them in.

A named private person in the research becomes an agent too, as upstream builds it
(2026-12-07; from 2026-11-27 they were screened out before personas), and is named by
the same handle rule: "James Jackson" gets a handle such as "james_jackson_235".

Each agent also has a one-line description ("tagline") for the agent list.
"""

import hashlib
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..utils.locale import get_locale  # Mirai app fork, 2026-12-07: tagline script check

HANDLE_SEPARATOR = "_"
HANDLE_DIGITS = 3
BASE_MAX = 17
HANDLE_MAX = BASE_MAX + len(HANDLE_SEPARATOR) + HANDLE_DIGITS
# The base (words joined by underscores, at most 17 characters), an underscore, then three
# digits (four once a base's 900 numbers are taken).
HANDLE_PATTERN = re.compile(r"(?=[a-z0-9_]{1,17}_[0-9]{3,4}\Z)[a-z0-9]+(?:_[a-z0-9]+)*_[0-9]{3,4}")
FALLBACK_BASE = "agent"

# Letters NFKD does not reduce to ASCII.
_LATIN_EXTRA = {
    "ı": "i", "ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ð": "d", "ł": "l",
    "þ": "th", "ħ": "h", "ŀ": "l", "ŧ": "t",
}
_CYRILLIC = dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ",
    ["a", "b", "v", "g", "d", "e", "yo", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p",
     "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya",
     "i", "yi", "ye", "g"],
))
_TRANSLIT = {**_LATIN_EXTRA, **_CYRILLIC}

# Words left out of an organisation's initials ("Bank of the North" -> "bn").
_INITIALS_SKIP = frozenset({"the", "of", "and", "for", "a", "an", "in", "on", "at", "to", "de", "la", "le", "du", "der", "und"})
# An acronym written in the name itself: in brackets ("Northern Rail Authority (NRA)")
# first, else a capitalised word in a name that is not written all in capitals.
_BRACKETED_ACRONYM = re.compile(r"[(\[]\s*([A-Z]{2,6})\s*[)\]]")
_WRITTEN_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")


def fold(text: Any) -> str:
    """Lower-cased text without accents ("José" -> "jose")."""
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def ascii_words(text: Any) -> List[str]:
    """The text's words as lowercase ASCII: accents dropped, Cyrillic transliterated,
    other scripts (CJK, Arabic...) dropped."""
    folded = "".join(_TRANSLIT.get(c, c) for c in fold(text))
    return re.findall(r"[a-z0-9]+", folded)


def _type_base(entity_type: Any) -> str:
    words = ascii_words(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(entity_type or "")))
    base = _cut(HANDLE_SEPARATOR.join(words))
    return base if base and base not in {"entity", "node"} else FALLBACK_BASE


def _cut(base: str, limit: int = BASE_MAX) -> str:
    """The base cut to `limit` characters, never ending in an underscore."""
    return base[:limit].rstrip(HANDLE_SEPARATOR)


def handle_base(name: Any, entity_type: Any = None, is_person: bool = False) -> str:
    """The letters part of a handle, at most 17 characters:

    - the whole name, its words separated by underscores, when it fits
      ("Northbridge Times" -> "northbridge_times");
    - else an acronym written in the name, a bracketed one first ("... Authority (NRA)" ->
      "nra"); words in a name written all in capitals are not acronyms;
    - else, for a person, first and last name, or the last name ("Ana Maria Lopez Garcia"
      -> "ana_garcia");
    - else the initials of three or more words ("Central Bank of the North" -> "cbn");
    - else the leading words that fit, or the first word cut;
    - a name with no Latin or Cyrillic letters gets its entity type ("government_agency"),
      or "agent";
    - a base of digits only gets a leading "n" ("2024" -> "n2024"), so a handle never
      reads as a number.
    """
    base = _letters_base(name, entity_type, is_person)
    return _cut(f"n{base}") if base.replace(HANDLE_SEPARATOR, "").isdigit() else base


def _written_acronym(name: str) -> str:
    bracketed = _BRACKETED_ACRONYM.findall(name)
    if bracketed:
        return bracketed[-1].lower()
    if not re.search(r"[a-z]", name):
        return ""  # all capitals: shouting, not acronyms
    written = _WRITTEN_ACRONYM.findall(name)
    return written[-1].lower() if written else ""


def _letters_base(name: Any, entity_type: Any, is_person: bool) -> str:
    words = ascii_words(name)
    joined = HANDLE_SEPARATOR.join(words)
    if not joined:
        return _type_base(entity_type)
    if len(joined) <= BASE_MAX:
        return joined
    written = _written_acronym(str(name or ""))
    if written:
        return written
    if is_person and len(words) >= 2:
        first_last = f"{words[0]}{HANDLE_SEPARATOR}{words[-1]}"
        return first_last if len(first_last) <= BASE_MAX else words[-1][:BASE_MAX]
    initials = "".join(w[0] for w in words if w not in _INITIALS_SKIP)
    if len(words) >= 3 and len(initials) >= 3:
        return initials[:BASE_MAX]
    base = ""
    for word in words:
        candidate = f"{base}{HANDLE_SEPARATOR}{word}" if base else word
        if len(candidate) > BASE_MAX:
            break
        base = candidate
    return base or words[0][:BASE_MAX]


def handle_number(seed: Any) -> int:
    """Three digits (100-999) from the entity's graph uuid (or name), stable across runs."""
    digest = hashlib.sha256(str(seed or "").encode("utf-8")).hexdigest()
    return 100 + int(digest, 16) % 900


def assign_handles(entities: Sequence[Dict[str, Any]]) -> List[str]:
    """One unique handle per entity, in order. Each entity is a dict with `name`, and
    optionally `uuid` (the seed of its digits), `entity_type` and `is_person`. When the
    handle is taken, the digits count up (999 wraps to 100); a base with all 900 numbers
    taken is shortened by one letter and gets four digits. Each handle is
    `<base>_<digits>` ("northbridge_times_462")."""
    taken: set = set()
    out: List[str] = [""] * len(entities)
    # Collisions are settled by seed (uuid, else name), not by the graph's order.
    order = sorted(range(len(entities)),
                   key=lambda i: (str(entities[i].get("uuid") or entities[i].get("name") or ""), i))
    for index in order:
        entity = entities[index]
        base = handle_base(entity.get("name"), entity.get("entity_type"), bool(entity.get("is_person")))
        start = handle_number(entity.get("uuid") or entity.get("name"))
        handle = None
        for step in range(900):
            candidate = f"{base}{HANDLE_SEPARATOR}{100 + (start - 100 + step) % 900}"
            if candidate not in taken:
                handle = candidate
                break
        if handle is None:
            n = 1000
            short = _cut(base, BASE_MAX - 1)
            while f"{short}{HANDLE_SEPARATOR}{n}" in taken:
                n += 1
            handle = f"{short}{HANDLE_SEPARATOR}{n}"
        taken.add(handle)
        out[index] = handle
    return out


# ── One-line description ──

TAGLINE_MAX = 100

# A meta note the model sometimes adds to a name or line ("(fictional research collective)"):
# a short bracketed part that says the text is made up. Matched on folded text, in the
# app's locales. Other bracketed parts ("Northbridge Group (UK)") are kept.
_BRACKETED = re.compile(r"[(\[（【]([^()\[\]（）【】]*)[)\]）】]")
_MADE_UP = re.compile(
    r"(?<![-\w])(?:fictional|fictionali[sz]ed|fictitious|fictive?|fictif|fiktiv\w*|fictici[oa]s?|"
    r"invented|inventee?s?|inventad[oa]s?|erfunden\w*|made[- ]?up|hypothetic\w*|hypothetisch\w*|"
    r"hypothetique|hipotetic[oa]s?|imaginary|imaginaire|imaginari[oa]s?|not (?:a )?real(?!\s+estate)|"
    r"fake)\b"
    r"|虚构|假想|^虚拟(?:人物|角色|账号|机构)?$|вымышл|выдум|гипотет"
)
MAX_NOTE_WORDS = 4
MAX_NOTE_CHARS = 40
_EDGE_PUNCT = " ,，、;；:：-–—·|"


def _is_made_up_note(content: str) -> bool:
    text = fold(content).strip()
    return (
        len(text) <= MAX_NOTE_CHARS
        and len(re.findall(r"\w+", text)) <= MAX_NOTE_WORDS
        and bool(_MADE_UP.search(text))
    )


def strip_made_up_note(text: str) -> str:
    """The text without bracketed notes that call it fictional, invented or hypothetical."""
    cleaned = _BRACKETED.sub(lambda m: " " if _is_made_up_note(m.group(1)) else m.group(0), text)
    if cleaned == text:
        return text
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r" ([,，、;；:：.!?。！？])", r"\1", cleaned)
    return cleaned.strip(_EDGE_PUNCT)


def _role_words(role: Any) -> List[str]:
    text = re.sub(r"[\s_]+", " ", str(role or "")).strip()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    if text.lower() == "entity":
        return []
    return [w if w.isupper() else w.lower() for w in text.split()]


def readable_role(role: Any) -> str:
    """A readable English label from an entity type ("GovernmentAgency" -> "Government
    agency", "NGO" stays "NGO"), at most 40 characters, cut at a word boundary."""
    out = _role_words(role)
    if not out:
        return "Participant"
    out[0] = out[0][:1].upper() + out[0][1:]
    label = ""
    for word in out:
        if len(label) + len(word) + (1 if label else 0) > 40:
            break
        label = f"{label} {word}" if label else word
    filler = re.compile(r"(?:^|\s+)(?:and|or|of|for|the|a|an|in|on|to|with|&)$", re.I)
    while filler.search(label):
        label = filler.sub("", label)
    if not label and not filler.fullmatch(out[0]):
        label = out[0][:40]
    return label or "Participant"


def _one_line(text: Any) -> str:
    """The first sentence of the text on one line, without a made-up note, at most
    TAGLINE_MAX characters (cut at a word, with "…")."""
    line = re.sub(r"\s+", " ", str(text or "")).strip().strip('"').strip()
    line = strip_made_up_note(line)
    match = re.match(r"(.+?[.!?。！？])(?:\s|$)", line)
    if match and len(match.group(1)) >= 12:
        line = match.group(1)
    if len(line) <= TAGLINE_MAX:
        return line
    cut = line[:TAGLINE_MAX - 1]
    if " " in cut:
        cut = cut[:cut.rindex(" ")]
    return cut.rstrip(_EDGE_PUNCT + ".") + "…"


# Mirai app fork, 2026-12-07: Han ideographs, Hiragana, Katakana and Hangul. An English
# run showed a Chinese tagline (the profile prompt is upstream's Chinese text); outside a
# zh run, a line in these scripts is not used as a tagline.
_CJK = re.compile(
    "[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff\u3400-\u4dbf"
    "\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003134f]"
)


def tagline(candidate: Any, bio: Any, entity_type: Any) -> str:
    """The agent's one-line description: the model's line, else the bio's first sentence,
    else a label from the entity type. Outside a zh run, a line with CJK characters is
    skipped (Mirai app fork, 2026-12-07)."""
    skip_cjk = get_locale() != "zh"  # Mirai app fork, 2026-12-07: run language only
    for text in (candidate, bio):
        line = _one_line(text)
        if line and not (skip_cjk and _CJK.search(line)):
            return line
    return readable_role(entity_type)


def apply_agent_identity(config: Dict[str, Any], profiles: Iterable[Any]) -> Dict[str, Any]:
    """Adds each agent's handle and tagline to the simulation config, by agent id."""
    by_id = {getattr(p, "user_id", None): p for p in profiles if p is not None}
    for agent in config.get("agent_configs", []):
        profile = by_id.get(agent.get("agent_id"))
        if profile is None:
            continue
        handle = getattr(profile, "user_name", None)
        if handle:
            agent["handle"] = handle
        line = getattr(profile, "tagline", None)
        if line:
            agent["tagline"] = line
    return config


# ── Entity names in report text (simulation_activity.drop_participant_claims) ──

# Generic words that do not identify an entity on their own ("City Council").
STOPWORDS = frozenset(
    """
    a an the of and for in on at to by with
    city town council county state federal regional local municipal public
    business businesses small large big global world worldwide group groups company
    companies corporation corp inc ltd llc co government office offices agency
    news media press union unions association associations society foundation fund
    university college school institute department dept ministry national
    international committee commission center centre bank board authority
    organisation organization network alliance coalition federation party club team
    """.split()
)
_CJK_RUN = re.compile("[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]+")


def core_phrase(entity_name: str) -> str:
    """The name's words without initials ("Greta P. Holloway" -> "greta holloway"), or ""
    if every word is generic ("City Council")."""
    words = re.findall(r"[^\W_]+", _CJK_RUN.sub(" ", fold(entity_name).replace(".", " ")))
    words = [w for w in words if len(w) > 1 or w.isdigit()]
    if not any(w not in STOPWORDS and not w.isdigit() for w in words):
        return ""
    return " ".join(words)


def handle_of(agent_config: Dict[str, Any], profile: Optional[Dict[str, Any]] = None) -> str:
    """The name an agent goes by in its run's action log: the config's handle, else the
    display name of a config written before handles (what that run's log used), else the
    profile's username, else ""."""
    for value in (agent_config.get("handle"), agent_config.get("display_name"),
                  (profile or {}).get("username")):
        text = str(value or "").strip()
        if text:
            return text
    return ""


# ── Simulated-account note and live profile fields ──

def simulation_note(entity_name: Any) -> str:
    name = re.sub(r"\s+", " ", str(entity_name or "")).strip() or "a real entity"
    return (f"You are a simulated account modelled on {name}; never issue statements as "
            f"{name}'s official voice and never invent quotes of {name}.")


def with_simulation_note(persona: Any, entity_name: Any) -> str:
    """The persona with the fixed simulated-account note at its end (once). OASIS puts the
    persona (Twitter: user_char) in the agent's system prompt."""
    text = str(persona or "").strip()
    note = simulation_note(entity_name)
    if text.endswith(note):
        return text
    return f"{text} {note}".strip()


def with_identity_fields(profiles: Iterable[Dict[str, Any]],
                         agent_configs: Iterable[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Profile rows (as the profile files hold them) with `handle` and `tagline` added, for
    callers that show agents: `name` is the real entity's name and stays only for OASIS.
    The tagline comes from the row, else from the config (the Twitter CSV has none)."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for config in agent_configs or []:
        if config.get("agent_id") is not None:
            by_id[str(config.get("agent_id")).strip()] = config
    out = []
    for row in profiles:
        row = dict(row)
        config = by_id.get(str(row.get("user_id", "")).strip(), {})
        handle = str(row.get("username") or config.get("handle") or "").strip()
        line = str(row.get("tagline") or config.get("tagline") or "").strip()
        row["handle"] = handle or None
        row["tagline"] = line or None
        out.append(row)
    return out
