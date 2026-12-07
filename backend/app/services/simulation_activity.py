"""
What the agents actually said in a run, for the report (Mirai app fork).

The knowledge graph the report agent searches is built from research sources before the
simulation; agent activity is not written back to it (graph memory updates are off). So
the graph's facts are real-world background, and only the run's action log holds what
the agents did, under their handles (Mirai app fork, 2026-11-27: agents are modelled
on the research entities and named by handles, agent_identity.py; what they say is
simulated, so it is credited to the handle, never to the real person or organisation).

This module reads that log, lets the report agent search it, and checks every quote in
a written section against it: a block quote that is not an agent's own words is turned
back into plain text, so "Quoted in the simulation" is only ever shown on agent text.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..utils.logger import get_logger

logger = get_logger("mirofish.simulation_activity")

_WRITTEN = {"CREATE_POST", "CREATE_COMMENT", "QUOTE_POST"}
# CJK characters are tokens one by one; other scripts by word (with inner apostrophes).
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
_TOKEN = re.compile(rf"[{_CJK}]|[^\W_{_CJK}]+(?:'[^\W_{_CJK}]+)*")
_CURLY = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
_ELLIPSIS = re.compile(r"\u2026|\.{3}|\[\s*\.\.\.\s*\]")
MAX_POST_CHARS = 600
# A quote counts as an agent's words only when it is a contiguous run of one post's
# words, in order; "..." marks an allowed gap. Paraphrase, reordering or an added
# "not" fails.
MIN_QUOTE_WORDS = 4


@dataclass(frozen=True)
class Post:
    name: str
    round_num: int
    platform: str
    kind: str
    text: str
    # The OASIS agent id, when the action log has it (agent snapshot).
    agent_id: Optional[int] = None


def _words(text: str) -> List[str]:
    return [w.lower() for w in _TOKEN.findall(str(text or "").translate(_CURLY))]


def _agent_id(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def posts_from_actions(actions: Iterable[Any]) -> List[Post]:
    """Written actions (posts, comments, quote posts) with their text, oldest first."""
    posts = []
    for action in actions:
        data = action.to_dict() if hasattr(action, "to_dict") else dict(action)
        if data.get("action_type") not in _WRITTEN:
            continue
        args = data.get("action_args") or {}
        # A quote post's own words are in quote_content; original_content is the quoted
        # post, someone else's text.
        field = "quote_content" if data.get("action_type") == "QUOTE_POST" else "content"
        text = str(args.get(field) or "").strip()
        name = str(data.get("agent_name") or "").strip()
        if not text or not name:
            continue
        posts.append(Post(
            name=name,
            round_num=int(data.get("round_num") or 0),
            platform=str(data.get("platform") or ""),
            kind=str(data.get("action_type")),
            text=text,
            agent_id=_agent_id(data.get("agent_id")),
        ))
    posts.sort(key=lambda p: p.round_num)
    return _one_per_opening_post(posts)


def _one_per_opening_post(posts: List[Post]) -> List[Post]:
    """Each opening post once (Mirai app fork, 2026-12-06).

    The opening posts are published on every platform of the run, so the log holds one
    copy per platform; and runs recorded before the run loop was fixed logged each one a
    second time in a later round. Both are the same post: keep the round-0 copy. A later
    post is dropped only when its author published exactly that text as an opening post;
    other repeated words are the agent's own and stay.
    """
    opening = set()
    out = []
    for post in posts:
        key = (post.name, post.text)
        if post.kind == "CREATE_POST" and key in opening:
            continue
        if post.kind == "CREATE_POST" and post.round_num == 0:
            opening.add(key)
        out.append(post)
    return out


_CACHE: Dict[str, Tuple[float, Any]] = {}
CACHE_SECONDS = 600


def cached(key: str, load):
    """A short-lived cache: report chat builds a new agent for every message."""
    import time
    now = time.monotonic()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < CACHE_SECONDS:
        return hit[1]
    value = load()
    _CACHE[key] = (now, value)
    for old in [k for k, (at, _) in _CACHE.items() if now - at >= CACHE_SECONDS]:
        _CACHE.pop(old, None)
    return value


def load_posts(simulation_id: str) -> List[Post]:
    try:
        from .simulation_runner import SimulationRunner
        return posts_from_actions(SimulationRunner.get_all_actions(simulation_id))
    except Exception:
        logger.exception("could not read the simulation's actions")
        return []


def simulated_time(round_num: int, minutes_per_round: int = 60) -> str:
    """When a post was written, in the run's simulated time, never as an engine round
    (Mirai app fork, 2026-12-06). Round 0 holds the opening posts; round n starts
    (n - 1) rounds into the run, which starts at Day 1, 00:00."""
    if round_num <= 0:
        return "opening post"
    minutes = (round_num - 1) * max(int(minutes_per_round or 60), 1)
    return f"Day {minutes // 1440 + 1}, {(minutes // 60) % 24:02d}:{minutes % 60:02d}"


def _format(post: Post, minutes_per_round: int = 60) -> str:
    # Mirai app fork, 2026-12-06: simulated time instead of the engine round and the
    # platform name; the writer repeated both to readers.
    text = post.text if len(post.text) <= MAX_POST_CHARS else post.text[:MAX_POST_CHARS] + "…"
    kind = {"CREATE_COMMENT": "reply", "QUOTE_POST": "quote post"}.get(post.kind, "post")
    when = simulated_time(post.round_num, minutes_per_round)
    label = when if post.round_num <= 0 else f"{when}, {kind}"
    return f'- [{label}] {post.name}: "{text}"'


# Mirai app fork, 2026-12-06: no counts of the record or of the posts shown, and no
# word on how they were picked: the writer reported them ("the 20-post samples do not
# show the full 589-post record").
_RESULT_NOTE = (
    "These are the agents' own words under their handles. The agents are modelled on "
    "research entities, but their words are simulated: quote them exactly, as a block "
    "quote, attributed to the handle shown, never as words of the real person or "
    "organisation. Write about what the agents said and when, never about this list: "
    "not how many posts it holds, how they were chosen, or that it is a search result."
)


def search_posts(posts: List[Post], query: str, limit: int = 15,
                 minutes_per_round: int = 60) -> str:
    """The posts that share the most words with the query (all posts when it matches none)."""
    limit = max(1, min(int(limit or 15), 40))
    if not posts:
        return ("No agent posts were recorded in this simulation. Say so plainly; do not "
                "quote anything as said in the simulation.")
    query_words = {w for w in _words(query) if len(w) > 2}
    scored = []
    for i, post in enumerate(posts):
        words = set(_words(post.text))
        scored.append((len(query_words & words), -i, post))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    chosen = [s[2] for s in scored[:limit]]
    chosen.sort(key=lambda p: p.round_num)
    header = "Agent posts from this simulation on the topic, oldest first. " + _RESULT_NOTE
    return header + "\n" + "\n".join(_format(p, minutes_per_round) for p in chosen)


def overview(posts: List[Post], top: int = 12, minutes_per_round: int = 60) -> str:
    """Who was most active, and some posts across the run, for planning the report."""
    if not posts:
        return "No agent posts were recorded in this simulation."
    counts: Dict[str, int] = {}
    for post in posts:
        counts[post.name] = counts.get(post.name, 0) + 1
    busiest = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:top]
    last = max(p.round_num for p in posts)
    end = simulated_time(last, minutes_per_round).split(",")[0] if last > 0 else "the opening posts"
    lines = [
        f"Agents posted from the opening posts to {end} of the simulated time.",
        "Most active agents (handles): " + "; ".join(n for n, _ in busiest),
        "Posts from across the run:",
    ]
    step = max(1, len(posts) // 8)
    lines += [_format(p, minutes_per_round) for p in posts[::step][:8]]
    return "\n".join(lines)


# An attribution is short ("— Nadia Brook, people operations lead"); anything longer
# after the dash is the writer's own text and is kept as a paragraph.
_DASH_ATTRIBUTION = re.compile(r"^\s*[\u2014\u2013-]{1,2}\s+((?:\S+\s*){1,8})$")


def _split_quote(text: str) -> Tuple[str, str]:
    """(quoted words, what follows them). Text in quotation marks is the quote, from the
    first mark to the last, so quotation marks inside a quote are kept."""
    text = text.translate(_CURLY).strip()
    match = re.match(r'^(?:\*{0,2}([^"]{1,100}?)\*{0,2}\s*[:\uff1a]\s*)?"(.+)"(.*)$', text, re.S)
    if match:
        return match.group(2).strip(), (match.group(3) or "").strip()
    return text, ""


def _contiguous(needle: List[str], hay: List[str], start: int) -> int:
    """Index after the first run of needle in hay at or after start, or -1."""
    n = len(needle)
    for i in range(start, len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i + n
    return -1


_NEGATION = {"not", "no", "never", "nor", "cannot", "without", "neither", "none",
             "\u4e0d", "\u6ca1", "\u672a", "\u522b", "\u65e0"}
MIN_PIECE_WORDS = 3


def _negates(token: str) -> bool:
    return token in _NEGATION or token.endswith("n't")


def matching_post(quote: str, posts: List[Post]) -> Optional[Post]:
    """The post whose words the quote reproduces, in order. "…" may skip words, but each
    piece must be 3+ words and a skipped part may not hold a negation, so an ellipsis
    cannot turn "I don't think" into "I … think"."""
    pieces = [_words(p) for p in _ELLIPSIS.split(quote)]
    pieces = [p for p in pieces if p]
    if sum(len(p) for p in pieces) < MIN_QUOTE_WORDS:
        return None
    if len(pieces) > 1 and any(len(p) < MIN_PIECE_WORDS for p in pieces):
        return None
    for post in posts:
        hay = _words(post.text)
        at = 0
        for n, piece in enumerate(pieces):
            end = _contiguous(piece, hay, at)
            if end < 0:
                break
            start = end - len(piece)
            if n > 0 and any(_negates(t) for t in hay[at:start]):
                break
            at = end
        else:
            return post
    return None


def _trailing_text(after: str) -> str:
    """What follows a quote, minus a dash attribution (replaced by the post's author)."""
    return "" if _DASH_ATTRIBUTION.match(after) else after


def keep_agent_quotes(markdown: str, posts: List[Post]) -> Tuple[str, int, int]:
    """Block quotes that are not an agent's own words become plain paragraphs.

    A kept quote is rewritten as `> "words" — Agent name` (the post's own author) and set
    apart by blank lines, since a client may label a whole paragraph as a simulation quote.
    A dash attribution is replaced by that name; other text after the quote becomes its
    own paragraph.
    Returns the section text, quotes kept and quotes turned into plain text.
    """
    lines = markdown.split("\n")
    out: List[str] = []
    kept = dropped = 0

    def blank_line():
        if out and out[-1].strip():
            out.append("")

    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith(">"):
            if lines[i].strip() and out and out[-1].startswith("> "):
                out.append("")
            out.append(lines[i])
            i += 1
            continue
        block: List[str] = []
        while i < len(lines) and lines[i].lstrip().startswith(">"):
            block.append(re.sub(r"^\s*>\s?", "", lines[i]))
            i += 1
        text = " ".join(b.strip() for b in block if b.strip())
        quote, after = _split_quote(text)
        post = matching_post(quote, posts)
        if post is None:
            if out and out[-1].startswith("> "):
                out.append("")
            out.extend(block)
            dropped += 1
            continue
        kept += 1
        blank_line()
        out.append(f'> "{quote}" \u2014 {post.name}')
        rest = _trailing_text(after)
        if rest:
            out.append("")
            out.append(rest)
    if dropped:
        logger.info("report quotes not found in agent posts turned into text: %d (kept %d)",
                    dropped, kept)
    return "\n".join(out), kept, dropped


# A real person or organisation from the research presented as taking part in the
# simulation ("Rui Tan, Greta Holloway … were active"). Research facts that merely name
# them ("the pilot run by 30 Hour Week Network had 1,700 participants") are allowed.
#
# The entity must be written as a proper noun (as in the graph, case-sensitive) and be
# the subject of a participation cue: the cue follows the name within the sentence.
# Weak cues ("posted", "said") count only in a sentence about the simulation.
_STRONG_CUE = re.compile(
    r"\b(?:were|was|remained|became|is|are)\s+(?:\w+\s+){0,3}active\b"
    r"|\bdominated\b|\bled the (?:discussion|debate|conversation)\b|\btook part\b"
    r"|\bjoined the (?:discussion|debate|conversation)\b|\bas (?:an? )?(?:agent|participant)s?\b"
    r"|(?:\u6d3b\u8dc3|\u53d1\u5e16|\u53c2\u4e0e|\u4e3b\u5bfc|\u53d1\u8a00)",
    re.I,
)
# Mirai app fork, 2026-11-27: more speech verbs, and Chinese ones (表示 认为 称 警告 呼吁
# 宣布 指出 强调 批评).
_WEAK_CUE = re.compile(
    r"\b(?:posted|replied|argued|said|wrote|commented|participants?|warned|claimed|urged|"
    r"announced|stated|insisted|demanded|responded|criti[cs]i[sz]ed|praised|suggested|proposed|"
    r"noted|declared|tweeted|shared|accused|welcomed|rejected|defended|questioned|pledged|"
    r"promised|vowed|condemned|called for|pushed for)\b"
    r"|(?:\u8868\u793a|\u8ba4\u4e3a|\u79f0|\u8b66\u544a|\u547c\u5401|\u5ba3\u5e03|\u6307\u51fa|\u5f3a\u8c03|\u6279\u8bc4)",
    re.I,
)
# A weak cue is the entity's own action only when the sentence puts it in the run first.
_SIM_BEFORE = re.compile(r"\bin the simulation\b|\bin round \d+|\u5728\u6a21\u62df\u4e2d", re.I)
_FRAMING = re.compile(r"\bagents?\b|\bgroups?\b|\u6a21\u62df", re.I)
# "agents such as X, Y and <entity>": only capitalised names between the cue and the entity.
_AS_AGENT_BEFORE = re.compile(
    r"\b[Aa]gents?\s+(?:such as|including|like|named)\s+"
    r"(?:[A-Z][\w'\u2019.-]*(?:\s+[A-Z][\w'\u2019.-]*)*(?:,\s*(?:and\s+)?|\s+and\s+))*$"
)
_BOLD_LEAD = re.compile(r"^\s*\*\*[^*]+\*\*\s*")
_ABBREVIATIONS = {"prof", "dr", "mr", "mrs", "ms", "st", "jr", "sr", "vs", "etc", "inc",
                  "ltd", "co", "no", "e.g", "i.e", "u.s", "u.k"}
_LIST_MARKER = re.compile(r"^\s*(?:[-*\u2022]\s+|\d+[.)]\s+)?")


def _sentences(text: str) -> List[str]:
    """Split on sentence ends, not after abbreviations ("Prof.", "i.e.") or initials."""
    out, start = [], 0
    for m in re.finditer(r"[.!?\u3002\uff01\uff1f]+[\"\u201d')\]]*(\s+|$)", text):
        before = text[start:m.start()].split()
        last = before[-1].lower().rstrip(".") if before else ""
        if m.group(0)[0] == "." and (last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha())):
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def _proper_names(entity_names: List[str]) -> List[Tuple[str, re.Pattern]]:
    from .agent_identity import core_phrase as _core_phrase

    patterns = []
    for name in {n.strip() for n in entity_names if n}:
        # Only names that identify someone: 3+ characters, a capital or CJK, and not made
        # only of generic words ("Small Business Owners" is a group, not an entity).
        if len(name) < 3 or name == name.lower() and not re.search(f"[{_CJK}]", name):
            continue
        if not _core_phrase(name) and not re.search(f"[{_CJK}]", name):
            continue
        patterns.append((name, re.compile(r"(?<![^\W_])" + re.escape(name) + r"(?![^\W_])")))
    return patterns


def _claimed(sentence: str, names: List[Tuple[str, re.Pattern]]) -> List[Tuple[str, re.Pattern]]:
    """The entities the sentence presents as taking part in the simulation."""
    found = []
    for name, pattern in names:
        for m in pattern.finditer(sentence):
            after = sentence[m.end():]
            if (_STRONG_CUE.search(after[:120])
                    or (_WEAK_CUE.search(after[:60]) and _SIM_BEFORE.search(sentence[:m.start()]))
                    or _AS_AGENT_BEFORE.search(sentence[:m.start()])):
                found.append((name, pattern))
                break
    return found


def drop_participant_claims(
    markdown: str, entity_names: List[str], handles: Optional[Dict[str, str]] = None,
) -> Tuple[str, int]:
    """Sentences outside block quotes that present a research entity as a participant are
    fixed, paragraph by paragraph. Mirai app fork, 2026-11-27: when every entity the
    sentence presents that way has an agent (`handles`: entity name -> handle), its real
    name is replaced by the agent's handle in that sentence; otherwise the sentence is
    removed. Returns the text and the sentences removed."""
    names = _proper_names(entity_names)
    if not names:
        return markdown, 0
    handles = {k: v for k, v in (handles or {}).items() if k and v}
    removed = 0
    replaced = 0
    out: List[str] = []
    paragraph: List[str] = []

    def fix(sentence: str) -> Optional[str]:
        nonlocal removed, replaced
        claimed = _claimed(sentence, names)
        if not claimed:
            return sentence
        if all(name in handles for name, _ in claimed):
            replaced += 1
            for name, pattern in claimed:
                sentence = pattern.sub(lambda _m, h=handles[name]: h, sentence)
            return sentence
        removed += 1
        return None

    def flush():
        nonlocal removed
        if not paragraph:
            return
        text = " ".join(line.strip() for line in paragraph)
        paragraph.clear()
        lead = _BOLD_LEAD.match(text)
        lead_text = lead.group(0) if lead else ""
        text = text[len(lead_text):]
        kept = [x for x in (fix(sentence) for sentence in _sentences(text)) if x is not None]
        if kept:
            out.append(lead_text + " ".join(kept))

    for line in markdown.split("\n"):
        stripped = line.strip()
        marker = _LIST_MARKER.match(line).group(0)
        if not stripped or stripped.startswith(">") or marker.strip():
            flush()
            if marker.strip() and not stripped.startswith(">"):
                kept = [x for x in (fix(y) for y in _sentences(line[len(marker):])) if x is not None]
                if kept:
                    out.append(marker + " ".join(kept))
            else:
                out.append(line)
            continue
        paragraph.append(line)
    flush()
    _warn_on_framing(out, [p for _, p in names])
    if removed or replaced:
        logger.info("report sentences presenting research entities as participants: %d removed, "
                    "%d given agent handles", removed, replaced)
    return "\n".join(out), removed


def _warn_on_framing(blocks: List[str], names: List[re.Pattern]) -> None:
    """Framing across sentences ("The agents fell into three groups… 30 Hour Week Network,
    Meridian and Larch were the main ones") cannot be removed safely; it is logged so
    the logs show how often it happens."""
    for block in blocks:
        if _FRAMING.search(block) and sum(1 for p in names if p.search(block)) >= 2:
            logger.warning("report paragraph names research entities near agent framing: %s",
                           block[:160])
