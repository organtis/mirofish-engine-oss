"""cap_entities (Mirai app fork): a large graph must not make an unbounded number of agents."""

from app.services.entity_cap import cap_entities


def _ents(spec):
    return [(t, i) for t, n in spec for i in range(n)]


def test_no_cap_or_small_lists_are_unchanged():
    ents = _ents([("A", 3)])
    assert cap_entities(ents, None, lambda e: e[0]) == ents
    assert cap_entities(ents, 0, lambda e: e[0]) == ents
    assert cap_entities(ents, 5, lambda e: e[0]) == ents


def test_round_robin_keeps_every_type_and_the_order():
    ents = _ents([("Worker", 60), ("Company", 30), ("Government", 2)])
    capped = cap_entities(ents, 30, lambda e: e[0])
    assert len(capped) == 30
    types = [t for t, _ in capped]
    assert types.count("Government") == 2
    assert abs(types.count("Worker") - types.count("Company")) <= 1
    assert capped == [e for e in ents if e in capped]  # original order kept


def test_untyped_entities_count_as_one_group():
    ents = _ents([("A", 10)]) + [(None, i) for i in range(10)]
    capped = cap_entities(ents, 4, lambda e: e[0])
    assert len(capped) == 4
