"""Mirai app fork, 2026-11-25: the realtime profiles file is replaced whole, never
rewritten in place, so /profiles/realtime never reads a half-written file."""

import csv
import json
import time

import pytest

from app.services import oasis_profile_generator as gen_module
from app.services.zep_entity_reader import EntityNode


def _generator(monkeypatch):
    from app.config import Config

    monkeypatch.setattr(Config, "LLM_API_KEY", "k")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    return gen_module.OasisProfileGenerator()


def _entities(count):
    return [
        EntityNode(uuid=str(i), name=f"Firm {i}", labels=["Entity", "Company"], summary="", attributes={})
        for i in range(count)
    ]


def _complete_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def test_reddit_realtime_file_is_never_half_written(monkeypatch, tmp_path):
    generator = _generator(monkeypatch)
    path = tmp_path / "reddit_profiles.json"
    path.write_text(json.dumps([{"user_id": 99, "name": "Earlier"}]), encoding="utf-8")
    seen_during_writes = []
    real_dump = json.dump

    def dump(obj, f, **kwargs):
        # What a concurrent reader of the profiles file sees while it is being written.
        seen_during_writes.append(_complete_json(path))
        return real_dump(obj, f, **kwargs)

    monkeypatch.setattr(gen_module.json, "dump", dump)
    generator.generate_profiles_from_entities(
        _entities(3), use_llm=False, parallel_count=1, realtime_output_path=str(path), output_platform="reddit"
    )
    assert len(seen_during_writes) >= 3
    assert all(seen is not None for seen in seen_during_writes)
    final = _complete_json(path)
    assert [p["user_id"] for p in final] == [0, 1, 2]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reddit_profiles.json"]


def test_twitter_realtime_file_is_never_half_written(monkeypatch, tmp_path):
    generator = _generator(monkeypatch)
    path = tmp_path / "twitter_profiles.csv"
    path.write_text("user_id,name\n99,Earlier\n", encoding="utf-8")
    seen_during_writes = []
    real_writerows = csv.DictWriter.writerows

    def writerows(self, rows):
        with open(path, encoding="utf-8", newline="") as f:
            seen_during_writes.append(list(csv.DictReader(f)))
        return real_writerows(self, rows)

    monkeypatch.setattr(csv.DictWriter, "writerows", writerows)
    generator.generate_profiles_from_entities(
        _entities(2), use_llm=False, parallel_count=1, realtime_output_path=str(path), output_platform="twitter"
    )
    assert len(seen_during_writes) >= 2
    assert all(len(rows) >= 1 for rows in seen_during_writes)
    with open(path, encoding="utf-8", newline="") as f:
        assert [row["user_id"] for row in csv.DictReader(f)] == ["0", "1"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["twitter_profiles.csv"]


def test_a_failed_write_keeps_the_previous_file_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "reddit_profiles.json"
    path.write_text("[1]", encoding="utf-8")

    def boom(f):
        f.write("[1, 2")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        gen_module._replace_file(str(path), boom)
    assert path.read_text(encoding="utf-8") == "[1]"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reddit_profiles.json"]
