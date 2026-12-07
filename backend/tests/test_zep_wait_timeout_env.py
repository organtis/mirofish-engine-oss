"""ZEP_INGESTION_WAIT_TIMEOUT_SECONDS env override (Mirai app fork)."""

from app.utils import zep


def test_default_is_600(monkeypatch):
    monkeypatch.delenv("ZEP_INGESTION_WAIT_TIMEOUT_SECONDS", raising=False)
    assert zep._ingestion_wait_timeout() == 600


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("ZEP_INGESTION_WAIT_TIMEOUT_SECONDS", "1800")
    assert zep._ingestion_wait_timeout() == 1800


def test_invalid_values_keep_the_default(monkeypatch):
    for value in ["", "abc", "-5", "0", "12.5"]:
        monkeypatch.setenv("ZEP_INGESTION_WAIT_TIMEOUT_SECONDS", value)
        assert zep._ingestion_wait_timeout() == 600, value
