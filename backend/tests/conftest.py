"""Shared test setup. Added 2026-11-16 (Mirai app fork); see MODIFICATIONS.md."""

import pytest

from app.config import Config


@pytest.fixture(autouse=True)
def _no_local_secrets(monkeypatch):
    """Tests must not depend on the developer's .env: the API token and secret start
    unset, and a test that needs a token sets it on the app explicitly."""
    monkeypatch.setattr(Config, "ENGINE_API_TOKEN", None)
    monkeypatch.setattr(Config, "SECRET_KEY", None)


@pytest.fixture(autouse=True)
def _no_leftover_feed_cap():
    """Importing a simulation script patches OASIS's feed (app/services/feed_cap.py);
    restore it after each test so later tests see upstream OASIS."""
    yield
    import sys

    if "oasis.social_platform.platform_utils" in sys.modules:
        from app.services import feed_cap

        feed_cap.uninstall()
