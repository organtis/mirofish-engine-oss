"""English by default (Mirai app fork): runs were written in Chinese without a header."""

import threading

from app import create_app
from app.utils import locale


def test_no_header_means_english():
    app = create_app()
    with app.test_request_context("/"):
        assert locale.get_locale() == "en"
        assert "English" in locale.get_language_instruction()


def test_unknown_header_means_english_and_known_ones_are_kept():
    app = create_app()
    with app.test_request_context("/", headers={"Accept-Language": "fr"}):
        assert locale.get_locale() == "en"
    with app.test_request_context("/", headers={"Accept-Language": "zh"}):
        assert locale.get_locale() == "zh"


def test_background_threads_default_to_english():
    seen = []
    thread = threading.Thread(target=lambda: seen.append(locale.get_locale()))
    thread.start()
    thread.join()
    assert seen == ["en"]
