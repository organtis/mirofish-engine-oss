"""Mirai app fork hardening. Added 2026-11-16; see MODIFICATIONS.md."""

from flask import jsonify

from app import create_app
from app.config import Config

TOKEN = "t" * 40


def _app(token=TOKEN):
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=token)

    @app.route("/api/test/boom")
    def boom():
        raise RuntimeError("secret internals")

    @app.route("/api/test/upstream-style-error")
    def upstream_error():
        return jsonify({"success": False, "error": "x", "traceback": "Traceback (most recent call last): ..."}), 500

    return app


def _auth(token=TOKEN):
    return {"Authorization": f"Bearer {token}"}


def test_health_is_open():
    assert _app().test_client().get("/health").status_code == 200


def test_every_api_route_needs_the_token():
    client = _app().test_client()
    app_rules = [r.rule for r in client.application.url_map.iter_rules() if r.rule.startswith("/api/")]
    assert len(app_rules) > 40
    for path in ["/api/graph/project/list", "/api/simulation/list", "/api/report/list"]:
        assert client.get(path).status_code == 401
        assert client.get(path, headers=_auth("wrong" * 10)).status_code == 401
        assert client.get(path, headers={"Authorization": TOKEN}).status_code == 401


def test_the_right_token_gets_through():
    client = _app().test_client()
    assert client.get("/api/test/boom", headers=_auth()).status_code == 500  # past auth


def test_no_cors_headers():
    response = _app().test_client().get(
        "/health", headers={"Origin": "https://evil.example"}
    )
    assert "Access-Control-Allow-Origin" not in response.headers


def test_tracebacks_are_stripped_from_responses():
    client = _app().test_client()
    response = client.get("/api/test/upstream-style-error", headers=_auth())
    assert response.status_code == 500
    assert response.json == {"success": False, "error": "internal error"}


def test_client_errors_keep_their_message_without_the_traceback():
    app = _app()

    @app.route("/api/test/conflict")
    def conflict():
        return jsonify({"success": False, "error": "graph in use", "traceback": "Traceback ..."}), 409

    response = app.test_client().get("/api/test/conflict", headers=_auth())
    assert response.json == {"success": False, "error": "graph in use"}


def test_unhandled_errors_return_a_generic_message():
    response = _app().test_client().get("/api/test/boom", headers=_auth())
    assert response.status_code == 500
    assert response.json == {"success": False, "error": "internal error"}
    assert "secret internals" not in response.get_data(as_text=True)


def test_server_refuses_to_start_without_secret_and_token(monkeypatch):
    monkeypatch.setattr(Config, "SECRET_KEY", None)
    monkeypatch.setattr(Config, "ENGINE_API_TOKEN", "short")
    errors = Config.validate()
    assert any("SECRET_KEY" in e for e in errors)
    assert any("ENGINE_API_TOKEN" in e for e in errors)


def test_whitespace_token_is_rejected(monkeypatch):
    monkeypatch.setattr(Config, "SECRET_KEY", "s" * 40)
    monkeypatch.setattr(Config, "ENGINE_API_TOKEN", " " * 40)
    assert any("ENGINE_API_TOKEN" in e for e in Config.validate())


def test_no_default_secret_key(tmp_path):
    """In a clean process with no SECRET_KEY and no .env, there is no fallback secret."""
    import os
    import subprocess
    import sys

    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k not in ("SECRET_KEY", "ENGINE_API_TOKEN")}
    code = (
        "import dotenv; dotenv.load_dotenv = lambda *a, **k: False\n"
        "from app.config import Config\n"
        "print(repr(Config.SECRET_KEY))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env={**env, "PYTHONPATH": backend},
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "None"
