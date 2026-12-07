"""The by-simulation report lookup returns the newest report. Added 2026-11-25 (Mirai
app fork); see MODIFICATIONS.md.

A simulation can hold several reports: a report that failed and the one generated after
it. The lookup used to return the first match in directory listing order, which is
filesystem-dependent (hash order on ext4 and APFS, not creation order), so a retried
report could stay hidden behind the failed one. Each test runs with both listing orders
so it never passes by accident of the filesystem.
"""

import os

import pytest

from app import create_app
from app.models.task import TaskManager
from app.services import report_agent
from app.services.report_agent import Report, ReportManager, ReportStatus

TOKEN = "t" * 40
SIM = "sim_retry"
OLD_FAILED = "report_aaaa_failed"
NEW_REPORT = "report_zzzz_new"


@pytest.fixture
def reports_dir(tmp_path, monkeypatch):
    root = tmp_path / "reports"
    root.mkdir()
    monkeypatch.setattr(ReportManager, "REPORTS_DIR", str(root))
    monkeypatch.setattr(TaskManager(), "_tasks", {})
    return root


@pytest.fixture
def client():
    app = create_app()
    app.config.update(TESTING=True, ENGINE_API_TOKEN=TOKEN)
    return app.test_client()


def _auth():
    return {"Authorization": f"Bearer {TOKEN}"}


def _force_listing(monkeypatch, reports_dir, order):
    """Make os.listdir return the reports folder in a fixed order."""
    real = os.listdir

    def listdir(path="."):
        if os.path.abspath(path) == os.path.abspath(str(reports_dir)):
            return list(order)
        return real(path)

    monkeypatch.setattr(report_agent.os, "listdir", listdir)


def _save(report_id, status, created_at):
    ReportManager.save_report(Report(
        report_id=report_id,
        simulation_id=SIM,
        graph_id="graph_1",
        simulation_requirement="scenario",
        status=status,
        markdown_content="# Report" if status == ReportStatus.COMPLETED else "",
        created_at=created_at,
        error="boom" if status == ReportStatus.FAILED else None,
    ))


ORDERS = {
    "failed_listed_first": [OLD_FAILED, NEW_REPORT],
    "new_listed_first": [NEW_REPORT, OLD_FAILED],
}


@pytest.fixture(params=sorted(ORDERS))
def retried(request, reports_dir, monkeypatch):
    """One failed report and a newer, completed one for the same simulation."""
    _save(OLD_FAILED, ReportStatus.FAILED, "2026-11-25T10:00:00.000000")
    _save(NEW_REPORT, ReportStatus.COMPLETED, "2026-11-25T10:30:00.000000")
    _force_listing(monkeypatch, reports_dir, ORDERS[request.param])
    return reports_dir


def test_manager_lookup_returns_newest_report_after_retry(retried):
    report = ReportManager.get_report_by_simulation(SIM)
    assert report is not None
    assert report.report_id == NEW_REPORT
    assert report.status == ReportStatus.COMPLETED


def test_by_simulation_route_returns_newest_report_after_retry(retried, client):
    response = client.get(f"/api/report/by-simulation/{SIM}", headers=_auth())
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["report_id"] == NEW_REPORT
    assert data["status"] == "completed"


def test_generate_status_sees_retried_report_completed(retried, client):
    response = client.post(
        "/api/report/generate/status",
        json={"simulation_id": SIM, "task_id": "task_unknown"},
        headers=_auth(),
    )
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["report_id"] == NEW_REPORT
    assert data["status"] == "completed"


def test_check_route_unlocks_after_retry(retried, client):
    response = client.get(f"/api/report/check/{SIM}", headers=_auth())
    data = response.get_json()["data"]
    assert data["report_id"] == NEW_REPORT
    assert data["interview_unlocked"] is True


@pytest.mark.parametrize("order", sorted(ORDERS))
def test_lookup_shows_retry_in_progress_not_old_failure(order, reports_dir, monkeypatch):
    """While the retry is still being written, the lookup reports it, not the failure
    (a caller that saw "failed" would start yet another report)."""
    _save(OLD_FAILED, ReportStatus.FAILED, "2026-11-25T10:00:00.000000")
    _save(NEW_REPORT, ReportStatus.GENERATING, "2026-11-25T10:30:00.000000")
    _force_listing(monkeypatch, reports_dir, ORDERS[order])
    report = ReportManager.get_report_by_simulation(SIM)
    assert report.report_id == NEW_REPORT
    assert report.status == ReportStatus.GENERATING


def test_lookup_ignores_other_simulations(reports_dir):
    _save(OLD_FAILED, ReportStatus.FAILED, "2026-11-25T10:00:00.000000")
    assert ReportManager.get_report_by_simulation("sim_other") is None
