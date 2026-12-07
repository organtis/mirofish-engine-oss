"""A failed graph build marks its task failed (Mirai app fork)."""
from unittest.mock import MagicMock

from zep_cloud.core.api_error import ApiError as ZepApiError

from app.services.graph_builder import GraphBuilderService


def _service(error):
    service = GraphBuilderService.__new__(GraphBuilderService)
    service.client = MagicMock()
    service.task_manager = MagicMock()
    service.create_graph = MagicMock(side_effect=error)
    return service


def test_a_failed_graph_build_marks_the_task_failed():
    service = _service(RuntimeError("zep down"))

    service._build_graph_worker("task-1", "text", {}, "g", 500, 50, 3, locale="en")

    service.task_manager.fail_task.assert_called_once_with(
        "task-1", "zep down", error_code=None
    )


def test_a_graph_quota_error_carries_its_code():
    # 2026-11-24: an out-of-quota graph provider answer fails the task with GRAPH_QUOTA.
    service = _service(ZepApiError(status_code=402, body={"message": "payment required"}))

    service._build_graph_worker("task-1", "text", {}, "g", 500, 50, 3, locale="en")

    assert service.task_manager.fail_task.call_args.kwargs["error_code"] == "GRAPH_QUOTA"
