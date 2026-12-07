"""Per-run LLM token usage (Mirai app fork). Added 2026-11-19; see MODIFICATIONS.md.

GET returns the run's calls and tokens per (purpose, model), with the largest prompt and the
calls over the long-context threshold (2026-11-20), and the run's graph memory (Zep) calls
per (purpose, operation) under "zep" (2026-11-27); DELETE removes the run's file.
Both use the same token auth as every other route (app/__init__.py).
"""

from flask import jsonify

from . import usage_bp
from ..utils import usage


@usage_bp.route('/<run>', methods=['GET'])
def get_usage(run: str):
    if not usage.valid_run_id(run):
        return jsonify({"success": False, "error": "invalid run id"}), 400
    return jsonify({
        "success": True,
        "data": {"run": run, "entries": usage.aggregate(run), "zep": usage.aggregate_zep(run)},
    })


@usage_bp.route('/<run>', methods=['DELETE'])
def delete_usage(run: str):
    if not usage.valid_run_id(run):
        return jsonify({"success": False, "error": "invalid run id"}), 400
    usage.delete(run)
    return jsonify({"success": True, "data": {"run": run}})
