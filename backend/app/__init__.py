"""
MiroFish Backend - Flask应用工厂
"""

import hmac
import os
import warnings

# 抑制 multiprocessing resource_tracker 的警告（来自第三方库如 transformers）
# 需要在所有其他导入之前设置
warnings.filterwarnings("ignore", message=".*resource_tracker.*")

from flask import Flask, g, jsonify, request

from .config import Config
from .utils.logger import setup_logger, get_logger


def create_app(config_class=Config):
    """Flask应用工厂函数"""
    app = Flask(__name__)
    app.config.from_object(config_class)
    
    # 设置JSON编码：确保中文直接显示（而不是 \uXXXX 格式）
    # Flask >= 2.3 使用 app.json.ensure_ascii，旧版本使用 JSON_AS_ASCII 配置
    if hasattr(app, 'json') and hasattr(app.json, 'ensure_ascii'):
        app.json.ensure_ascii = False
    
    # 设置日志
    logger = setup_logger('mirofish')
    
    # 只在 reloader 子进程中打印启动信息（避免 debug 模式下打印两次）
    is_reloader_process = os.environ.get('WERKZEUG_RUN_MAIN') == 'true'
    debug_mode = app.config.get('DEBUG', False)
    should_log_startup = not debug_mode or is_reloader_process
    
    if should_log_startup:
        logger.info("=" * 50)
        logger.info("MiroFish Backend 启动中...")
        logger.info("=" * 50)
    
    # Mirai app fork, 2026-11-16: CORS removed (was origins "*"). The engine is an
    # internal service; only the calling service calls it, never a browser.

    # Mirai app fork, 2026-11-16: every route except /health requires the shared
    # token, compared in constant time. Enforced whenever a token is configured; run.py
    # refuses to start the server without one (Config.validate).
    @app.before_request
    def require_api_token():
        token = (app.config.get('ENGINE_API_TOKEN') or '').strip()
        if not token or request.path == '/health':
            return None
        header = request.headers.get('Authorization', '')
        supplied = header[len('Bearer '):] if header.startswith('Bearer ') else ''
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            return jsonify({'success': False, 'error': 'unauthorized'}), 401
        return None

    # Mirai app fork, 2026-11-20 (security): ids are joined to filesystem paths, so they
    # are validated first (path traversal). Every id in the URL, the query string or a
    # JSON/form body must match the safe pattern before a route sees it.
    from .utils.safe_paths import is_safe_id
    path_id_fields = ('project_id', 'simulation_id', 'report_id', 'task_id', 'graph_id')

    @app.before_request
    def reject_unsafe_ids():
        sources = [request.view_args or {}, request.args]
        if request.is_json:
            body = request.get_json(silent=True)
            if isinstance(body, dict):
                sources.append(body)
        elif request.mimetype in ('application/x-www-form-urlencoded', 'multipart/form-data'):
            sources.append(request.form)
        for source in sources:
            for field in path_id_fields:
                if field not in source:
                    continue
                value = source.get(field)
                if value is None or value == '':
                    continue  # not given; the route reports a missing id (managers reject it)
                if not is_safe_id(value):
                    return jsonify({'success': False, 'error': f'invalid {field}'}), 400
        return None

    # Mirai app fork, 2026-11-19: per-run LLM token accounting. The hook wraps
    # the openai SDK once per process; the scope comes from X-MiroFish-Run and the route,
    # and is reset after each request (server threads are reused).
    from .utils import usage
    usage.install()

    @app.before_request
    def set_usage_scope():
        run = usage.valid_run_id(request.headers.get(usage.RUN_HEADER))
        g._usage_scope_tokens = usage.set_scope(run, usage.purpose_for_endpoint(request.endpoint))
        return None

    @app.teardown_request
    def reset_usage_scope(_error=None):
        tokens = g.pop('_usage_scope_tokens', None)
        if tokens is not None:
            try:
                usage.reset_scope(tokens)
            except (ValueError, RuntimeError):
                pass  # reset from another context; the next request sets its own scope

    # 注册模拟进程清理函数（确保服务器关闭时终止所有模拟进程）
    from .services.simulation_runner import SimulationRunner
    SimulationRunner.register_cleanup()
    if should_log_startup:
        logger.info("已注册模拟进程清理函数")
    
    # 请求日志中间件
    @app.before_request
    def log_request():
        logger = get_logger('mirofish.request')
        logger.debug(f"请求: {request.method} {request.path}")
        # Mirai app fork, 2026-11-16: request bodies are no longer logged; they carry
        # scenario text, which must not end up in logs.
    
    @app.after_request
    def log_response(response):
        logger = get_logger('mirofish.request')
        logger.debug(f"响应: {response.status_code}")
        return response

    # Mirai app fork, 2026-11-16: stack traces never leave the server. Upstream adds
    # a "traceback" field to many error responses; it is logged here and removed from
    # the body.
    @app.after_request
    def strip_tracebacks(response):
        if response.is_json and not response.direct_passthrough:
            body = response.get_json(silent=True)
            if isinstance(body, dict) and 'traceback' in body:
                get_logger('mirofish.request').error(
                    f"error on {request.method} {request.path}: {body.get('error')}\n"
                    f"{body.pop('traceback')}"
                )
                # Server errors carry raw exception text (provider bodies, paths): replace
                # it. 4xx messages are deliberate and kept.
                if response.status_code >= 500:
                    body['error'] = 'internal error'
                response.set_data(app.json.dumps(body))
        return response

    # Mirai app fork, 2026-11-20 (security): an unsafe id that reaches a path builder
    # some other way than the request check above is still a client error.
    from .utils.safe_paths import UnsafeIdError

    @app.errorhandler(UnsafeIdError)
    def handle_unsafe_id(error):
        return jsonify({'success': False, 'error': str(error)}), 400

    @app.errorhandler(Exception)
    def handle_unexpected(error):
        from werkzeug.exceptions import HTTPException
        if isinstance(error, HTTPException):
            return jsonify({'success': False, 'error': error.name}), error.code
        get_logger('mirofish.request').exception("unhandled error")
        return jsonify({'success': False, 'error': 'internal error'}), 500
    
    # 注册蓝图
    from .api import graph_bp, simulation_bp, report_bp, usage_bp
    app.register_blueprint(graph_bp, url_prefix='/api/graph')
    app.register_blueprint(simulation_bp, url_prefix='/api/simulation')
    app.register_blueprint(report_bp, url_prefix='/api/report')
    # Mirai app fork, 2026-11-19: per-run token usage.
    app.register_blueprint(usage_bp, url_prefix='/api/usage')
    
    # 健康检查
    @app.route('/health')
    def health():
        return {'status': 'ok', 'service': 'MiroFish Backend'}
    
    if should_log_startup:
        logger.info("MiroFish Backend 启动完成")
    
    return app

