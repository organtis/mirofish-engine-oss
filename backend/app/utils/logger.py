"""
日志配置模块
提供统一的日志管理，同时输出到控制台和文件
"""

import os
import re
import sys
import time
import logging
import threading
from logging.handlers import TimedRotatingFileHandler
from typing import List, Optional


def _ensure_utf8_stdout():
    """
    确保 stdout/stderr 使用 UTF-8 编码
    解决 Windows 控制台中文乱码问题
    """
    if sys.platform == 'win32':
        # Windows 下重新配置标准输出为 UTF-8
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'reconfigure'):
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')


# 日志目录
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'logs')

# Mirai app fork, 2026-11-20 (privacy): log lines carry user text (entity and project
# names, model output snippets), so log files are kept for a bounded time. Every engine
# logger writes to ONE shared handler on `logs/engine.log`, rotated at midnight to
# `engine.log.YYYY-MM-DD`. Files older than ENGINE_LOG_RETENTION_DAYS (default 14,
# provisional) are removed at startup and at each rollover, including the pre-fork daily
# files (`YYYY-MM-DD.log`, `YYYY-MM-DD.log.N`). See MODIFICATIONS.md.
LOG_FILE_NAME = 'engine.log'
LOG_RETENTION_ENV = 'ENGINE_LOG_RETENTION_DAYS'
DEFAULT_LOG_RETENTION_DAYS = 14
_LOG_FILE_RE = re.compile(
    r'(engine\.log\.\d{4}-\d{2}-\d{2}|\d{4}-\d{2}-\d{2}\.log(\.\d+)?)'
)
# Mirai app fork, 2026-11-27: every line shows the run it serves ("run=-" when none),
# from the caller's X-MiroFish-Run header, carried into threads and the simulation
# subprocess (utils/usage.py, install_log_run_id). See MODIFICATIONS.md.
from .usage import NO_RUN, install_log_run_id  # noqa: E402

install_log_run_id()
_RUN_DEFAULTS = {'run_id': NO_RUN}
_DETAILED_FORMAT = logging.Formatter(
    '[%(asctime)s] %(levelname)s [run=%(run_id)s] [%(name)s.%(funcName)s:%(lineno)d] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    defaults=_RUN_DEFAULTS,
)


def log_retention_days() -> int:
    """Days a log file is kept: ENGINE_LOG_RETENTION_DAYS when a positive integer, else 14."""
    try:
        days = int((os.environ.get(LOG_RETENTION_ENV) or '').strip())
    except ValueError:
        return DEFAULT_LOG_RETENTION_DAYS
    return days if days > 0 else DEFAULT_LOG_RETENTION_DAYS


def prune_logs(directory: str, days: int, now: Optional[float] = None) -> List[str]:
    """
    Removes the engine's log files (rotated and pre-fork daily files, never the active
    `engine.log`) last written more than `days` days ago. Regular files only, never a
    symlink. Returns the removed paths; never raises.
    """
    removed: List[str] = []
    cutoff = (time.time() if now is None else now) - days * 24 * 3600
    try:
        names = os.listdir(directory)
    except OSError:
        return removed
    for name in names:
        if not _LOG_FILE_RE.fullmatch(name):
            continue
        path = os.path.join(directory, name)
        try:
            if os.path.islink(path) or not os.path.isfile(path):
                continue
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed.append(path)
        except OSError:
            continue
    return removed


class RetentionFileHandler(TimedRotatingFileHandler):
    """Rotates at midnight; each rollover also prunes files past the retention."""

    def __init__(self, directory: str, days: int):
        self.retention_days = days
        # Today's file plus days - 1 rotated ones (backupCount 0 would mean keep all).
        super().__init__(
            os.path.join(directory, LOG_FILE_NAME),
            when='midnight',
            backupCount=max(days - 1, 1),
            encoding='utf-8',
        )

    def doRollover(self):
        super().doRollover()
        prune_logs(os.path.dirname(self.baseFilename), self.retention_days)

    def reopen(self):
        """
        Drops the inherited stream and rollover time. gunicorn builds this handler in the
        master (gunicorn.conf.py imports the app) and forks workers from it: a replacement
        worker would otherwise keep writing to a file an earlier worker already rotated
        away, never rotating again. The next record reopens `engine.log`, and the rollover
        time follows its last write, as at startup.
        """
        self.acquire()
        try:
            if self.stream is not None:
                try:
                    self.stream.close()
                except OSError:
                    pass
                self.stream = None
            try:
                last_write = int(os.stat(self.baseFilename).st_mtime)
            except OSError:
                last_write = int(time.time())
            self.rolloverAt = self.computeRollover(last_write)
        finally:
            self.release()


def build_file_handler(directory: str, days: int) -> RetentionFileHandler:
    """Prunes old files (startup) and returns the rotating handler for `directory`."""
    os.makedirs(directory, exist_ok=True)
    prune_logs(directory, days)
    handler = RetentionFileHandler(directory, days)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_DETAILED_FORMAT)
    return handler


_shared_handler: Optional[RetentionFileHandler] = None
_shared_handler_lock = threading.Lock()


def _shared_file_handler() -> RetentionFileHandler:
    """One file handler for every engine logger: two handlers rotating the same file
    would rename it under each other."""
    global _shared_handler
    with _shared_handler_lock:
        if _shared_handler is None:
            _shared_handler = build_file_handler(LOG_DIR, log_retention_days())
        return _shared_handler


def _reopen_shared_handler_after_fork() -> None:
    if _shared_handler is not None:
        _shared_handler.reopen()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reopen_shared_handler_after_fork)


def setup_logger(name: str = 'mirofish', level: int = logging.DEBUG) -> logging.Logger:
    """
    设置日志器
    
    Args:
        name: 日志器名称
        level: 日志级别
        
    Returns:
        配置好的日志器
    """
    # 确保日志目录存在
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 创建日志器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 阻止日志向上传播到根 logger，避免重复输出
    logger.propagate = False
    
    # 如果已经有处理器，不重复添加
    if logger.handlers:
        return logger
    
    # 日志格式
    # Mirai app fork, 2026-11-27: with the run id (above).
    simple_formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s [run=%(run_id)s]: %(message)s',
        datefmt='%H:%M:%S',
        defaults=_RUN_DEFAULTS,
    )
    
    # 1. 文件处理器 - 详细日志（每日轮转，有保留期限）
    # Mirai app fork, 2026-11-20: one shared handler with bounded retention (above).
    file_handler = _shared_file_handler()
    
    # 2. 控制台处理器 - 简洁日志（INFO及以上）
    # 确保 Windows 下使用 UTF-8 编码，避免中文乱码
    _ensure_utf8_stdout()
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    
    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def get_logger(name: str = 'mirofish') -> logging.Logger:
    """
    获取日志器（如果不存在则创建）
    
    Args:
        name: 日志器名称
        
    Returns:
        日志器实例
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger


# 创建默认日志器
logger = setup_logger()


# 便捷方法
def debug(msg: str, *args, **kwargs) -> None:
    logger.debug(msg, *args, **kwargs)

def info(msg: str, *args, **kwargs) -> None:
    logger.info(msg, *args, **kwargs)

def warning(msg: str, *args, **kwargs) -> None:
    logger.warning(msg, *args, **kwargs)

def error(msg: str, *args, **kwargs) -> None:
    logger.error(msg, *args, **kwargs)

def critical(msg: str, *args, **kwargs) -> None:
    logger.critical(msg, *args, **kwargs)

