import logging
import sys
import traceback
from pathlib import Path
from logging import Filter
from logging.handlers import RotatingFileHandler


class ContextFilter(Filter):
    def __init__(self, config_name='', run_dir='', stage=''):
        super().__init__()
        self.config_name = config_name
        self.run_dir = run_dir
        self.stage = stage

    def filter(self, record):
        record.config_name = self.config_name
        record.run_dir = str(self.run_dir) if self.run_dir else ''
        record.stage = self.stage
        return True


class PipelineLogger:
    _instance = None
    _context_filter = None
    _stage = 'initialized'
    _save_dir = None
    _config_name = ''

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._logger = None
        return cls._instance

    def init_logger(self, config_name: str, save_dir: Path, debug: bool = False):
        self._config_name = config_name
        self._save_dir = save_dir

        if self._logger is not None:
            self._logger.handlers.clear()
            self._logger.filters.clear()
        else:
            self._logger = logging.getLogger('sklearn_pipeline')
            self._logger.setLevel(logging.DEBUG)
            self._logger.propagate = False

        self._context_filter = ContextFilter(
            config_name=config_name,
            run_dir=save_dir,
            stage=self._stage
        )
        self._logger.addFilter(self._context_filter)

        console_formatter = logging.Formatter(
            fmt='[%(asctime)s] [%(levelname)s] [%(stage)s] %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO if not debug else logging.DEBUG)
        console_handler.setFormatter(console_formatter)
        self._logger.addHandler(console_handler)

        log_file = save_dir / 'pipeline.log'
        file_formatter = logging.Formatter(
            fmt='[%(asctime)s] [%(levelname)s] [config=%(config_name)s] [run_dir=%(run_dir)s] [stage=%(stage)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(file_formatter)
        self._logger.addHandler(file_handler)

        return self._logger

    def set_stage(self, stage: str):
        self._stage = stage
        if self._context_filter:
            self._context_filter.stage = stage

    def get_logger(self):
        if self._logger is None:
            raise RuntimeError("Logger not initialized. Call init_logger() first.")
        return self._logger

    def log_error(self, error_msg: str, exc: Exception = None):
        logger = self.get_logger()
        logger.error(error_msg)
        if exc is not None:
            logger.error(f"Exception: {type(exc).__name__}: {str(exc)}")
            logger.error(f"Traceback:\n{traceback.format_exc()}")

    @property
    def stage(self):
        return self._stage

    @property
    def config_name(self):
        return self._config_name

    @property
    def save_dir(self):
        return self._save_dir


def get_logger():
    return PipelineLogger().get_logger()


def set_stage(stage: str):
    PipelineLogger().set_stage(stage)


def log_error(error_msg: str, exc: Exception = None):
    PipelineLogger().log_error(error_msg, exc)
