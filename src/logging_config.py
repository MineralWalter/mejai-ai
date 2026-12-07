import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path("data") / "logs"
LOG_FILE = LOG_DIR / "pipeline.log"


def configure_logging(level=logging.INFO):
    """Configure console and rotating file logging for the pipeline."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove previous handlers created by this configuration.
    for handler in root_logger.handlers[:]:
        if getattr(handler, "_mejai_pipeline_handler", False):
            root_logger.removeHandler(handler)
            handler.close()

    # Console output.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler._mejai_pipeline_handler = True

    # Keep log files from growing indefinitely.
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler._mejai_pipeline_handler = True

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)