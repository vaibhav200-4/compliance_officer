import sys
from loguru import logger

from app.core.config import PROJECT_ROOT, get_settings


# Remove default logger
logger.remove()


# Console Logger
logger.add(
    sys.stdout,
    level="INFO",
    colorize=True,
    diagnose=False,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    ),
)


# File logging must not prevent ingestion when the log directory is read-only.
try:
    log_dir = PROJECT_ROOT / get_settings().LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_dir / "app.log",
        rotation="10 MB",
        retention="10 days",
        compression="zip",
        level="DEBUG",
        enqueue=True,
        backtrace=True,
        diagnose=False,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | "
            "{level} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
    )
except OSError:
    logger.warning("File logging is unavailable; continuing with console logging only.")


def get_logger():
    """
    Returns configured logger instance.
    """
    return logger
