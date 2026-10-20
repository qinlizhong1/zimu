import sys
from pathlib import Path
from loguru import logger


def setup_logger(level: str = "INFO", log_dir: str | None = None) -> None:
    logger.remove()
    logger.add(
        sys.stderr, level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )
    if log_dir:
        logger.add(
            str(Path(log_dir) / "video_translator_{time:YYYY-MM-DD}.log"),
            level="DEBUG", rotation="10 MB", retention="7 days",
        )
