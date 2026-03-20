import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Create or retrieve a configured logger.

    Args:
        name (str): Usually __name__ or ClassName

    Returns:
        logging.Logger
    """
    try:
        logger = logging.getLogger(name)

        # Prevent duplicate handlers
        if logger.hasHandlers():
            return logger

        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S"
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

        # Prevent propagation to root logger (avoids duplicate logs)
        logger.propagate = False

        return logger

    except Exception as e:
        # Fallback: minimal logger that prints to console
        print(f"Logger setup failed for {name}: {e}", file=sys.stderr)
        fallback_logger = logging.getLogger(f"fallback_{name}")
        fallback_logger.addHandler(logging.StreamHandler(sys.stdout))
        fallback_logger.setLevel(logging.INFO)
        return fallback_logger