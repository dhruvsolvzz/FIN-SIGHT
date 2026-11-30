
import logging
from logging.config import dictConfig


def setup_logging() -> None:

    logging_config = {
        "version": 1,

        "disable_existing_loggers": False,

        "formatters": {
            "standard": {
                "format": (
                    "%(asctime)s | "
                    "%(levelname)s | "
                    "%(name)s | "
                    "%(message)s"
                )
            }
        },

        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "standard",
                "level": "INFO",
            }
        },

        "loggers": {
            "finsight": {
                "handlers": ["console"],
                "level": "INFO",
                "propagate": False,
            }
        },
    }

    dictConfig(logging_config)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"finsight.{name}")
