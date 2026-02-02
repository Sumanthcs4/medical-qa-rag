import logging
import os
import sys
from logging.handlers import RotatingFileHandler


def setup_logger(log_file: str = "logs/app.log"):
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../")
    )

    log_file = os.path.join(project_root, log_file)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("medical_qa_rag")

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(log_level)

    # ⭐ prevent duplicate logs from uvicorn/fastapi
    logger.propagate = False

    if not logger.handlers:

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
        )

        # ----------------------------
        # file rotation
        # ----------------------------
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        # ----------------------------
        # console
        # ----------------------------
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
