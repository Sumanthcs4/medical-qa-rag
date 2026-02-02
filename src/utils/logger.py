import logging
import os
import sys
from logging.handlers import RotatingFileHandler


def setup_logger(log_file='logs/app.log'):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    log_file = os.path.join(project_root, log_file)

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger("medical_qa_rag")

    # Read level from env (default INFO)
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(log_level)

    if not logger.handlers:

        #  rotation added
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )

        console_handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger
