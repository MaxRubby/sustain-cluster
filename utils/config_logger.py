import os
import logging
from datetime import datetime

def setup_logger(log_dir: str, enable_logger: bool):
    if not enable_logger:
        return None

    os.makedirs(log_dir, exist_ok=True)

    # Format: train_YYYYMMDD_HHMMSS.log
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"train_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)

    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)

    # Clear previous handlers (e.g., in Jupyter)
    if logger.hasHandlers():
        logger.handlers.clear()

    # File handler
    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(file_handler)

    # Optional console handler: set to CRITICAL to silence routine INFO logs and
    # avoid UnicodeEncodeError on Windows terminal with GBK codepage. You can
    # raise this to WARNING/INFO if the terminal supports UTF-8 (e.g. after
    # running `chcp 65001`).
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.CRITICAL)
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(console_handler)

    # Prevent log records from propagating to the root logger which may have
    # a StreamHandler using the default (GBK) encoding.
    logger.propagate = False

    return logger
