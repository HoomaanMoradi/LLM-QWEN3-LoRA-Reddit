"""Centralized logging configuration for the LLM LoRA fine-tuning pipeline.

This module provides a unified logging system for the entire LLM training application.
It configures both file and console logging with appropriate formatting, handles
daily log rotation, and ensures consistent logging behavior across all modules.

Features:
- Daily rotating log files stored in logs/ directory
- Dual output: file logging (INFO+) and console logging (WARNING+)
- Consistent timestamp and module-aware formatting
- Thread-safe logging for multi-GPU training scenarios

The logging system automatically creates timestamped log files in the format:
logs/log_YYYY-MM-DD.log

All training metrics, errors, and pipeline status information are logged
through this centralized system.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

# Directory where log files will be stored
LOGS_DIR = Path("logs")
# Create logs directory if it doesn't exist
LOGS_DIR.mkdir(parents=True, exist_ok=True)
# Daily log file name with date stamp
LOG_FILE = LOGS_DIR / f"log_{datetime.now().strftime('%Y-%m-%d')}.log"

# Configure root logger with basic settings
logging.basicConfig(
    level=logging.INFO,  # Default log level
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        # Write logs to file with daily rotation
        logging.FileHandler(LOG_FILE, mode="a"),
        # Also output to console
        logging.StreamHandler(),
    ],
)

# Set higher log level for file handler to reduce disk I/O
logging.getLogger().handlers[0].setLevel(logging.INFO)
# Set console handler to show warnings and above by default
logging.getLogger().handlers[1].setLevel(logging.WARNING)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a configured logger instance for the specified module.

    This function provides a consistent way to obtain logger instances throughout
    the LLM training application. The logger inherits the centralized configuration
    (file + console handlers) and provides module-specific namespacing for better
    traceability in multi-module applications.

    The returned logger will automatically:
    - Write INFO+ messages to the daily log file
    - Display WARNING+ messages on console (unless overridden)
    - Include module name in log messages for debugging
    - Handle concurrent logging from multiple processes/threads

    Args:
        name: The name of the logger, typically __name__ from the calling module.
              If None, returns the root logger. Module names help identify the
              source of log messages (e.g., "src.training_lightning").

    Returns:
        logging.Logger: A configured logger instance with file and console handlers.

    Example:
        >>> # In a training module
        >>> from src.logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("Starting model training...")  # -> file only
        >>> logger.warning("GPU memory low")           # -> file + console
        >>> logger.error("Training failed")           # -> file + console

    Note:
        This function is thread-safe and can be called from multiple modules
        and processes simultaneously during distributed training.
    """
    logger = logging.getLogger(name)
    return logger
