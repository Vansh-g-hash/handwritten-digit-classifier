"""Professional, privacy-conscious logging setup.

Rules enforced by convention across the codebase (see docs/SECURITY.md):
  * never log raw image bytes or pixel arrays
  * never log full uploaded filenames (hash them first)
  * never log PDF report contents
  * always log sanitized, structured, single-line messages
"""

from __future__ import annotations

import hashlib
import logging
import logging.handlers
import sys

from src.utils.paths import LOGS_DIR

_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once: console handler + rotating file handler."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    try:
        file_handler = logging.handlers.RotatingFileHandler(
            LOGS_DIR / "digitvision.log",
            maxBytes=2_000_000,
            backupCount=3,
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        # Read-only filesystem (some deployment targets) - console-only is fine.
        pass

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


def sanitize_filename(filename: str) -> str:
    """Return a short, non-identifying token for a filename, safe to log.

    We never log user-supplied filenames verbatim (they can contain personal
    information). Instead we log the extension plus a short hash.
    """
    if not filename:
        return "unknown"
    suffix = ""
    if "." in filename:
        suffix = "." + filename.rsplit(".", 1)[-1].lower()[:8]
    digest = hashlib.sha256(filename.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"file-{digest}{suffix}"
