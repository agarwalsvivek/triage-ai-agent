"""Settings.

Environment variables are read at call time, not import time, so values the
CLI loads from .env are picked up.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/triage_agent/config.py -> project root

DEFAULT_MODEL = "gpt-5.4-mini"
MAX_STEPS = 8            # hard cap on agent loop iterations
MAX_TOOL_OUTPUT = 4000   # chars; keeps context bounded


def model_name() -> str:
    """The model to use; override with TRIAGE_MODEL."""
    return os.environ.get("TRIAGE_MODEL", DEFAULT_MODEL)


def data_dir() -> Path:
    """Folder holding the incident to investigate; override with TRIAGE_DATA_DIR."""
    return Path(os.environ.get("TRIAGE_DATA_DIR") or PROJECT_ROOT / "data")
