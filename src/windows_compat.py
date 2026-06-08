"""Small Windows runtime compatibility helpers."""

from __future__ import annotations

import os
import platform


def patch_platform_machine() -> None:
    """Avoid slow or blocking WMI calls from ``platform.machine()`` on Windows."""
    if os.name != "nt":
        return
    machine = os.environ.get("PROCESSOR_ARCHITECTURE") or "AMD64"
    platform.machine = lambda: machine
    platform.processor = lambda: machine
