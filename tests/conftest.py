"""Pytest configuration for EvoOpt-Surrogate-Bench."""

from __future__ import annotations

import platform
import sys

if sys.platform == "win32" and hasattr(platform, "_wmi"):
    # Guard against Windows WMI query hangs when PyTorch probes platform metadata
    platform._wmi = None
