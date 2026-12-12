"""gluomem_bench — Evaluation, tuning, and prompt-optimization suite for GluoMem."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gluomem-bench")
except PackageNotFoundError:
    __version__ = "uninstalled"
