# -*- coding: utf-8 -*-
"""Strategy package — shared between backtest and live."""

from __future__ import annotations

from .active_strategy import (
    active_pointer_path,
    legacy_active_path,
    load_strategy_payload,
    project_root,
    strategy_file_candidates,
)

__all__ = [
    "active_pointer_path",
    "legacy_active_path",
    "load_strategy_payload",
    "project_root",
    "strategy_file_candidates",
]
