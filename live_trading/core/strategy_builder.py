# -*- coding: utf-8 -*-
"""
Strategy Rules Loader — Readonly loader for ML-discovered strategy rules.

The ML discovery pipeline (ml/auto_discoverer.py) runs OFFLINE on
historical data and writes strategy_rules.json. This loader reads
that file at bot startup so the signal engine can use ML rules.

No background tasks, no live training — just load and serve.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import BotConfig, logger


class StrategyRulesLoader:
    """Load ML strategy rules from JSON file (readonly).

    Usage:
        loader = StrategyRulesLoader(config)
        rules = loader.load()  # dict or None
        status = loader.get_status()
    """

    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self._rules: Optional[dict] = None
        self._loaded_at: Optional[datetime] = None
        self._error: Optional[str] = None

    def _project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    def _rules_path(self) -> Path:
        configured = str(self.config.strategy_rules_path).strip()
        path = Path(configured)
        if path.is_absolute():
            return path
        return self._project_root() / path

    def load(self) -> Optional[dict]:
        """Load strategy rules from JSON file.

        Returns:
            Parsed rules dict if file exists and is valid, None otherwise.
        """
        rules_path = self._rules_path()

        if not rules_path.exists():
            logger.info(f"No strategy rules file: {rules_path}")
            self._rules = None
            return None

        try:
            with open(rules_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Validate minimum required fields
            if "long_rules" not in data:
                self._error = "missing long_rules in strategy_rules.json"
                logger.warning(f"StrategyRulesLoader: {self._error}")
                self._rules = None
                return None

            self._rules = data
            self._loaded_at = datetime.now(timezone.utc)
            self._error = None

            n_long = len(data.get("long_rules", []))
            n_short = len(data.get("short_rules", []))
            meta = data.get("meta", {}) or data.get("diagnostics", {})
            source = meta.get("pipeline", meta.get("mode", "unknown"))

            logger.info(
                f"Loaded strategy rules: {n_long} long / {n_short} short "
                f"(source: {source}) from {rules_path}"
            )
            return data

        except json.JSONDecodeError as e:
            self._error = f"json_error: {e}"
            logger.warning(f"StrategyRulesLoader: invalid JSON in {rules_path}: {e}")
            self._rules = None
            return None
        except Exception as e:
            self._error = f"load_error: {e}"
            logger.warning(f"StrategyRulesLoader: failed to read {rules_path}: {e}")
            self._rules = None
            return None

    @property
    def rules(self) -> Optional[dict]:
        """Currently loaded rules (None if not loaded or invalid)."""
        return self._rules

    def get_status(self) -> dict:
        """Return loader status for metrics/observability."""
        return {
            "loaded": self._rules is not None,
            "loaded_at": self._loaded_at.isoformat() if self._loaded_at else None,
            "rules_count": len(self._rules.get("long_rules", [])) if self._rules else 0,
            "error": self._error,
            "path": str(self._rules_path()),
        }


# Backward compatibility alias
AutoStrategyBuilder = StrategyRulesLoader
