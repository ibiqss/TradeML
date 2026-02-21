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
        self._source_path: Optional[Path] = None
        self._strategy_type: Optional[str] = None

    def _project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    def _rules_path(self) -> Path:
        configured = str(self.config.strategy_rules_path).strip()
        path = Path(configured)
        if path.is_absolute():
            return path
        return self._project_root() / path

    def _candidate_paths(self) -> list[Path]:
        """Return preferred strategy file lookup order.

        Order favors active strategy if present.
        """
        configured = self._rules_path()
        active = configured.with_name("strategy_active.json")
        candidate = configured.with_name("strategy_candidate.json")
        legacy = configured.with_name("strategy_rules.json")

        if bool(getattr(self.config, "strategy_require_active", False)):
            if configured.name == "strategy_active.json":
                order = [configured]
            else:
                order = [active]
        elif configured.name == "strategy_active.json":
            order = [configured, legacy, candidate]
        elif configured.name == "strategy_candidate.json":
            order = [active, configured, legacy]
        else:
            order = [active, configured, legacy, candidate]

        # De-duplicate while preserving order
        seen: set[str] = set()
        unique: list[Path] = []
        for p in order:
            key = str(p.resolve()) if p.exists() else str(p)
            if key in seen:
                continue
            seen.add(key)
            unique.append(p)
        return unique

    @staticmethod
    def _detect_strategy_type(data: dict) -> Optional[str]:
        strategy_type = str(data.get("strategy_type", "")).strip().lower()
        if strategy_type == "indicator_combo" and isinstance(data.get("combo"), dict):
            return "indicator_combo"
        if strategy_type in {"ml_rules", "rules"} and isinstance(
            data.get("long_rules"), list
        ):
            return "ml_rules"
        if isinstance(data.get("long_rules"), list) and isinstance(
            data.get("short_rules"), list
        ):
            return "ml_rules"
        return None

    def load(self) -> Optional[dict]:
        """Load strategy rules from JSON file.

        Returns:
            Parsed rules dict if file exists and is valid, None otherwise.
        """
        for rules_path in self._candidate_paths():
            if not rules_path.exists():
                continue
            try:
                with open(rules_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                detected = self._detect_strategy_type(data)
                if detected is None:
                    logger.warning(
                        f"StrategyRulesLoader: unsupported schema in {rules_path.name}"
                    )
                    continue

                self._rules = data
                self._loaded_at = datetime.now(timezone.utc)
                self._error = None
                self._source_path = rules_path
                self._strategy_type = detected

                meta = data.get("meta", {}) or data.get("diagnostics", {})
                source = meta.get("pipeline", meta.get("mode", "unknown"))
                if detected == "indicator_combo":
                    combo = data.get("combo", {})
                    combo_label = (
                        f"{combo.get('trend', '?')}+{combo.get('momentum', '?')}+"
                        f"{combo.get('volatility', '?')}"
                    )
                    logger.info(
                        f"Loaded strategy ({detected}): {combo_label} "
                        f"(source: {source}) from {rules_path}"
                    )
                else:
                    n_long = len(data.get("long_rules", []))
                    n_short = len(data.get("short_rules", []))
                    logger.info(
                        f"Loaded strategy ({detected}): {n_long} long / {n_short} short "
                        f"(source: {source}) from {rules_path}"
                    )

                return data

            except json.JSONDecodeError as e:
                self._error = f"json_error: {e}"
                logger.warning(
                    f"StrategyRulesLoader: invalid JSON in {rules_path}: {e}"
                )
            except Exception as e:
                self._error = f"load_error: {e}"
                logger.warning(f"StrategyRulesLoader: failed to read {rules_path}: {e}")

        self._rules = None
        self._source_path = None
        if self._error is None:
            self._error = "no_valid_strategy_file"
            logger.info("No valid strategy rules file found")
        return None

    @property
    def rules(self) -> Optional[dict]:
        """Currently loaded rules (None if not loaded or invalid)."""
        return self._rules

    def get_status(self) -> dict:
        """Return loader status for metrics/observability."""
        promotion_gate = self._rules.get("promotion_gate", {}) if self._rules else {}
        gate_holdout = (
            promotion_gate.get("holdout", {})
            if isinstance(promotion_gate, dict)
            else {}
        )
        return {
            "loaded": self._rules is not None,
            "loaded_at": self._loaded_at.isoformat() if self._loaded_at else None,
            "strategy_type": self._strategy_type,
            "rules_count": (
                len(self._rules.get("long_rules", []))
                if self._rules and self._strategy_type == "ml_rules"
                else (
                    1 if self._rules and self._strategy_type == "indicator_combo" else 0
                )
            ),
            "error": self._error,
            "path": str(self._source_path or self._rules_path()),
            "active_required": bool(
                getattr(self.config, "strategy_require_active", False)
            ),
            "gate_promoted": bool(promotion_gate.get("promote", False))
            if isinstance(promotion_gate, dict)
            else None,
            "gate_reason": promotion_gate.get("reason")
            if isinstance(promotion_gate, dict)
            else None,
            "holdout_regime": gate_holdout.get("regime")
            if isinstance(gate_holdout, dict)
            else None,
        }


# Backward compatibility alias
AutoStrategyBuilder = StrategyRulesLoader
