# -*- coding: utf-8 -*-
"""
Discovery Store — Archive and rank strategy discovery results.
==============================================================
Persists every discovery cycle result to a JSONL file, enabling
performance tracking and comparison across runs.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DEFAULT_STORE_PATH = Path(__file__).parent.parent / "logs" / "discovery_history.jsonl"


@dataclass(frozen=True)
class DiscoveryRecord:
    """One discovery cycle result."""

    timestamp: str
    candidate_name: str
    target_config: str
    regime: str
    sharpe: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    total_trades: int
    composite_score: float
    rules_count: int
    deployed: bool


class DiscoveryStore:
    """Append-only store for strategy discovery results.

    Records are stored as JSON lines (.jsonl) for efficient append
    and streaming read.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else _DEFAULT_STORE_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: DiscoveryRecord) -> None:
        """Append a single discovery record."""
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"DiscoveryStore write failed: {e}")

    def load_all(self) -> list[DiscoveryRecord]:
        """Load all records from disk."""
        if not self.path.exists():
            return []

        records: list[DiscoveryRecord] = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    records.append(DiscoveryRecord(**data))
        except Exception as e:
            logger.warning(f"DiscoveryStore read failed: {e}")

        return records

    def best_for_regime(self, regime: str, top_n: int = 5) -> list[DiscoveryRecord]:
        """Return top N records for a specific regime by composite score."""
        all_records = self.load_all()
        regime_records = [r for r in all_records if r.regime == regime]
        regime_records.sort(key=lambda r: r.composite_score, reverse=True)
        return regime_records[:top_n]

    def latest_deployed(self) -> Optional[DiscoveryRecord]:
        """Return last deployed strategy record."""
        all_records = self.load_all()
        deployed = [r for r in all_records if r.deployed]
        if not deployed:
            return None
        return deployed[-1]

    def summary(self) -> dict:
        """Return summary statistics of all discovery runs."""
        records = self.load_all()
        if not records:
            return {"total_runs": 0}

        deployed = [r for r in records if r.deployed]
        scores = [r.composite_score for r in records]

        return {
            "total_runs": len(records),
            "deployed_count": len(deployed),
            "avg_score": round(sum(scores) / len(scores), 4),
            "best_score": round(max(scores), 4),
            "worst_score": round(min(scores), 4),
            "latest_run": records[-1].timestamp,
            "regimes_seen": list(set(r.regime for r in records)),
        }
