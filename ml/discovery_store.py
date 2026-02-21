# -*- coding: utf-8 -*-
"""
Discovery Store — Archive and rank strategy discovery results.
==============================================================
Persists every discovery cycle result to a JSONL file, enabling
performance tracking and comparison across runs.

Improvements over v1:
  - Schema guard: missing fields use defaults (backward-compatible)
  - Streaming iter_records(): memory-safe for large logs
  - VALID_REGIMES frozenset with breakout support
  - Rich summary() with per-regime stats + 7-day score trend
  - prune(keep_days): removes old undeployed records
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, fields, MISSING
from datetime import datetime, timezone, timedelta
from itertools import chain
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

_DEFAULT_STORE_PATH = Path(__file__).parent.parent / "logs" / "discovery_history.jsonl"

# All known regimes — kept in sync with regime_detector.py
VALID_REGIMES: frozenset[str] = frozenset(
    {"trending", "ranging", "volatile", "breakout"}
)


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
    run_id: Optional[str] = None
    gate_reason: Optional[str] = None
    governance_artifact: Optional[str] = None


# ---------------------------------------------------------------------------
# Schema-safe loader
# ---------------------------------------------------------------------------

def _safe_load_record(data: dict) -> Optional[DiscoveryRecord]:
    """Load DiscoveryRecord with graceful fallback for missing/extra fields.

    Handles schema evolution: old records missing new optional fields
    get their dataclass defaults instead of raising KeyError.
    """
    field_defaults: dict = {
        f.name: (f.default if f.default is not MISSING else None)
        for f in fields(DiscoveryRecord)
    }
    # Merge data on top of defaults (unknown keys are dropped)
    merged = {**field_defaults, **{k: data[k] for k in field_defaults if k in data}}
    try:
        return DiscoveryRecord(**merged)
    except Exception as exc:
        logger.debug(f"Skipping corrupt record: {exc}")
        return None


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class DiscoveryStore:
    """Append-only store for strategy discovery results.

    Records are stored as JSON lines (.jsonl) for efficient append
    and streaming read. Large files are iterated without full RAM load.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else _DEFAULT_STORE_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- Write ---------------------------------------------------------------

    def append(self, record: DiscoveryRecord) -> None:
        """Append a single discovery record."""
        if record.regime not in VALID_REGIMES:
            logger.warning(
                f"Unknown regime '{record.regime}' — expected one of {VALID_REGIMES}"
            )
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"DiscoveryStore write failed: {e}")

    # -- Read (streaming) ----------------------------------------------------

    def iter_records(self) -> Iterator[DiscoveryRecord]:
        """Stream records one at a time — memory-safe for large JSONL files."""
        if not self.path.exists():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        rec = _safe_load_record(data)
                        if rec is not None:
                            yield rec
                    except json.JSONDecodeError as e:
                        logger.debug(f"Skipping invalid JSON line: {e}")
        except Exception as e:
            logger.warning(f"DiscoveryStore read failed: {e}")

    def load_all(self) -> list[DiscoveryRecord]:
        """Load all records into a list (use iter_records for large files)."""
        return list(self.iter_records())

    # -- Query ---------------------------------------------------------------

    def best_for_regime(self, regime: str, top_n: int = 5) -> list[DiscoveryRecord]:
        """Return top N records for a specific regime by composite score."""
        if regime not in VALID_REGIMES:
            raise ValueError(
                f"Unknown regime '{regime}'. Valid regimes: {sorted(VALID_REGIMES)}"
            )
        regime_records = [r for r in self.iter_records() if r.regime == regime]
        regime_records.sort(key=lambda r: r.composite_score, reverse=True)
        return regime_records[:top_n]

    def latest_deployed(self) -> Optional[DiscoveryRecord]:
        """Return last deployed strategy record."""
        deployed = [r for r in self.iter_records() if r.deployed]
        return deployed[-1] if deployed else None

    def recent_records(self, days: int = 7) -> list[DiscoveryRecord]:
        """Return records from the last N days."""
        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=days)
        result: list[DiscoveryRecord] = []
        for r in self.iter_records():
            try:
                ts = datetime.fromisoformat(r.timestamp.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if ts >= cutoff:
                    result.append(r)
            except Exception:
                continue
        return result

    # -- Analytics -----------------------------------------------------------

    def summary(self) -> dict:
        """Return rich summary statistics of all discovery runs."""
        records = self.load_all()
        if not records:
            return {"total_runs": 0}

        deployed = [r for r in records if r.deployed]
        scores = [r.composite_score for r in records]

        # Per-regime breakdown
        by_regime: dict[str, dict] = {}
        for regime in VALID_REGIMES:
            r_records = [r for r in records if r.regime == regime]
            if r_records:
                r_scores = [r.composite_score for r in r_records]
                by_regime[regime] = {
                    "count": len(r_records),
                    "best_score": round(max(r_scores), 4),
                    "avg_score": round(sum(r_scores) / len(r_scores), 4),
                }

        # 7-day score trend (are we improving?)
        recent = self.recent_records(days=7)
        recent_avg = (
            round(sum(r.composite_score for r in recent) / len(recent), 4)
            if recent else None
        )
        overall_avg = round(sum(scores) / len(scores), 4)
        improving = (recent_avg > overall_avg) if recent_avg is not None else None

        return {
            "total_runs": len(records),
            "deployed_count": len(deployed),
            "avg_score": overall_avg,
            "best_score": round(max(scores), 4),
            "worst_score": round(min(scores), 4),
            "latest_run": records[-1].timestamp,
            "regimes_seen": sorted(set(r.regime for r in records)),
            "by_regime": by_regime,
            "recent_7d_avg": recent_avg,
            "improving": improving,
        }

    # -- Maintenance ---------------------------------------------------------

    def prune(self, keep_days: int = 30, keep_deployed: bool = True) -> int:
        """Remove old undeployed records. Returns count of removed records.

        Args:
            keep_days: Keep records newer than this many days.
            keep_deployed: Always keep deployed records regardless of age.
        """
        if not self.path.exists():
            return 0

        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=keep_days)
        kept: list[DiscoveryRecord] = []
        removed = 0

        for rec in self.iter_records():
            try:
                ts = datetime.fromisoformat(rec.timestamp.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                is_old = ts < cutoff
                is_deployed = rec.deployed
            except Exception:
                kept.append(rec)
                continue

            if is_old and not (keep_deployed and is_deployed):
                removed += 1
            else:
                kept.append(rec)

        if removed > 0:
            # Rewrite file with kept records only
            tmp_path = self.path.with_suffix(".jsonl.tmp")
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    for rec in kept:
                        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                tmp_path.replace(self.path)
                logger.info(
                    f"DiscoveryStore pruned {removed} records "
                    f"(kept {len(kept)}, >{keep_days}d old)"
                )
            except Exception as e:
                logger.warning(f"DiscoveryStore prune failed: {e}")
                if tmp_path.exists():
                    tmp_path.unlink()
                return 0

        return removed
