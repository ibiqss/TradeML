# -*- coding: utf-8 -*-
"""Deterministic replay of runtime signal decisions from saved snapshots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.signal_engine import SignalEngine  # noqa: E402
from strategy.active_strategy import active_pointer_path  # noqa: E402


def _load_snapshot(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload.get("rows", [])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()
    return df


def _decision_signal(setup) -> str:
    if setup is None:
        return "NONE"
    return str(setup.signal.value).upper()


def replay_runtime(
    runtime_dir: Path, strategy_path: Path, symbol: str | None = None
) -> dict:
    ledger_path = runtime_dir / "decision_ledger.jsonl"
    if not ledger_path.exists():
        return {
            "events": 0,
            "replayed": 0,
            "divergences": 0,
            "matches": 0,
            "results": [],
        }

    config = BotConfig(
        symbol=symbol or "SOL/USDT",
        strategy_mode="indicator_combo",
        strategy_rules_path=str(strategy_path),
        strategy_require_active=False,
    )
    engine = SignalEngine(config)

    results: list[dict] = []
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            if event.get("event_type") != "signal_decision":
                continue
            snapshot_ref = event.get("replay_snapshot")
            if not snapshot_ref:
                continue
            snapshot_path = runtime_dir / snapshot_ref
            if not snapshot_path.exists():
                continue
            df = _load_snapshot(snapshot_path)
            if df.empty:
                continue
            setup = engine.analyze(df)
            expected = "NONE"
            if isinstance(event.get("setup"), dict):
                expected = str(event["setup"].get("signal", "NONE")).upper()
            actual = _decision_signal(setup)
            results.append(
                {
                    "symbol": event.get("symbol"),
                    "candle_time": event.get("candle_time"),
                    "expected_signal": expected,
                    "replayed_signal": actual,
                    "match": expected == actual,
                    "decision_state": event.get("decision_state"),
                    "snapshot": snapshot_ref,
                }
            )

    matches = sum(1 for r in results if r["match"])
    divergences = len(results) - matches
    return {
        "events": len(results),
        "replayed": len(results),
        "matches": matches,
        "divergences": divergences,
        "match_rate": round(matches / len(results), 4) if results else 0.0,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay runtime signal decisions")
    parser.add_argument(
        "--runtime-dir",
        type=str,
        default=str(ROOT / "logs" / "runtime"),
        help="Runtime directory containing decision_ledger.jsonl",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=str(active_pointer_path(ROOT)),
        help="Strategy pointer/json path",
    )
    parser.add_argument("--symbol", type=str, default=None)
    parser.add_argument("--save", action="store_true", help="Write replay report json")
    args = parser.parse_args()

    runtime_dir = Path(args.runtime_dir)
    report = replay_runtime(runtime_dir, Path(args.strategy), symbol=args.symbol)
    if args.save:
        out = runtime_dir / "replay_report.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
