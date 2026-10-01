"""Print recent loss-path diagnostics for the frozen stability-ranker H96 rows."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd


def main() -> None:
    report = json.loads(Path("analysis/reports/short_70k_stability_ranker_1h_730d_20260901.json").read_text(encoding="utf-8"))
    for result in report.get("canonical_validation", []):
        meta = result.get("mechanism_research", {})
        if int(meta.get("horizon_bars", 0)) != 96:
            continue
        trades = result.get("trades", [])
        if not trades:
            continue
        end = max(pd.Timestamp(row["signal_time"]) for row in trades)
        start = end - pd.Timedelta(days=120)
        rows = [row for row in trades if start <= pd.Timestamp(row["signal_time"]) <= end]
        print(f"\\n{meta.get('regime')} recent={len(rows)} net={sum(float(r.get('net_return_bps', 0.0)) for r in rows):.1f}")
        for row in rows:
            print(row.get("symbol"), row.get("signal_time"), f"net={float(row.get('net_return_bps', 0.0)):.1f}", f"mfe={float(row.get('mfe_bps', 0.0)):.1f}", f"mae={float(row.get('mae_bps', 0.0)):.1f}", "tmfe=", row.get("time_to_mfe_bars"), "tmae=", row.get("time_to_mae_bars"), "stale=", row.get("bars_since_high_at_exit"))


if __name__ == "__main__":
    main()
