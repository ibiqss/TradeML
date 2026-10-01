"""Small diagnostic grid: how much each catastrophe-stop level sacrifices."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import _build_events
from analysis.strategy_factory.long_50k_rolling_loss_window_search import EXTENSION_MIX, WindowSpec, apply_window
from analysis.strategy_factory.long_69k_risk_sized_compound_v18 import _net_at_parent_stop
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS

frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
raw, _ = _build_events(ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json", EXTENSION_MIX)
spec = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
raw_net = {(str(row["symbol"]), int(row["signal_index"])): float(row["net_return_bps"]) for row in raw}
for stop in (0.06, 0.08, 0.10, 0.12):
    rows = []
    for source in raw:
        result = _net_at_parent_stop(frames[str(source["symbol"])], source, stop)
        row = dict(source)
        row.update(exit_index=result["exit_index"], exit_time=result["exit_time"], exit_price=result["exit_price"], net_return_bps=result["net_return_bps"], parent_stopped=result["stopped"])
        rows.append(row)
    accepted, _ = apply_window(rows, spec)
    sacrificed_winners = sum(1 for row in accepted if row["parent_stopped"] and float(row["net_return_bps"]) < 0.0 and raw_net[(str(row["symbol"]), int(row["signal_index"]))] > 0.0)
    print({"stop_pct": stop * 100.0, "net_bps": sum(float(row["net_return_bps"]) for row in accepted), "stopped": sum(bool(row["parent_stopped"]) for row in accepted), "accepted": len(accepted), "sacrificed_winners": sacrificed_winners})
