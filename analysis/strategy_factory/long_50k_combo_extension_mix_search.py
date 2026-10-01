# -*- coding: utf-8 -*-
"""Research-only per-symbol extension mix search on the fixed 55k gate.

The loss-gate entry combination is fixed before this run.  Only a tiny,
predeclared mix of the already researched SOL/ETH/BTC bar-48 extension rules
is enumerated, with events and alternatives built once for exact replay.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_dynamic_horizon_search import _make_events, _stress_alternatives, _summary  # noqa: E402
from analysis.strategy_factory.long_50k_extension_guard_grid import _btc_rules, _eth_rules, _sol_rules  # noqa: E402
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays, _multiscope_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_combo_extension_mix_search_730d_20260829.json"


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    return [row for row in rows if end - pd.Timedelta(days=days) <= pd.Timestamp(row["signal_time"]) <= end]


def _wf(rows: list[dict[str, Any]]) -> list[float]:
    ordered = sorted(rows, key=lambda row: str(row["signal_time"]))
    return [float(_summary(list(chunk))["net_return_bps"]) for chunk in np.array_split(np.asarray(ordered, dtype=object), 6) if len(chunk)]


def _options(factory: Any) -> dict[str, dict[str, Any] | None]:
    output: dict[str, dict[str, Any] | None] = {}
    for name, rule in factory():
        if rule is None:
            output[str(name)] = None
            continue
        value = copy.deepcopy(rule)
        # The guard-grid's fixed h72 comparison is encoded by its name.  Keep
        # that explicit when reusing the rule outside its original runner.
        if str(name).endswith("_h72"):
            value["horizon"] = 72
        output[str(name)] = {"scope": str(value.get("scope")), "horizon": int(value["horizon"]), "conditions": list(value.get("conditions", []))}
    return output


OPTIONS = {"SOL": _options(_sol_rules), "ETH": _options(_eth_rules), "BTC": _options(_btc_rules)}


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(combo_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    arrays = _arrays(frames)
    masks = _choice_masks(frames, source)
    for gate in combo["results"][0].get("gates", []):
        _apply(masks, arrays, gate)
    base, alternatives, contexts = _make_events(frames, masks)
    stress_alt = _stress_alternatives(frames, base)
    stress_base = [stress_alt[(str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS)] for row in base if (str(row["symbol"]), int(row["signal_index"]), HORIZON_BARS) in stress_alt]
    base.sort(key=lambda row: str(row["signal_time"]))
    stress_base.sort(key=lambda row: str(row["signal_time"]))
    end = max(pd.Timestamp(row["signal_time"]) for row in base)
    results: list[dict[str, Any]] = []
    for sol_name, eth_name, btc_name in itertools.product(OPTIONS["SOL"], OPTIONS["ETH"], OPTIONS["BTC"]):
        ext = {"SOL": OPTIONS["SOL"][sol_name], "ETH": OPTIONS["ETH"][eth_name], "BTC": OPTIONS["BTC"][btc_name]}
        rows = _multiscope_rows(base, alternatives, contexts, ext)
        stress = _multiscope_rows(stress_base, stress_alt, contexts, ext)
        rows.sort(key=lambda row: str(row["signal_time"]))
        stress.sort(key=lambda row: str(row["signal_time"]))
        recent = _period(rows, end, 120)
        hold = _period(rows, end, 219)
        wf = _wf(recent)
        results.append({"name": f"SOL_{sol_name}__ETH_{eth_name}__BTC_{btc_name}", "extensions": ext, "full": _summary(rows), "recent_120d": _summary(recent), "holdout_219d": _summary(hold), "stress": _summary(stress), "recent_wf": {"window_nets": wf, "positive_windows": int(sum(v > 0 for v in wf)), "windows": len(wf)}})
    results.sort(key=lambda item: (float(item["full"]["net_return_bps"]), float(item["recent_120d"]["net_return_bps"])), reverse=True)
    report = {"schema_version": "long_50k_combo_extension_mix_search_v1", "report": "LONG_50K_COMBO_EXTENSION_MIX_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "combo_hash": combo.get("report_hash")}, "contract": {"entry_gates": "fixed top-1 55k loss-gate combo", "event_replay": "single exact event/alternative build", "extension_menu": "predeclared per-symbol rules", "selection": "full/recent display only; no promotion"}, "results": results, "interpretation": "This is a composition screen. Any high value is exploratory until independent controls, WF and unseen data are re-run."}
    report["report_hash"] = canonical_hash({"source": report["source"], "contract": report["contract"], "results": results})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    for item in report["results"][:20]:
        print(item["name"], "full", round(item["full"]["net_return_bps"], 1), "recent", round(item["recent_120d"]["net_return_bps"], 1), "hold", round(item["holdout_219d"]["net_return_bps"], 1), "stress", round(item["stress"]["net_return_bps"], 1), "wf", f"{item['recent_wf']['positive_windows']}/{item['recent_wf']['windows']}")
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
