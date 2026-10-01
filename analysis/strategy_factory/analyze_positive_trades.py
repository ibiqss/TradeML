# -*- coding: utf-8 -*-
"""Create the same trade/path dossier for every positive canonical trade."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context.csv"
PATH = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context_path.csv"


def _num(row: pd.Series, key: str) -> float | None:
    value = row.get(key)
    if value is None or pd.isna(value):
        return None
    return float(value)


def _round(value: float | None, digits: int = 1):
    return None if value is None else round(value, digits)


def _at(frame: pd.DataFrame, offset: int) -> pd.Series | None:
    hit = frame[frame["bar_offset_from_entry"] == offset]
    return hit.iloc[0] if not hit.empty else None


def _first_offset(frame: pd.DataFrame, column: str, predicate) -> int | None:
    for offset, value in zip(frame["bar_offset_from_entry"], frame[column]):
        if pd.notna(value) and predicate(float(value)):
            # Human-facing holding age is one-based: offset 0 is bar 1.
            return int(offset) + 1
    return None


def _classify(trade: pd.Series) -> tuple[str, str]:
    mfe_t = int(trade["time_to_mfe_bars"])
    mae_t = int(trade["time_to_mae_bars"])
    if mfe_t > 12 and mae_t <= 12:
        return (
            "early_downside_late_strength",
            "Erken MAE sonrası toparlanıp geç MFE üretmiş; bu winner yolu erken çıkışta kolayca kesilebilir.",
        )
    if mfe_t > 12 and mae_t >= 24:
        return (
            "late_recovery_winner",
            "Hem MAE hem MFE geç oluşmuş; pozisyon uzun süre belirsizlik taşısa da sonunda güçlenmiş.",
        )
    if mfe_t <= 12 and mae_t <= 12:
        return (
            "early_continuation_winner",
            "İlk 12 barda hem zarar hem MFE görülmüş ve erken güç devam etmiş.",
        )
    return (
        "mixed_winner_path",
        "MFE/MAE zamanlaması ara bölgede; kazanç tek bir erken/geç patikaya indirgenemiyor.",
    )


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(SUMMARY)
    winners = summary[summary["net_return_bps"] > 0].copy()
    winners = winners.sort_values(["net_return_bps", "symbol", "signal_time"], ascending=[False, True, True]).reset_index(drop=True)
    winners.insert(0, "rank_winner", range(1, len(winners) + 1))

    path = pd.read_csv(PATH)
    path = path[path["bar_offset_from_entry"] >= 0]
    winner_ids = set(winners["trade_id"])
    positive_path = path[path["trade_id"].isin(winner_ids)].copy()
    positive_path = positive_path.merge(winners[["trade_id", "rank_winner"]], on="trade_id", how="left")
    positive_path = positive_path.sort_values(["rank_winner", "bar_offset_from_entry"])
    rows: list[dict] = []
    for _, trade in winners.iterrows():
        frame = path[path["trade_id"] == trade["trade_id"]].sort_values("bar_offset_from_entry")
        if frame.empty:
            continue
        entry = _at(frame, 0)
        b6 = _at(frame, 5)
        b12 = _at(frame, 11)
        b18 = _at(frame, 17)
        b24 = _at(frame, 23)
        b36 = _at(frame, 35)
        exit_bar = _at(frame, int(trade["bars_held"]) - 1)
        if entry is None:
            continue
        label, note = _classify(trade)
        flow12 = _num(b12, "bar_flow_z48") if b12 is not None else None
        signal_flow = _num(trade, "signal_flow_z48")
        if signal_flow is not None and flow12 is not None and signal_flow > 0 and flow12 < 0:
            note += " 12. barda flow negatife dönmüş olsa da trade sonunda winner olmuş; bu tek başına kesme filtresi olamaz."
        if _num(entry, "bar_flow_z48") is not None and flow12 is not None and _num(entry, "bar_flow_z48") < 0 < flow12:
            note += " Girişteki flow sonradan toparlanmış."

        rec = {
            "rank_winner": int(trade["rank_winner"]),
            "trade_id": trade["trade_id"],
            "symbol": trade["symbol"],
            "side": trade["side"],
            "signal_time": trade["signal_time"],
            "entry_time": trade["entry_time"],
            "exit_time": trade["exit_time"],
            "net_return_bps": _round(_num(trade, "net_return_bps"), 3),
            "gross_return_bps": _round(_num(trade, "gross_return_bps"), 3),
            "exit_reason": trade["exit_reason"],
            "bars_held": int(trade["bars_held"]),
            "mfe_bps": _round(_num(trade, "mfe_bps"), 3),
            "mae_bps": _round(_num(trade, "mae_bps"), 3),
            "time_to_mfe_bars": int(trade["time_to_mfe_bars"]),
            "time_to_mae_bars": int(trade["time_to_mae_bars"]),
            "winner_path": label,
            "diagnosis": note,
            "signal_flow_z48": _round(_num(trade, "signal_flow_z48"), 2),
            "signal_delta_ratio_1h": _round(_num(trade, "signal_delta_ratio_1h"), 4),
            "signal_oi_pct_6": _round(_num(trade, "signal_oi_pct_6"), 4),
            "signal_oi_pct_24": _round(_num(trade, "signal_oi_pct_24"), 4),
            "signal_funding_z48": _round(_num(trade, "signal_funding_z_48"), 3),
            "signal_range_position48": _round(_num(trade, "signal_range_position48"), 3),
            "signal_shock_ratio": _round(_num(trade, "signal_shock_ratio"), 3),
            "entry_close_return_bps": _round(_num(entry, "close_return_bps_from_entry")),
            "entry_mfe_bps": _round(_num(entry, "intrabar_mfe_bps_from_entry")),
            "entry_mae_bps": _round(_num(entry, "intrabar_mae_bps_from_entry")),
            "entry_flow_z48": _round(_num(entry, "bar_flow_z48"), 2),
            "entry_delta_ratio_1h": _round(_num(entry, "bar_delta_ratio_1h"), 4),
            "entry_oi_pct_6": _round(_num(entry, "bar_oi_pct_6"), 4),
            "entry_oi_pct_24": _round(_num(entry, "bar_oi_pct_24"), 4),
            "entry_funding_z48": _round(_num(entry, "bar_funding_z_48"), 3),
            "entry_range_position48": _round(_num(entry, "bar_range_position48"), 3),
            "entry_shock_ratio": _round(_num(entry, "bar_shock_ratio"), 3),
            "first_flow_negative_bar": _first_offset(frame, "bar_flow_z48", lambda x: x < 0),
            "first_flow_positive_after_entry_bar": _first_offset(frame, "bar_flow_z48", lambda x: x > 0),
            "first_close_positive_bar": _first_offset(frame, "close_return_bps_from_entry", lambda x: x > 0),
        }
        for prefix, row in (("bar6", b6), ("bar12", b12), ("bar18", b18), ("bar24", b24), ("bar36", b36), ("exit", exit_bar)):
            if row is None:
                continue
            for source, target, digits in (
                ("bar_offset_from_entry", "offset", 0),
                ("close_return_bps_from_entry", "close_return_bps", 1),
                ("running_mfe_bps", "running_mfe_bps", 1),
                ("running_mae_bps", "running_mae_bps", 1),
                ("bar_flow_z48", "flow_z48", 2),
                ("bar_delta_ratio_1h", "delta_ratio_1h", 3),
                ("bar_oi_pct_6", "oi_pct_6", 4),
                ("bar_funding_z_48", "funding_z48", 2),
                ("bar_range_position48", "range_position48", 3),
                ("bar_shock_ratio", "shock_ratio", 2),
            ):
                rec[f"{prefix}_{target}"] = _round(_num(row, source), digits)
        rows.append(rec)
    return pd.DataFrame(rows), positive_path


def render_markdown(report: pd.DataFrame) -> str:
    lines = [
        "# Positive Trade Dossiers",
        "",
        "> Canonical positive trades only. Every path field is descriptive; no post-exit value is proposed as a live gate.",
        "",
        f"- Trades: **{len(report)}**",
        f"- Net: **{report['net_return_bps'].sum():,.3f} bps**; gross: **{report['gross_return_bps'].sum():,.3f} bps**",
        "- All exits in this ledger are MAX_TIME/48 bars; therefore the table shows whether the winner needed late continuation.",
        "",
        "## Per-trade analysis",
        "",
        "| # | Coin | Entry UTC | Net | MFE@bar | MAE@bar | First flow<0 | Bar-12 close | Bar-12 flow | Bar-12 OI6 | Winner path | Analysis |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|:---|",
    ]
    for _, r in report.iterrows():
        def val(key: str, default: str = "—") -> str:
            value = r.get(key)
            return default if value is None or pd.isna(value) else str(value)

        lines.append(
            "| {rank} | {symbol} | {entry} | {net} | {mfe_t} ({mfe}) | {mae_t} ({mae}) | {fneg} | {r12} | {flow12} | {oi12} | **{path}** | {diag} |".format(
                rank=val("rank_winner"),
                symbol=val("symbol"),
                entry=val("entry_time"),
                net=val("net_return_bps"),
                mfe_t=val("time_to_mfe_bars"),
                mfe=val("mfe_bps"),
                mae_t=val("time_to_mae_bars"),
                mae=val("mae_bps"),
                fneg=val("first_flow_negative_bar"),
                r12=val("bar12_close_return_bps"),
                flow12=val("bar12_flow_z48"),
                oi12=val("bar12_oi_pct_6"),
                path=val("winner_path"),
                diag=val("diagnosis"),
            )
        )
    lines.extend(["", "## Interpretation", "", "The key comparison is not simply positive versus negative PnL: it is the order of MAE and MFE, and whether flow/OI changes before the late continuation. A positive trade that temporarily resembles a loser is explicitly marked so it is not removed by a binary filter.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="analysis/reports/trade_exports")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    report, positive_path = build()
    csv_path = output_dir / "positive_trades_trade_analysis_20260828.csv"
    md_path = output_dir / "positive_trades_trade_analysis_20260828.md"
    path_path = output_dir / "positive_trades_full_path_20260828.csv"
    report.to_csv(csv_path, index=False, encoding="utf-8-sig")
    positive_path.to_csv(path_path, index=False, encoding="utf-8-sig")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print({"trade_count": int(len(report)), "net_return_bps": float(report["net_return_bps"].sum()), "csv": str(csv_path), "path": str(path_path), "markdown": str(md_path)})


if __name__ == "__main__":
    main()
