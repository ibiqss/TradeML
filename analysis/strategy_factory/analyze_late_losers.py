# -*- coding: utf-8 -*-
"""Create a causal, trade-by-trade diagnostic for the early-MFE/late-MAE loser tail.

The bucket is deliberately ex-post (MFE/MAE times are only available after the
trade closes).  This tool is for diagnosis and evidence review only; it does
not create a strategy, gate, or runtime configuration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "analysis/reports/trade_exports/early_mfe_late_mae_losers_full_20260828.csv"
PATH = ROOT / "analysis/reports/trade_exports/early_mfe_late_mae_losers_full_20260828__path.csv"


SNAPSHOT_OFFSETS = (0, 3, 6, 12, 18, 24, 36, 48)


def _num(row: pd.Series, key: str) -> float | None:
    value = row.get(key)
    if value is None or pd.isna(value):
        return None
    return float(value)


def _round(value: float | None, digits: int = 1):
    return None if value is None else round(value, digits)


def _first_offset(frame: pd.DataFrame, column: str, predicate) -> int | None:
    values = frame[column]
    for offset, value in zip(frame["bar_offset_from_entry"], values):
        if pd.notna(value) and predicate(float(value)):
            # Human-facing holding age is one-based: offset 0 is bar 1.
            return int(offset) + 1
    return None


def _at(frame: pd.DataFrame, offset: int) -> pd.Series | None:
    hit = frame[frame["bar_offset_from_entry"] == offset]
    return hit.iloc[0] if not hit.empty else None


def _median(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame or frame.empty:
        return None
    value = frame[column].median()
    return None if pd.isna(value) else float(value)


def _diagnosis(summary: pd.Series, frame: pd.DataFrame) -> tuple[str, str]:
    """Return an observation label and a concise causal note.

    All labels are descriptive.  They intentionally avoid implying a live
    decision rule because the bucket itself uses post-exit information.
    """

    bar12 = _at(frame, 11)
    bar18 = _at(frame, 17)
    bar24 = _at(frame, 23)
    entry = _at(frame, 0)
    if bar12 is None:
        bar12 = frame.iloc[min(len(frame) - 1, 11)]
    if bar18 is None:
        bar18 = frame.iloc[min(len(frame) - 1, 17)]
    if bar24 is None:
        bar24 = frame.iloc[min(len(frame) - 1, 23)]
    if entry is None:
        entry = frame.iloc[0]

    r12 = _num(bar12, "close_return_bps_from_entry") or 0.0
    r18 = _num(bar18, "close_return_bps_from_entry") or 0.0
    r24 = _num(bar24, "close_return_bps_from_entry") or 0.0
    signal_flow = _num(summary, "signal_flow_z48") or 0.0
    entry_flow = _num(entry, "bar_flow_z48") or 0.0
    flow12 = _num(bar12, "bar_flow_z48") or 0.0
    oi6 = _num(entry, "bar_oi_pct_6") or 0.0
    late = frame[frame["bar_offset_from_entry"] >= 23]
    max_late_shock = None
    if not late.empty and late["bar_shock_ratio"].notna().any():
        max_late_shock = float(late["bar_shock_ratio"].max())

    if r12 > 0 and r18 < r12 - 100:
        label = "recovery_after_early_peak_then_breakdown"
        note = "12. barda hâlâ pozitifken devam zayıflamış; 18–24. bar civarında aşağı kırılım belirginleşmiş."
    elif r12 <= -200:
        label = "early_failure_then_long_bleed"
        note = "İlk 12 barda yön teyidi kaybolmuş; pozisyon 48 bara kadar zarar büyüterek taşınmış."
    elif r18 < r12 - 100:
        label = "delayed_continuation_failure"
        note = "İlk hareket sınırlı kalmış; 12–18. barlar arasında yeni high yerine aşağı yönlü genişleme başlamış."
    else:
        label = "slow_late_breakdown"
        note = "Erken bölüm kararsız; asıl zarar 24. bardan sonra birikmiş ve MAX_TIME çıkışına kalmış."

    if signal_flow > 0 and flow12 < 0:
        note += " Girişteki pozitif flow 12. bara kadar negatife dönmüş."
    if oi6 > 0.01:
        note += " Girişte OI kısa pencerede artıyordu."
    elif oi6 < -0.01:
        note += " Girişte OI kısa pencerede düşüyordu."
    else:
        note += " Girişte OI kısa pencerede yatay/ılımlıydı."
    if max_late_shock is not None and max_late_shock >= 1.5:
        note += " Geç bölümde yüksek shock oranları görüldü."
    return label, note


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(SUMMARY)
    path = pd.read_csv(PATH)
    path = path[path["bar_offset_from_entry"] >= 0].copy()

    records: list[dict] = []
    for _, trade in summary.sort_values("rank_worst_loss").iterrows():
        frame = path[path["trade_id"] == trade["trade_id"]].sort_values("bar_offset_from_entry").copy()
        entry = _at(frame, 0)
        bar12 = _at(frame, 11)
        bar18 = _at(frame, 17)
        bar24 = _at(frame, 23)
        bar36 = _at(frame, 35)
        exit_bar = _at(frame, int(trade["bars_held"]) - 1)
        if entry is None:
            continue
        label, note = _diagnosis(trade, frame)

        # These are all hindsight descriptors used to locate the first visible
        # deterioration.  They are not runtime rules.
        first_neg = _first_offset(frame, "close_return_bps_from_entry", lambda x: x < 0)
        first_minus200 = _first_offset(frame, "close_return_bps_from_entry", lambda x: x <= -200)
        first_minus400 = _first_offset(frame, "close_return_bps_from_entry", lambda x: x <= -400)
        first_minus700 = _first_offset(frame, "close_return_bps_from_entry", lambda x: x <= -700)
        first_flow_neg = _first_offset(frame, "bar_flow_z48", lambda x: x < 0)
        first_flow_strong_neg = _first_offset(frame, "bar_flow_z48", lambda x: x <= -1)

        rec = {
            "rank_worst_loss": int(trade["rank_worst_loss"]),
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
            "label": label,
            "diagnosis": note,
            "entry_close_return_bps": _round(_num(entry, "close_return_bps_from_entry")),
            "entry_mfe_bps": _round(_num(entry, "intrabar_mfe_bps_from_entry")),
            "entry_mae_bps": _round(_num(entry, "intrabar_mae_bps_from_entry")),
            "first_negative_close_bar": first_neg,
            "first_minus200_close_bar": first_minus200,
            "first_minus400_close_bar": first_minus400,
            "first_minus700_close_bar": first_minus700,
            "first_flow_negative_bar": first_flow_neg,
            "first_flow_strong_negative_bar": first_flow_strong_neg,
            "signal_flow_z48": _round(_num(trade, "signal_flow_z48")),
            "signal_delta_ratio_1h": _round(_num(trade, "signal_delta_ratio_1h"), 4),
            "signal_oi_pct_6": _round(_num(trade, "signal_oi_pct_6"), 4),
            "signal_oi_pct_24": _round(_num(trade, "signal_oi_pct_24"), 4),
            "signal_funding_z48": _round(_num(trade, "signal_funding_z_48"), 3),
            "signal_range_position48": _round(_num(trade, "signal_range_position48"), 3),
            "signal_shock_ratio": _round(_num(trade, "signal_shock_ratio"), 3),
            "entry_flow_z48": _round(_num(entry, "bar_flow_z48")),
            "entry_delta_ratio_1h": _round(_num(entry, "bar_delta_ratio_1h"), 4),
            "entry_oi_pct_6": _round(_num(entry, "bar_oi_pct_6"), 4),
            "entry_oi_pct_24": _round(_num(entry, "bar_oi_pct_24"), 4),
            "entry_funding_z48": _round(_num(entry, "bar_funding_z48"), 3),
            "entry_range_position48": _round(_num(entry, "bar_range_position48"), 3),
            "entry_shock_ratio": _round(_num(entry, "bar_shock_ratio"), 3),
        }
        for prefix, row in (("bar12", bar12), ("bar18", bar18), ("bar24", bar24), ("bar36", bar36), ("exit", exit_bar)):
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
        for age in SNAPSHOT_OFFSETS:
            row = _at(frame, max(0, age - 1))
            if row is not None:
                rec[f"bar{age}_timestamp_utc"] = row["bar_timestamp_utc"]
        records.append(rec)

    return pd.DataFrame(records), path


def render_markdown(report: pd.DataFrame) -> str:
    net = float(report["net_return_bps"].sum())
    gross = float(report["gross_return_bps"].sum())
    lines = [
        "# Early-MFE / Late-MAE Loser Dossiers",
        "",
        "> Ex-post diagnostic only. The bucket uses final MFE/MAE timing and must not be used directly as a live filter.",
        "",
        f"- Trades: **{len(report)}**",
        f"- Net: **{net:,.3f} bps**; gross: **{gross:,.3f} bps**",
        f"- All exits: **MAX_TIME**, 48 bars",
        "- Columns show what was observable at entry and at bar 12/18/24/36; no future values are used in those snapshots.",
        "",
        "## Per-trade analysis",
        "",
        "| # | Coin | Entry UTC | Net | MFE@bar | MAE@bar | First ≤−200 | First ≤−400 | Flow<0 | Bar-12 close | Bar-12 flow | Bar-12 OI6 | Diagnosis |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for _, r in report.iterrows():
        def val(key: str, default: str = "—") -> str:
            value = r.get(key)
            return default if value is None or pd.isna(value) else str(value)

        lines.append(
            "| {rank} | {symbol} | {entry} | {net} | {mfe_time} ({mfe}) | {mae_time} ({mae}) | {m200} | {m400} | {fneg} | {r12} | {flow12} | {oi12} | **{label}** — {diag} |".format(
                rank=val("rank_worst_loss"),
                symbol=val("symbol"),
                entry=val("entry_time"),
                net=val("net_return_bps"),
                mfe_time=val("time_to_mfe_bars"),
                mfe=val("mfe_bps"),
                mae_time=val("time_to_mae_bars"),
                mae=val("mae_bps"),
                m200=val("first_minus200_close_bar"),
                m400=val("first_minus400_close_bar"),
                fneg=val("first_flow_negative_bar"),
                r12=val("bar12_close_return_bps"),
                flow12=val("bar12_flow_z48"),
                oi12=val("bar12_oi_pct_6"),
                label=val("label"),
                diag=val("diagnosis"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The common path is early upside exhaustion followed by delayed downside expansion. OI and flow are included to identify whether the failure is already visible at entry or only appears later; this report does not turn any single feature into a gate.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="analysis/reports/trade_exports")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report, _ = build()
    csv_path = output_dir / "early_mfe_late_mae_losers_trade_analysis_20260828.csv"
    md_path = output_dir / "early_mfe_late_mae_losers_trade_analysis_20260828.md"
    report.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print({
        "trade_count": int(len(report)),
        "net_return_bps": float(report["net_return_bps"].sum()),
        "csv": str(csv_path),
        "markdown": str(md_path),
    })


if __name__ == "__main__":
    main()
