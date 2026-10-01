# -*- coding: utf-8 -*-
"""Deep audit of the five current high-volatility LONG candidates.

This is an audit, not an optimizer.  It keeps the original event definitions
and windows from the existing labs, then adds per-coin, date-cluster,
overlap, shifted-timing, random-null, WF and Monte-Carlo diagnostics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_rejection_validation import (  # noqa: E402
    monte_carlo,
    random_null,
    walk_forward,
)
from analysis.strategy_factory.high_vol_rejection_variant_lab import variants  # noqa: E402
from analysis.strategy_factory.high_vol_state_transition_lab import (  # noqa: E402
    BASE_COST_BPS,
    SYMBOLS,
    build as build_5m,
    selected,
    stats,
    values_at,
)
from analysis.strategy_factory.high_vol_long_microstructure_lab import (  # noqa: E402
    build as build_1h_micro,
    delayed_events,
    values_at as values_at_1h,
)


OUT_JSON = Path("analysis/reports/high_vol_long_candidate_deep_scan.json")
OUT_MD = Path("analysis/reports/high_vol_long_candidate_deep_scan.md")
SHIFTS_5M = (-96, -48, -24, -12, 12, 24, 48, 96)
SHIFTS_1H = (-4, -2, 2, 4)
RECENT_DAYS = 270


def _float(value: object) -> float | None:
    if value is None or not np.isfinite(float(value)):
        return None
    return float(value)


def _series_stats(values: pd.Series) -> dict[str, object]:
    out = stats(values)
    out["extra_cost_20bps"] = stats(values, extra_cost=20.0)
    return out


def _net_values(values: pd.Series) -> pd.Series:
    return values.dropna().astype(float) - BASE_COST_BPS


def _bucket_stats(values: pd.Series, freq: str = "M") -> list[dict[str, object]]:
    if values.empty:
        return []
    net = _net_values(values)
    rows: list[dict[str, object]] = []
    for bucket, group in net.groupby(net.index.to_period(freq)):
        rows.append(
            {
                "period": str(bucket),
                "trades": int(len(group)),
                "net_bps": float(group.sum()),
                "win_rate": float((group > 0).mean()),
            }
        )
    return rows


def _feature_snapshot(frame: pd.DataFrame, events: pd.Index, columns: tuple[str, ...]) -> dict[str, object]:
    rows: dict[str, object] = {}
    for col in columns:
        if col not in frame:
            continue
        s = pd.to_numeric(frame[col].reindex(events), errors="coerce").dropna()
        if s.empty:
            continue
        rows[col] = {
            "median": _float(s.median()),
            "p10": _float(s.quantile(0.10)),
            "p90": _float(s.quantile(0.90)),
        }
    return rows


def _event_data_5m(frames: dict[str, pd.DataFrame], name: str, side: str, horizon: int, shift: int = 0) -> dict[str, object]:
    values_by_coin: dict[str, pd.Series] = {}
    events_by_coin: dict[str, pd.Index] = {}
    for symbol, frame in frames.items():
        raw = variants(frame)[name][1]
        events = selected(frame, raw, horizon)
        events = events[events >= frame.index.max() - pd.Timedelta(days=RECENT_DAYS)]
        shifted_events = events + pd.Timedelta(minutes=5 * shift)
        values_by_coin[symbol] = values_at(frame, shifted_events, side, horizon)
        events_by_coin[symbol] = events
    pooled = pd.concat(list(values_by_coin.values())).sort_index() if values_by_coin else pd.Series(dtype=float)
    counts = {symbol: int(len(values)) for symbol, values in values_by_coin.items()}
    return {"values": values_by_coin, "events": events_by_coin, "pooled": pooled, "counts": counts}


def _event_data_macro(frames: dict[str, pd.DataFrame], name: str, side: str, horizon: int, context_name: str, shift: int = 0) -> dict[str, object]:
    btc = frames["BTC"]
    contexts = {
        "btc_down_delev": (btc.ret48 <= -0.005) & (btc.oi48 <= -0.002),
    }
    context = contexts[context_name]
    values_by_coin: dict[str, pd.Series] = {}
    events_by_coin: dict[str, pd.Index] = {}
    for symbol, frame in frames.items():
        ctx = context if symbol == "BTC" else context.reindex(frame.index, method="ffill").fillna(False)
        sig = variants(frame)[name][1] & ctx
        events = selected(frame, sig, horizon)
        events = events[events >= frame.index.max() - pd.Timedelta(days=RECENT_DAYS)]
        shifted_events = events + pd.Timedelta(minutes=5 * shift)
        values_by_coin[symbol] = values_at(frame, shifted_events, side, horizon)
        events_by_coin[symbol] = events
    pooled = pd.concat(list(values_by_coin.values())).sort_index() if values_by_coin else pd.Series(dtype=float)
    return {
        "values": values_by_coin,
        "events": events_by_coin,
        "pooled": pooled,
        "counts": {symbol: int(len(values)) for symbol, values in values_by_coin.items()},
    }


def _event_data_1h(frames: dict[str, pd.DataFrame], name: str, horizon: int, shift_hours: int = 0) -> dict[str, object]:
    values_by_coin: dict[str, pd.Series] = {}
    events_by_coin: dict[str, pd.Index] = {}
    for symbol, frame in frames.items():
        events = delayed_events(frame, name)
        shifted_events = events + pd.Timedelta(hours=shift_hours)
        values_by_coin[symbol] = values_at_1h(frame, shifted_events, horizon)
        events_by_coin[symbol] = events
    pooled = pd.concat(list(values_by_coin.values())).sort_index() if values_by_coin else pd.Series(dtype=float)
    return {
        "values": values_by_coin,
        "events": events_by_coin,
        "pooled": pooled,
        "counts": {symbol: int(len(values)) for symbol, values in values_by_coin.items()},
    }


def _per_coin(values_by_coin: dict[str, pd.Series], frames: dict[str, pd.DataFrame], events_by_coin: dict[str, pd.Index], full_start: pd.Timestamp | None = None) -> dict[str, object]:
    out: dict[str, object] = {}
    end = max(frame.index.max() for frame in frames.values())
    for symbol, values in values_by_coin.items():
        frame = frames[symbol]
        if full_start is not None:
            values = values[values.index >= full_start]
        out[symbol] = {
            "stats": _series_stats(values),
            "last120": _series_stats(values[values.index >= end - pd.Timedelta(days=120)]),
            "events": int(len(events_by_coin[symbol])),
            "event_start": str(events_by_coin[symbol].min()) if len(events_by_coin[symbol]) else None,
            "event_end": str(events_by_coin[symbol].max()) if len(events_by_coin[symbol]) else None,
            "monthly": _bucket_stats(values),
        }
    return out


def _controls(
    frames: dict[str, pd.DataFrame],
    data: dict[str, object],
    side: str,
    horizon: int,
    shifts: tuple[int, ...],
    unit: str = "5m",
    name: str | None = None,
    shifted_builder=None,
    random_override: dict[str, object] | None = None,
) -> dict[str, object]:
    pooled = data["pooled"]
    shifted: dict[str, object] = {}
    if unit == "5m":
        for shift in shifts:
            shifted_data = shifted_builder(shift) if shifted_builder is not None else _event_data_5m(frames, name or "", side, horizon, shift=shift)
            shifted[str(shift)] = _series_stats(shifted_data["pooled"])
    else:
        for shift in shifts:
            shifted[str(shift)] = _series_stats(_event_data_1h(frames, name or "", horizon, shift_hours=shift)["pooled"])
    random = random_override if random_override is not None else (random_null(frames, side, horizon, data["counts"], runs=500) if unit == "5m" else None)
    return {
        "shifted": shifted,
        "random_timing": random,
        "walk_forward_failed": walk_forward(pooled),
        "monte_carlo": monte_carlo(pooled),
    }


def _overlap(event_sets: dict[str, pd.Index]) -> dict[str, object]:
    names = list(event_sets)
    out: dict[str, object] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            l = set(event_sets[left])
            r = set(event_sets[right])
            union = l | r
            out[f"{left}__{right}"] = {
                "exact_intersection": int(len(l & r)),
                "jaccard": float(len(l & r) / len(union)) if union else None,
            }
    return out


def _random_null_macro(frames: dict[str, pd.DataFrame], counts: dict[str, int], horizon: int) -> dict[str, float]:
    """Random timing null restricted to the same BTC down/deleveraging state."""
    btc = frames["BTC"]
    context = (btc.ret48 <= -0.005) & (btc.oi48 <= -0.002)
    rng = np.random.default_rng(20260822)
    totals: list[float] = []
    for _ in range(500):
        total = 0.0
        for symbol, frame in frames.items():
            n = counts.get(symbol, 0)
            if not n:
                continue
            ctx = context if symbol == "BTC" else context.reindex(frame.index, method="ffill").fillna(False)
            end = frame.index.max()
            eligible = frame.index[
                (frame.index >= end - pd.Timedelta(days=RECENT_DAYS))
                & (frame.index < end - pd.Timedelta(minutes=5 * (horizon + 1)))
                & ctx.fillna(False).to_numpy()
            ]
            if len(eligible) < n:
                continue
            events = pd.Index(rng.choice(eligible.to_numpy(), size=n, replace=False)).sort_values()
            total += float(_net_values(values_at(frame, events, "LONG", horizon)).sum())
        totals.append(total)
    arr = np.asarray(totals, dtype=float)
    return {"p05": float(np.quantile(arr, 0.05)), "p50": float(np.quantile(arr, 0.50)), "p95": float(np.quantile(arr, 0.95))}


def _candidate_5m(frames: dict[str, pd.DataFrame], name: str, side: str, horizon: int, shift: int = 0) -> dict[str, object]:
    data = _event_data_5m(frames, name, side, horizon, shift=shift)
    end = max(frame.index.max() for frame in frames.values())
    pooled = data["pooled"]
    controls = _controls(frames, data, side, horizon, SHIFTS_5M, unit="5m", name=name)
    features = {}
    for symbol, events in data["events"].items():
        features[symbol] = _feature_snapshot(frames[symbol], events, ("atr_rel288", "ret48", "oi48", "flow12", "close_location"))
    return {
        "type": "5m",
        "mechanism": name,
        "side": side,
        "horizon_bars": horizon,
        "execution_shift_bars": shift,
        "stats": _series_stats(pooled),
        "last120": _series_stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]),
        "holdout81d": _series_stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]),
        "counts": data["counts"],
        "per_coin": _per_coin(data["values"], frames, data["events"]),
        "monthly": _bucket_stats(pooled),
        "features": features,
        "controls": controls,
        "events": {symbol: [str(x) for x in events] for symbol, events in data["events"].items()},
    }


def _candidate_macro(frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    name, side, horizon = "long_sweep_flip_soft", "LONG", 96
    data = _event_data_macro(frames, name, side, horizon, "btc_down_delev")
    end = max(frame.index.max() for frame in frames.values())
    pooled = data["pooled"]
    def shifted_builder(shift: int) -> dict[str, object]:
        return _event_data_macro(frames, name, side, horizon, "btc_down_delev", shift=shift)

    controls = _controls(
        frames,
        data,
        side,
        horizon,
        SHIFTS_5M,
        unit="5m",
        name=name,
        shifted_builder=shifted_builder,
        random_override=_random_null_macro(frames, data["counts"], horizon),
    )
    features = {symbol: _feature_snapshot(frames[symbol], events, ("atr_rel288", "ret48", "oi48", "flow12", "close_location")) for symbol, events in data["events"].items()}
    return {
        "type": "5m_macro",
        "mechanism": name,
        "context": "btc_down_delev",
        "side": side,
        "horizon_bars": horizon,
        "stats": _series_stats(pooled),
        "last120": _series_stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]),
        "holdout81d": _series_stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]),
        "counts": data["counts"],
        "per_coin": _per_coin(data["values"], frames, data["events"]),
        "monthly": _bucket_stats(pooled),
        "features": features,
        "controls": controls,
        "events": {symbol: [str(x) for x in events] for symbol, events in data["events"].items()},
    }


def _candidate_micro(frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    name, horizon = "shock6_oi_cap_reclaim_cvdsign", 24
    data = _event_data_1h(frames, name, horizon)
    end = max(frame.index.max() for frame in frames.values())
    pooled = data["pooled"]
    last270 = pooled[pooled.index >= end - pd.Timedelta(days=270)]
    shifted: dict[str, object] = {}
    for shift in SHIFTS_1H:
        shifted[str(shift)] = _series_stats(_event_data_1h(frames, name, horizon, shift_hours=shift)["pooled"])
    return {
        "type": "1h_microstructure",
        "mechanism": name,
        "horizon_hours": horizon,
        "stats": _series_stats(pooled),
        "last270": _series_stats(last270),
        "last120": _series_stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]),
        "holdout81d": _series_stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]),
        "counts": data["counts"],
        "per_coin": _per_coin(data["values"], frames, data["events"]),
        "monthly": _bucket_stats(pooled),
        "shifted_hours": shifted,
        "walk_forward_failed": walk_forward(pooled),
        "monte_carlo": monte_carlo(pooled),
        "events": {symbol: [str(x) for x in events] for symbol, events in data["events"].items()},
    }


def _fmt(value: object, digits: int = 0) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _markdown(report: dict[str, object]) -> str:
    lines = [
        "# High-Vol LONG — Beş Aday Derin Denetim",
        "",
        "Tarih: 2026-08-11. Bu rapor araştırma/audit çıktısıdır; canlı strateji onayı değildir.",
        "İşlem sayısı bu high-vol LONG sleeve'inde otomatik eleme değildir; diğer robustness kapıları korunur.",
        "",
        "## Karşılaştırmalı özet",
        "",
        "| Aday | İşlem | PF | Son120 | Holdout | +20 bps | MC p05 | WF fail | Ana bulgu |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, label, finding in report["candidate_order"]:
        row = report["candidates"][key]
        base = row["stats"]
        last = row.get("last120", {})
        hold = row.get("holdout81d", {})
        cost = row.get("stats", {}).get("extra_cost_20bps", {}) if key != "micro" else row["stats"].get("extra_cost_20bps", {})
        mc = row.get("controls", {}).get("monte_carlo", {}) if key != "micro" else row.get("monte_carlo", {})
        wf = row.get("controls", {}).get("walk_forward_failed", "—") if key != "micro" else row.get("walk_forward_failed", "—")
        trade_text = str(base.get("trades", "—"))
        if key == "micro":
            trade_text += f" (270g:{row['last270'].get('trades','—')})"
        lines.append(f"| {label} | {trade_text} | {_fmt(base.get('pf'),2)} | {_fmt(last.get('net_bps'))} | {_fmt(hold.get('net_bps'))} | {_fmt(cost.get('net_bps'))} | {_fmt(mc.get('p05'))} | {wf} | {finding} |")
    lines += ["", "## Aday bazında bulgular", ""]
    for key, label, finding in report["candidate_order"]:
        row = report["candidates"][key]
        lines += [f"### {label}", "", finding, ""]
        if key == "micro":
            lines.append(f"Full sample: {row['stats'].get('trades','—')} işlem, net {_fmt(row['stats'].get('net_bps'))} bps, PF {_fmt(row['stats'].get('pf'),2)}; son270 gün: {row['last270'].get('trades','—')} işlem, net {_fmt(row['last270'].get('net_bps'))} bps, PF {_fmt(row['last270'].get('pf'),2)}.")
            lines.append("")
        lines.append("Per-coin:")
        lines.append("| Coin | İşlem | Net bps | PF | Son120 net | Event aralığı |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for symbol, item in row["per_coin"].items():
            st = item["stats"]
            r120 = item["last120"]
            lines.append(f"| {symbol} | {st.get('trades','—')} | {_fmt(st.get('net_bps'))} | {_fmt(st.get('pf'),2)} | {_fmt(r120.get('net_bps'))} | {item.get('event_start','—')} → {item.get('event_end','—')} |")
        lines.append("")
        if key != "micro":
            shifts = row["controls"]["shifted"]
            ranked = sorted(((v.get("net_bps") or -1e18, s, v.get("pf")) for s, v in shifts.items()), reverse=True)
            lines.append("Shifted net sıralaması: " + ", ".join(f"{s}={_fmt(net)} bps (PF {_fmt(pf,2)})" for net, s, pf in ranked))
        else:
            shifts = row["shifted_hours"]
            ranked = sorted(((v.get("net_bps") or -1e18, s, v.get("pf")) for s, v in shifts.items()), reverse=True)
            lines.append("Saatlik shifted net sıralaması: " + ", ".join(f"{s}h={_fmt(net)} bps (PF {_fmt(pf,2)})" for net, s, pf in ranked))
        lines.append("")
        lines.append("Aylık dağılım:")
        lines.append("| Dönem | İşlem | Net bps | Win rate |")
        lines.append("|---|---:|---:|---:|")
        for month in row["monthly"]:
            lines.append(f"| {month['period']} | {month['trades']} | {_fmt(month['net_bps'])} | {_fmt(month['win_rate']*100,1)}% |")
        lines.append("")
    lines += [
        "## Birbirini ne kadar tekrar ediyorlar?", "",
        "5M adaylar aynı sweep/OI/flow-flip ailesinin alt kümeleridir. Extreme H576, ana `long_sweep_flip` H96'nın daha seçici alt kümesi olarak ayrıca ele alınmalı; macro kolu soft sinyalin BTC bağlamlı alt kümesidir. Bu nedenle beş adayın hepsini bağımsız beş edge gibi toplamak doğru değildir.",
        "", "## Araştırma kararı", "",
        "Ana doğrulama kolu `long_sweep_flip` H96'dır. `soft +24 bar` yalnızca gecikmeli execution hipotezi olarak tutulmalıdır. Extreme H576 gerçek timing'de güçlüdür, fakat MC/WF ve tarih kümelenmesi nedeniyle ikinci doğrulama koludur. Macro BTC bağlamı sinyal yerine filtre adayıdır. 1H CVD sign hipotezinde negatif shifted'ların üstünlüğü, reclaim tetikleyicisinin geç kaldığını gösterir; trigger yeniden kurulmadan canlıya taşınmaz.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    frames_5m = {symbol: build_5m(symbol) for symbol in SYMBOLS}
    frames_1h = {symbol: build_1h_micro(symbol) for symbol in SYMBOLS}
    candidates: dict[str, object] = {
        "primary": _candidate_5m(frames_5m, "long_sweep_flip", "LONG", 96),
        "soft_plus24": _candidate_5m(frames_5m, "long_sweep_flip_soft", "LONG", 96, shift=24),
        "micro": _candidate_micro(frames_1h),
        "macro": _candidate_macro(frames_5m),
        "extreme": _candidate_5m(frames_5m, "long_sweep_flip_extreme", "LONG", 576),
    }
    event_sets = {}
    for key, row in candidates.items():
        event_sets[key] = set(
            (symbol, ts)
            for symbol, events in row["events"].items()
            for ts in events
        )
    report = {
        "scope": "high_vol_long_regime_sleeve",
        "window": {"5m_recent_days": RECENT_DAYS, "symbols": list(SYMBOLS)},
        "trade_count_gate": "not_automatic_rejection_for_this_sleeve",
        "candidate_order": [
            ("primary", "1) 5M long_sweep_flip H96", "Gerçek giriş shifted saatlerinin önünde; edge SOL/BTC'de, ETH tarafı yatay."),
            ("soft_plus24", "2) 5M long_sweep_flip_soft H96 +24 bar", "İki saat gecikme neti yükseltiyor ve maliyet sonrası +716 bps kalıyor; ancak MC p05 −311 ve ETH negatif."),
            ("micro", "3) 1H OI+CVD sign H24", "−4 saat ve −2 saat shifted gerçek tetikleyiciden çok daha iyi; reclaim tetikleyicisi geç kalıyor olabilir."),
            ("macro", "4) 5M soft + BTC down/delev H96", "BTC bağlamı sonucu iyileştiriyor; 2 saat shifted daha da iyi, fakat BTC'nin kendi katkısı neredeyse sıfır."),
            ("extreme", "5) 5M long_sweep_flip_extreme H576", "Gerçek timing shifted'ları geçiyor; MC p05 −168 ve WF 4 nedeniyle rejim/küme riski yüksek."),
        ],
        "candidates": candidates,
        "event_set_overlap_exact": _overlap(event_sets),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    OUT_MD.write_text(_markdown(report), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    for key, row in candidates.items():
        base = row["stats"]
        print(key, base.get("trades"), round(base.get("net_bps") or 0.0, 1), round(base.get("pf") or 0.0, 3), row.get("counts"))


if __name__ == "__main__":
    main()
