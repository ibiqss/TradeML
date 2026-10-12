"""EXPLORATION of the never-used sources, exactly as fixed in
analysis/strategy_factory/ideas/new_data_20261012/HYPOTHESES.md (commit a0ca92fa). Not evidence.

Measurement: tools/delay_profile_screen.py (next-open entry, H-hour hold, funding cash, excess vs
same-side drift, event-mean t with day-clustered errors, delays 0/4/12/24, 500-draw random-timing null),
BH over all sets, first/second-half agreement. N6 (DVOL-filtered long-only trend) is a daily study.

Usage: python tools/new_data_screen.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tools.delay_profile_screen as dp  # noqa: E402
import tools.mechanism_screen_2023 as ms  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

NEW = ROOT / "data/snapshots/newdata_20261012"
START, END = "2022-01-01", "2026-10-08"
SYMBOLS = ms.SYMBOLS


def hourly(path, column, index):
    d = pd.read_parquet(path)
    d.index = pd.to_datetime(d["timestamp"], utc=True)
    return d.sort_index()[column].astype(float).reindex(index)


def daily_to_signal_bar(series, index, lag_days=1):
    """A value labelled day D becomes usable at the close of the D+lag 23:00 bar."""
    stamps = pd.DatetimeIndex(series.index).normalize() + pd.Timedelta(days=lag_days, hours=23)
    s = pd.Series(series.to_numpy(), index=stamps)
    return s[s.index.isin(index)]


def etf_flows(kind):
    rows = json.loads((NEW / f"etf/{kind}_flows_table.json").read_text(encoding="utf-8"))
    out = {}
    for r in rows:
        keys = list(r)
        date_key = keys[0]
        total_key = keys[-1]
        try:
            day = pd.Timestamp(pd.to_datetime(str(r[date_key]), format="%d %b %Y"), tz="UTC")
        except (ValueError, TypeError):
            continue
        text = str(r[total_key]).replace(",", "").strip()
        if text in {"-", "", "None", "nan"}:
            continue
        value = -float(text[1:-1]) if text.startswith("(") else float(text)
        out[day] = value
    flows = pd.Series(out).sort_index()
    return flows[flows.index < pd.Timestamp(END, tz="UTC")]


def build_sets(prices, metrics, funding):
    sets = {}
    index = prices["BTC"].index

    def put(name, events, horizon, family):
        sets[name] = (events, horizon, family)

    # N1 Coinbase premium
    for horizon in (24, 72):
        for label, side in (("N1a_coinbase_premium_high_long", 1), ("N1b_coinbase_premium_low_short", -1)):
            events = {}
            for s in SYMBOLS:
                cb = hourly(NEW / f"coinbase/{s}-USD_1h.parquet", "close", index)
                prem = (cb / prices[s]["close"] - 1).rolling(24, min_periods=24).mean()
                z = (prem - prem.rolling(720, min_periods=360).mean().shift(1)) / prem.rolling(720, min_periods=360).std().shift(1)
                hit = (z >= 2) if side == 1 else (z <= -2)
                events[s] = pd.Series(side, index=index[hit.fillna(False).to_numpy()])
            put(f"{label}_h{horizon}", events, horizon, "N1_COINBASE_PREMIUM")
    # N2 DVOL
    dvol = {s: hourly(NEW / f"deribit/{s}_dvol_1h.parquet", "close", index) for s in ("BTC", "ETH")}
    events = {}
    for s, v in dvol.items():
        hit = (v.rolling(2160, min_periods=1080).rank(pct=True) >= .9) & (v <= .9 * v.rolling(24).max())
        events[s] = pd.Series(1, index=index[hit.fillna(False).to_numpy()])
    put("N2a_dvol_spike_fading_long_h72", events, 72, "N2_IMPLIED_VOL")
    for label, side in (("N2b_iv_rv_rich_long", 1), ("N2c_iv_rv_cheap_short", -1)):
        events = {}
        for s, v in dvol.items():
            rv = prices[s]["close"].pct_change().rolling(720, min_periods=720).std() * math.sqrt(8760) * 100
            rank = (v - rv).rolling(4320, min_periods=2160).rank(pct=True)
            hit = (rank >= .9) if side == 1 else (rank <= .1)
            events[s] = pd.Series(side, index=index[hit.fillna(False).to_numpy()])
        put(f"{label}_h168", events, 168, "N2_IMPLIED_VOL")
    # N3 stablecoin supply (daily, one-day availability lag)
    supply = pd.read_parquet(NEW / "stablecoins/ALL_supply_daily.parquet")
    supply = supply.set_index(pd.to_datetime(supply["timestamp"], utc=True))["circulating_usd"].sort_index()
    rank = supply.pct_change(7).rolling(180, min_periods=90).rank(pct=True)
    for label, side, cut in (("N3a_stablecoin_inflow_long", 1, .8), ("N3b_stablecoin_outflow_short", -1, .2)):
        chosen = rank[(rank >= cut) if side == 1 else (rank <= cut)]
        bars = daily_to_signal_bar(chosen, index)
        put(f"{label}_h168", {s: pd.Series(side, index=bars.index) for s in SYMBOLS}, 168, "N3_STABLECOIN_SUPPLY")
    # N4 spot-ETF flows (one-day availability lag)
    for kind, symbol in (("bitcoin", "BTC"), ("ethereum", "ETH")):
        flows = etf_flows(kind)
        z = (flows - flows.rolling(60, min_periods=30).mean().shift(1)) / flows.rolling(60, min_periods=30).std().shift(1)
        for label, side in (("N4a_etf_inflow_long", 1), ("N4b_etf_outflow_short", -1)):
            chosen = z[(z >= 2) if side == 1 else (z <= -2)]
            put(f"{label}_{symbol}_h72", {symbol: pd.Series(side, index=daily_to_signal_bar(chosen, index).index)}, 72, "N4_ETF_FLOWS")
    # N5 cross-exchange leverage and funding
    for label, side in (("N5a_oi_buildup_price_up_fade_short", -1), ("N5b_oi_buildup_price_down_fade_long", 1)):
        events = {}
        for s in SYMBOLS:
            total = metrics[s]["sum_open_interest"] + hourly(NEW / f"bybit/{s}USDT_open_interest_1h.parquet", "open_interest", index)
            d24 = total.pct_change(24)
            z = (d24 - d24.rolling(720, min_periods=360).mean().shift(1)) / d24.rolling(720, min_periods=360).std().shift(1)
            ret = prices[s]["close"].pct_change(24)
            hit = (z >= 2) & ((ret > 0) if side == -1 else (ret < 0))
            events[s] = pd.Series(side, index=index[hit.fillna(False).to_numpy()])
        put(f"{label}_h24", events, 24, "N5_CROSS_EXCHANGE")
    for label, side in (("N5c_bybit_funding_rich_short", -1), ("N5d_bybit_funding_cheap_long", 1)):
        events = {}
        for s in SYMBOLS:
            closes = index + pd.Timedelta(hours=1)
            by = pd.read_parquet(NEW / f"bybit/{s}USDT_funding.parquet")
            by = by.set_index(pd.to_datetime(by["timestamp"], utc=True))["funding_rate"].sort_index()
            spread = (by.reindex(closes, method="ffill").to_numpy() - funding[s].reindex(closes, method="ffill").to_numpy())
            spread = pd.Series(spread, index=index)
            z = (spread - spread.rolling(2160, min_periods=1080).mean().shift(1)) / spread.rolling(2160, min_periods=1080).std().shift(1)
            hit = (z >= 2) if side == -1 else (z <= -2)
            events[s] = pd.Series(side, index=index[hit.fillna(False).to_numpy()])
        put(f"{label}_h24", events, 24, "N5_CROSS_EXCHANGE")
    return sets


def n6_trend_filter(prices):
    """Long-only TSMOM (trend_premium_study spec) with and without a BTC-DVOL-below-90d-median filter."""
    import tools.trend_premium_study as tp
    closes, funding = tp.load()
    dvol = pd.read_parquet(NEW / "deribit/BTC_dvol_1h.parquet")
    dvol = dvol.set_index(pd.to_datetime(dvol["timestamp"], utc=True))["close"].resample("1D").last()
    calm = (dvol < dvol.rolling(90, min_periods=45).median()).reindex(closes["BTC"].index).fillna(False)
    out = {}
    for label, use_filter in (("long_only_trend", False), ("long_only_trend_dvol_calm", True)):
        legs = []
        for s in SYMBOLS:
            close = closes[s]
            w = tp.weights(close, "long_only")
            if use_filter:
                w = w.where(calm, 0.0)
            w = w.shift(1)
            r = close.pct_change()
            cash = funding[s].reindex(close.index).fillna(0.0)
            legs.append(w * r - w.diff().abs() * tp.COST_BPS_PER_SIDE / 1e4 - w * cash)
        net = (sum(legs) / len(SYMBOLS))
        net = net[net.index >= pd.Timestamp(tp.EVAL_START, tz="UTC")].dropna()
        eq = (1 + net).cumprod()
        vol = net.std(ddof=1) * math.sqrt(365)
        out[label] = dict(annual_pct=float(net.mean() * 365 * 100), sharpe=float(net.mean() * 365 / vol), max_dd_pct=float((eq / eq.cummax() - 1).min() * 100),
                          by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in net.groupby(net.index.year)})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    ms.START, ms.END = START, END
    prices, funding, metrics, _ = ms.load()
    sets = build_sets(prices, metrics, funding)
    dp.START, dp.END = START, END
    data = dp._arrays(prices, funding)
    rng = np.random.default_rng(dp.SEED)
    rows = []
    for name, (events, horizon, family) in sets.items():
        cache, profile = {}, {}
        for delay in (0, 4, 12, 24):
            excess, days = dp._measure(data, events, horizon, delay, cache)
            profile[delay] = (excess, days)
        excess, days = profile[0]
        if len(excess) < 20:
            rows.append(dict(set=name, family=family, status="TOO_FEW_EVENTS", events=int(len(excess)), p=1.0))
            continue
        t = dp._t_day(excess, days)
        stamps = pd.DatetimeIndex(days)
        mid = stamps.min() + (stamps.max() - stamps.min()) / 2
        first, second = excess[np.asarray(stamps < mid)], excess[np.asarray(stamps >= mid)]
        null = dp._null(data, events, horizon, rng)
        rows.append(dict(set=name, family=family, status="MEASURED", horizon=horizon, events=int(len(excess)),
                         excess_bps=float(excess.mean()), net_bps=float(excess.mean() - dp.COST_BPS), t=t,
                         p=float(2 * (1 - ms.NORMAL.cdf(abs(t)))),
                         delays={str(d): float(profile[d][0].mean()) for d in (4, 12, 24) if len(profile[d][0])},
                         halves=[float(first.mean()) if len(first) else None, float(second.mean()) if len(second) else None],
                         null_exceedance=float((null >= excess.mean()).mean())))
    q = adjusted_pvalues({r["set"]: r["p"] for r in rows}, method="BH")
    for r in rows:
        r["q_bh"] = q[r["set"]]
    rows.sort(key=lambda r: r["p"])
    n6 = n6_trend_filter(prices)
    out.mkdir(parents=True, exist_ok=True)
    (out / "new_data_screen.json").write_text(json.dumps(dict(schema_version="new_data_screen_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        hypotheses="analysis/strategy_factory/ideas/new_data_20261012/HYPOTHESES.md (a0ca92fa)", window=[START, END], results=rows, n6=n6),
        indent=1, default=str), encoding="utf-8")
    lines = ["# Yeni veri taraması — HYPOTHESES.md (a0ca92fa) birebir", "",
             "excess = aynı yön kaymasına göre; net = excess − 20 bps; t = olay ortalaması / güne göre kümelenmiş SE; null = rastgele zamanlamanın geçme payı.", "",
             "| küme | n | excess | net | t | q_BH | d4 | d12 | d24 | 1. yarı | 2. yarı | null |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["status"] != "MEASURED":
            lines.append(f"| {r['set']} | {r['events']} | | | | | | | | | | {r['status']} |")
            continue
        d = r["delays"]
        lines.append(f"| {r['set']} | {r['events']} | {r['excess_bps']:.1f} | {r['net_bps']:.1f} | {r['t']:.2f} | {r['q_bh']:.3f} | "
                     f"{d.get('4', float('nan')):.1f} | {d.get('12', float('nan')):.1f} | {d.get('24', float('nan')):.1f} | "
                     f"{r['halves'][0]:.1f} | {r['halves'][1]:.1f} | {r['null_exceedance']:.3f} |")
    lines += ["", "## N6 — yalnız long trend, DVOL filtresiyle", "", "| varyant | yıllık % | Sharpe | maks DD % | yıllar |", "|---|---:|---:|---:|---|"]
    for k, v in n6.items():
        lines.append(f"| {k} | {v['annual_pct']:.2f} | {v['sharpe']:.2f} | {v['max_dd_pct']:.2f} | {v['by_year']} |")
    (out / "new_data_screen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
