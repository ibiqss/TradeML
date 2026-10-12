"""EXPLORATION: the earlier agent's main ideas (r1 catalog, rg2b regime round, AS1-AS15), re-expressed
from scratch as fixed event definitions and measured with today's standards. Not a replay of old runs,
not a registered run, not evidence.

Every idea below is written down before running with its side and horizon; symmetric ideas give one
set per side. Measurement (tools/delay_profile_screen.py): entry at the next hourly open, exit H bars
later, settled funding cash, excess vs the same-side unconditional drift, event-mean t with
day-clustered errors, delay profile (d = 0/4/12 bars), a 500-draw random-timing null, BH over all sets.
Windows: A = 2023-09-01 .. 2026-10-08 (seen), B = 2022-01-01 .. 2023-09-01 (replication; sets whose
inputs start in 2023-12 have no B). Flow uses the 1h kline taker buy/sell QUOTE volume (from 2020).

Usage: python tools/idea_catalog_screen.py OUT_DIR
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
from research.features.price_regime import numeric_regimes  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

WINDOWS = {"A": ("2023-09-01", "2026-10-08"), "B": ("2022-01-01", "2023-09-01")}
LATE_SOURCES = "2023-12-09"  # aggTrades / book depth / BTC-ETH premium+funding coverage starts here
SYMBOLS = ms.SYMBOLS


def features(prices, metrics, premium, funding):
    out = {}
    for s in SYMBOLS:
        px = prices[s]
        idx = px.index
        k = pd.read_parquet(ms.SNAP / f"historical/{s}USDT_1h.parquet")
        k.index = pd.to_datetime(k["timestamp"], utc=True)
        k = k.sort_index().reindex(idx)
        c, o, h, l = px["close"], px["open"], px["high"], px["low"]
        q = k["quote_volume"].astype(float)
        delta = (k["taker_buy_quote_volume"] - k["taker_sell_quote_volume"]).astype(float)
        r1 = c.pct_change()
        sig1 = r1.rolling(720, min_periods=360).std().shift(1)
        f = dict(c=c, o=o, h=h, l=l, q=q, r1=r1, sig1=sig1)
        for n in (3, 6, 24, 48, 72):
            f[f"ret{n}"] = c.pct_change(n)
            f[f"z{n}"] = f[f"ret{n}"] / (sig1 * math.sqrt(n))
        f["z1"] = r1 / sig1
        for n in (1, 3, 6):
            f[f"flow{n}"] = delta.rolling(n).sum() / q.rolling(n).sum()
        f["vol_mult"] = q / q.rolling(24).mean().shift(1)
        f["vol_mult3"] = q.rolling(3).mean() / q.rolling(24).mean().shift(3)
        f["hi72"], f["lo72"] = h.rolling(72).max().shift(1), l.rolling(72).min().shift(1)
        f["hi24"], f["lo24"] = h.rolling(24).max().shift(1), l.rolling(24).min().shift(1)
        f["ma24"], f["ma72"] = c.rolling(24).mean(), c.rolling(72).mean()
        f["sd72"] = c.rolling(72).std()
        f["body"] = c - o
        f["abs_body24"] = f["body"].abs().rolling(24).mean().shift(1)
        f["range"] = h - l
        regime = numeric_regimes(pd.DataFrame(dict(observed_at=idx, value=c.to_numpy())))
        f["direction"] = pd.Series(regime["direction_code"].to_numpy(), index=idx)
        f["volcode"] = pd.Series(regime["volatility_code"].to_numpy(), index=idx)
        m = metrics[s]
        f["oi"] = m["sum_open_interest"]
        f["oi3"], f["oi24"] = f["oi"].pct_change(3), f["oi"].pct_change(24)
        f["contrast3"] = (m["sum_toptrader_long_short_ratio"] / m["count_long_short_ratio"]).rolling(3).mean()
        f["premium_z"] = (premium[s] - premium[s].rolling(720, min_periods=360).mean().shift(1)) / premium[s].rolling(720, min_periods=360).std().shift(1)
        closes = idx + pd.Timedelta(hours=1)
        last = funding[s].reindex(closes, method="ffill")
        last.index = idx
        f["funding_last"] = last
        f["funding_rank"] = funding[s].rolling(90, min_periods=45).rank(pct=True).reindex(closes, method="ffill").set_axis(idx)
        micro = ms.SNAP / f"microstructure/{s}USDT_aggtrades_1h.parquet"
        a = pd.read_parquet(micro)
        a.index = pd.to_datetime(a["timestamp"], utc=True)
        a = a.sort_index().reindex(idx)
        large = (a["agg_large_buy_quote_10k"] - a["agg_large_sell_quote_10k"]).astype(float) if "agg_large_buy_quote_10k" in a else a["agg_large_delta_quote_10k"].astype(float)
        total = a["agg_trade_quote_volume"].astype(float)
        f["large_flow3"] = large.rolling(3).sum() / total.rolling(3).sum()
        f["small_flow3"] = (a["agg_delta_quote_volume"].astype(float) - large).rolling(3).sum() / total.rolling(3).sum()
        book = pd.read_parquet(ms.SNAP / f"orderbook_context/{s}USDT_bookdepth_1h.parquet")
        book.index = pd.to_datetime(book["timestamp"], utc=True)
        f["book_imbalance"] = book.sort_index()["book_imbalance_1_0_mean"].astype(float).reindex(idx)
        out[s] = f
    return out


def ideas(F):
    """name -> (events {symbol: Series(side)}, horizon, family, late_sources)."""
    sets = {}

    def add(name, family, horizon, rule, late=False, symbols=SYMBOLS):
        for label, side in (("long", 1), ("short", -1)):
            events = {}
            for s in symbols:
                mask = rule(F[s], side, s)
                if mask is None:
                    continue
                mask = mask.fillna(False).astype(bool)
                events[s] = pd.Series(side, index=mask.index[mask.to_numpy()])
            sets[f"{name}_{label}_h{horizon}"] = (events, horizon, family, late)

    up = lambda side, x: x > 0 if side == 1 else x < 0
    # --- r1 catalog (h24) ---
    add("M001_momentum", "R1", 24, lambda f, d, s: (f["z72"] * d) >= 1.5)
    add("M002_efficiency", "R1", 24, lambda f, d, s: ((f["c"] - f["c"].shift(24)).abs() / f["c"].diff().abs().rolling(24).sum() >= .5) & ((f["z24"] * d) >= 1))
    add("M009_shrinking_pullback", "R1", 24, lambda f, d, s: (f["direction"] == d) & up(-d, f["c"] - f["c"].shift(3)) & (f["range"].rolling(3).mean() < .7 * f["range"].rolling(24).mean().shift(3)) & up(d, f["body"]))
    add("M010_low_volume_pullback", "R1", 24, lambda f, d, s: (f["direction"] == d) & up(-d, f["c"] - f["c"].shift(3)) & (f["q"].rolling(3).mean() < .7 * f["q"].rolling(24).mean().shift(3)) & up(d, f["body"]))
    add("M017_channel_breakout", "R1", 24, lambda f, d, s: (f["c"] > f["hi72"]) if d == 1 else (f["c"] < f["lo72"]))
    add("M025_wick_rejection_fade", "R1", 24, lambda f, d, s: ((f["l"] < f["lo72"]) & (f["c"] > f["lo72"])) if d == 1 else ((f["h"] > f["hi72"]) & (f["c"] < f["hi72"])))
    add("M026_failed_breakout_fade", "R1", 24, lambda f, d, s: ((f["c"].shift(1) < f["lo72"].shift(1)) & (f["c"] > f["lo72"].shift(1))) if d == 1 else
        ((f["c"].shift(1) > f["hi72"].shift(1)) & (f["c"] < f["hi72"].shift(1))))
    add("M033_distance_reversal", "R1", 24, lambda f, d, s: (((f["c"] - f["ma72"]) / f["sd72"]) * d <= -2.5) & up(d, f["body"]))
    add("M049_volume_no_progress_fade", "R1", 24, lambda f, d, s: (f["vol_mult"] >= 2.5) & up(-d, f["ret3"]) & up(d, f["body"]) & (f["z1"].abs() <= 1))
    add("M051_volume_spike_reclaimed_fade", "R1", 24, lambda f, d, s: (f["vol_mult"].shift(1) >= 3) & ((f["z1"].shift(1) * -d) >= 2) &
        ((f["c"] > f["o"].shift(1)) if d == 1 else (f["c"] < f["o"].shift(1))))
    # --- rg2b regime round (h24) ---
    add("C201_trend_ma_reclaim", "RG2B", 24, lambda f, d, s: (f["direction"] == d) & up(-d, f["c"].shift(1) - f["ma24"].shift(1)) & up(d, f["c"] - f["ma24"]))
    add("C203_neutral_sweep_reclaim_fade", "RG2B", 24, lambda f, d, s: (f["direction"] == 0) & (f["volcode"] == 0) &
        (((f["l"] < f["lo72"]) & (f["c"] > f["lo72"])) if d == 1 else ((f["h"] > f["hi72"]) & (f["c"] < f["hi72"]))))
    add("C204_new_regime_acceptance", "RG2B", 24, lambda f, d, s: (f["direction"] == d) & (f["direction"].shift(3) != d) & ((f["c"] > f["hi24"]) if d == 1 else (f["c"] < f["lo24"])))
    add("C205_counter_candle_reclaimed", "RG2B", 24, lambda f, d, s: (f["direction"] == d) & ((f["body"].shift(1) * d) <= -1.5 * f["abs_body24"]) &
        ((f["c"] > f["o"].shift(1)) if d == 1 else (f["c"] < f["o"].shift(1))))
    add("C206_high_vol_shock_continuation", "RG2B", 24, lambda f, d, s: (f["direction"] == d) & (f["volcode"] == 1) & ((f["z24"] * d) >= 2) &
        ((f["c"] > f["hi24"]) if d == 1 else (f["c"] < f["lo24"])))
    add("C207_high_vol_extreme_rejection", "RG2B", 24, lambda f, d, s: (f["volcode"] == 1) & ((f["z3"] * d) <= -2.5) & up(d, f["body"]) &
        (((np.minimum(f["o"], f["c"]) - f["l"]) if d == 1 else (f["h"] - np.maximum(f["o"], f["c"]))) >= .6 * f["range"]))
    add("C208_neutral_volume_acceptance", "RG2B", 24, lambda f, d, s: (f["direction"] == 0) & (f["vol_mult"] >= 2) & ((f["c"] > f["hi72"]) if d == 1 else (f["c"] < f["lo72"])))
    add("C210_btc_regime_turn_alt_follow", "RG2B", 24, lambda f, d, s: (F["BTC"]["direction"] == d) & (F["BTC"]["direction"].shift(1) != d) & (f["direction"] == 0) & up(d, f["body"]),
        symbols=("ETH", "SOL"))
    add("C211_eth_leads_laggard_converges", "RG2B", 24, lambda f, d, s: ((F["ETH"]["z24"] * d) >= 2) & ((f["ret24"] * d) < .5 * F["ETH"]["ret24"] * d) & up(d, f["body"]),
        symbols=("BTC", "SOL"))
    add("C212_neutral_funding_crowding_fade", "RG2B", 24, lambda f, d, s: (f["direction"] == 0) & ((f["funding_rank"] <= .1) if d == 1 else (f["funding_rank"] >= .9)), late=True)
    # --- AS1-AS15 (aggressive flow family and context sources; 6/12h) ---
    for H in (6, 12):
        add("Q01_flow_persistence", "AS_FLOW", H, lambda f, d, s: ((f["flow3"] * d) >= .10) & (f["vol_mult3"] >= 1.5))
    std3 = lambda f: f["ret3"].rolling(72, min_periods=36).std().shift(3)
    add("Q18_flow_accept_follow", "AS_FLOW", 6, lambda f, d, s: ((f["flow3"] * d) >= .10) & (f["vol_mult3"] >= 3) & ((f["ret3"] * d) >= .5 * std3(f)))
    add("Q02_flow_resist_fade", "AS_FLOW", 6, lambda f, d, s: ((f["flow3"] * -d) >= .10) & (f["vol_mult3"] >= 3) & ((f["ret3"] * -d) < .5 * std3(f)))
    add("Q18_accept_oi_build_follow", "AS_FLOW", 6, lambda f, d, s: ((f["flow3"] * d) >= .10) & (f["vol_mult3"] >= 3) & ((f["ret3"] * d) >= .5 * std3(f)) & (f["oi3"] > 0))
    add("Q18_resist_oi_reduce_fade", "AS_FLOW", 6, lambda f, d, s: ((f["flow3"] * -d) >= .10) & (f["vol_mult3"] >= 3) & ((f["ret3"] * -d) < .5 * std3(f)) & (f["oi3"] < 0))
    add("AS13_pressure_persists_follow", "AS_FLOW", 6, lambda f, d, s: ((f["flow3"].shift(1) * d) >= .10) & ((f["ret3"].shift(1) * d) > 0) & ((f["flow1"] * d) >= .10))
    add("AS13_pressure_withdraws_fade", "AS_FLOW", 6, lambda f, d, s: ((f["flow3"].shift(1) * -d) >= .10) & ((f["ret3"].shift(1) * -d) > 0) & ((f["flow1"] * -d) <= .02))
    add("Q12_regime_counterflow_pullback", "AS_FLOW", 6, lambda f, d, s: (f["direction"] == d) & (f["volcode"] == 0) & ((f["ret3"] * d) <= -.005) &
        ((f["flow3"] * d) <= -.05) & (f["q"].rolling(3).mean() >= f["q"].rolling(24).mean().shift(3)) & up(d, f["body"]))
    add("Q17_extreme_hour_repair", "AS_PRICE", 6, lambda f, d, s: (f["z1"] * d) <= -3)
    add("Q13_btc_shock_transfer", "AS_PEER", 6, lambda f, d, s: ((F["BTC"]["ret3"] * d) >= .003) & ((f["ret3"] * d) <= .5 * F["BTC"]["ret3"] * d), symbols=("ETH", "SOL"))
    add("AS15_btc_flow_event_local_confirm", "AS_PEER", 6, lambda f, d, s: ((F["BTC"]["ret3"].shift(1) * d) >= .003) & ((F["BTC"]["flow3"].shift(1) * d) >= .10) &
        ((f["ret3"].shift(1) * d) <= .5 * F["BTC"]["ret3"].shift(1) * d) & up(d, f["body"]), symbols=("ETH", "SOL"))
    add("Q06_peer_agreement_laggard", "AS_PEER", 6, lambda f, d, s: all_peers(F, s, d) & ((f["ret3"] * d) < .5 * peer_mean(F, s) * d))
    add("AS7_toptrader_contrast", "AS_POSITIONING", 6, lambda f, d, s: ((f["ret3"] * d) >= .003) & up(d, f["body"]) & ((f["contrast3"] >= 1.25) if d == 1 else (f["contrast3"] <= .8)))
    add("AS8_relative_rank_follow", "AS_PEER", 24, lambda f, d, s: ((f["ret48"] * d) > 0) & up(d, f["body"]) & rank_top(F, s, d))
    add("AS14_oi_build_flow_funding_pay", "AS_POSITIONING", 12, lambda f, d, s: (f["oi24"] >= .01) & ((f["ret6"] * d) >= .003) & ((f["flow6"] * d) >= .05) & ((f["funding_last"] * d) > 0), late=True)
    add("AS14_oi_build_flow_funding_receive", "AS_POSITIONING", 12, lambda f, d, s: (f["oi24"] >= .01) & ((f["ret6"] * d) >= .003) & ((f["flow6"] * d) >= .05) & ((f["funding_last"] * d) < 0), late=True)
    add("Q05_premium_divergence_repair", "AS_BASIS", 12, lambda f, d, s: (f["premium_z"] * d) <= -2.5, late=True)
    add("Q09_large_vs_small_flow", "AS_FLOW_LARGE", 6, lambda f, d, s: ((f["large_flow3"] * d) >= .05) & ((f["small_flow3"] * d) < 0) & ((f["ret3"] * d) > 0), late=True)
    add("Q10_depth_imbalance_rejection", "AS_BOOK", 6, lambda f, d, s: ((f["z3"] * d) <= -1.5) & ((f["book_imbalance"] * d) >= .2) & up(d, f["body"]), late=True)
    return sets


def all_peers(F, s, d):
    peers = [p for p in SYMBOLS if p != s]
    return np.logical_and.reduce([((F[p]["ret3"] * d) >= .005) & ((F[p]["flow3"] * d) >= .05) for p in peers])


def peer_mean(F, s):
    peers = [p for p in SYMBOLS if p != s]
    return sum(F[p]["ret3"] for p in peers) / len(peers)


def rank_top(F, s, d):
    own = F[s]["ret48"] * d
    return np.logical_and.reduce([own >= F[p]["ret48"] * d for p in SYMBOLS if p != s])


def measure_window(prices, funding, sets, start, end, rng, late_skip):
    dp.START = ms.START = start
    dp.END = ms.END = end
    data = dp._arrays(prices, funding)
    rows = {}
    for name, (events, horizon, family, late) in sets.items():
        if late and late_skip:
            rows[name] = dict(status="NO_DATA_IN_WINDOW")
            continue
        cache = {}
        profile = {}
        for delay in (0, 4, 12):
            excess, days = dp._measure(data, events, horizon, delay, cache)
            profile[delay] = (excess, days)
        excess, days = profile[0]
        if len(excess) < 30:
            rows[name] = dict(status="TOO_FEW_EVENTS", events=int(len(excess)))
            continue
        t = dp._t_day(excess, days)
        null = dp._null(data, events, horizon, rng)
        rows[name] = dict(status="MEASURED", family=family, horizon=horizon, events=int(len(excess)),
                          excess_bps=float(excess.mean()), net_bps=float(excess.mean() - dp.COST_BPS), t=t,
                          p=float(2 * (1 - ms.NORMAL.cdf(abs(t)))),
                          d4_excess_bps=float(profile[4][0].mean()) if len(profile[4][0]) else None,
                          d12_excess_bps=float(profile[12][0].mean()) if len(profile[12][0]) else None,
                          null_exceedance=float((null >= excess.mean()).mean()))
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    ms.START, ms.END = WINDOWS["B"][0], WINDOWS["A"][1]
    prices, funding, metrics, premium = ms.load()
    F = features(prices, metrics, premium, funding)
    sets = ideas(F)
    rng = np.random.default_rng(dp.SEED)
    A = measure_window(prices, funding, sets, *WINDOWS["A"], rng, late_skip=False)
    B = measure_window(prices, funding, sets, *WINDOWS["B"], rng, late_skip=True)
    measured = {k: v for k, v in A.items() if v["status"] == "MEASURED"}
    q = adjusted_pvalues({k: v["p"] for k, v in measured.items()}, method="BH")
    table = []
    for name, a in measured.items():
        b = B.get(name, {})
        table.append(dict(set=name, **a, q_bh=q[name], replication=b,
                          replicates=bool(b.get("status") == "MEASURED" and np.sign(b["excess_bps"]) == np.sign(a["excess_bps"]) and b["t"] * np.sign(a["t"]) >= 1.0)))
    table.sort(key=lambda r: r["p"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "idea_catalog_screen.json").write_text(json.dumps(dict(schema_version="idea_catalog_screen_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
        windows=WINDOWS, sets=len(sets), measured_in_A=len(measured), results=table,
        not_measured={k: v for k, v in A.items() if v["status"] != "MEASURED"}), indent=1, default=str), encoding="utf-8")
    lines = [f"# Önceki agent'ın fikirleri, kendi çerçevemizde — {len(sets)} küme ({len(measured)} ölçülebilir)", "",
             "A = 2023-09 → 2026-10, B = 2022-01 → 2023-08 replikasyon. excess = aynı yön kaymasına göre; net = excess − 20 bps;",
             "t = olay ortalaması / güne göre kümelenmiş SE; null = 500 rastgele zamanlamanın sinyal ortalamasını geçme payı.", "",
             "| küme | n | excess | net | t | q_BH | d4 | d12 | null | B excess | B t | tekrar |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in table:
        b = r["replication"]
        bx = f"{b['excess_bps']:.1f}" if b.get("status") == "MEASURED" else b.get("status", "")
        bt = f"{b['t']:.2f}" if b.get("status") == "MEASURED" else ""
        lines.append(f"| {r['set']} | {r['events']} | {r['excess_bps']:.1f} | {r['net_bps']:.1f} | {r['t']:.2f} | {r['q_bh']:.3f} | "
                     f"{r['d4_excess_bps']:.1f} | {r['d12_excess_bps']:.1f} | {r['null_exceedance']:.3f} | {bx} | {bt} | {r['replicates']} |")
    (out / "idea_catalog_screen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
