"""NL_TP50 drawdown & volatility-budget control study (exact rebalance cost accounting).

Plan: analysis/reports/nl_dd_control_20261206/PLAN_nl_dd_control.md (commit 530c5e9c).
5 fixed pre-registered rules across 2 families:
  Family 1 (nl_daily_vt_v1, m=2):   NL_DAILY_VT20, NL_DAILY_VT25 (full 20 bps rebalance cost on daily scale changes)
  Family 2 (nl_entry_sizing_v1, m=3): NL_ENTRY_VT20, NL_COIN_IVOL, NL_ENTRY_VT20_IVOL (entry-locked, zero extra turnover)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_profit_taking as pt  # noqa: E402
import new_listing_study as nls  # noqa: E402
import nl_quant_exits as nqe  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/nl_dd_control_20261206/PLAN_nl_dd_control.md"
OUT = ROOT / "analysis/reports/nl_dd_control_20261206"
DAY = pd.Timedelta(days=1)
SEED = 20261206
BOOT = 2000

RULES = (
    ("NL_DAILY_VT20",      "nl_daily_vt_v1",     dict(kind="DAILY_VT", target_vol=0.20, floor=0.25)),
    ("NL_DAILY_VT25",      "nl_daily_vt_v1",     dict(kind="DAILY_VT", target_vol=0.25, floor=0.25)),
    ("NL_ENTRY_VT20",      "nl_entry_sizing_v1", dict(kind="ENTRY_VT", target_vol=0.20, floor=0.25)),
    ("NL_COIN_IVOL",       "nl_entry_sizing_v1", dict(kind="COIN_IVOL", ref_sig=0.08, floor=0.30)),
    ("NL_ENTRY_VT20_IVOL", "nl_entry_sizing_v1", dict(kind="COMBO", target_vol=0.20, vt_floor=0.25, ref_sig=0.08, ivol_floor=0.30, floor=0.20)),
)


def pre_entry_sigma(coin_df: pd.DataFrame, L: pd.Timestamp, E: pd.Timestamp, default: float = 0.08) -> float:
    """Strictly causal coin daily return stdev over listing days [L .. E-1]."""
    pre = coin_df.loc[(coin_df.index >= L) & (coin_df.index < E), "close"]
    r = pre.pct_change().dropna()
    if len(r) < 5:
        return default
    s = float(r.std(ddof=1))
    return s if (np.isfinite(s) and s > 0) else default


def build_scaled_book(
    positions: list[dict],
    days: pd.DatetimeIndex,
    entry_mults: list[float] | None = None,
    daily_scale: pd.Series | None = None,
    coin_tp_cost: float = nqe.MAKER_TP,
    cost_mult: float = 1.0,
):
    """Daily portfolio net with per-position entry scaling & optional daily portfolio scaling (exact rebalance costs)."""
    if not positions:
        return pd.Series(0.0, index=days), dict(ann_turnover=0.0, avg_gross=0.0, total_cost_pct=0.0)
    em = entry_mults if entry_mults is not None else [1.0] * len(positions)
    raw_w = pd.DataFrame({i: p["mult"] * float(em[i]) * nqe.SLOT for i, p in enumerate(positions)}).reindex(days)
    gross_raw = raw_w.fillna(0.0).sum(axis=1)
    cap_factor = np.minimum(1.0, 1.0 / gross_raw.replace(0.0, np.nan))
    w = raw_w.mul(cap_factor, axis=0)
    if daily_scale is not None:
        w = w.mul(daily_scale.reindex(days).fillna(1.0), axis=0)

    P = pd.DataFrame({i: p["pnl"] for i, p in enumerate(positions)}).reindex(days)
    gross = (w * P).sum(axis=1)

    wf = w.fillna(0.0)
    side = (nqe.COIN_SIDE + nqe.HEDGE_SIDE) * cost_mult
    # Charge side cost on entries, EVERY daily weight change (incl. daily VT rebalancing), and exits
    trade = wf.diff().abs().fillna(wf.abs())
    trade = trade.where(~((wf == 0) & (wf.shift(1).fillna(0.0) != 0)), 0.0)
    trade = trade + wf.where(wf.shift(-1).fillna(0.0) == 0, 0.0)
    cost = trade.sum(axis=1) * side

    fee_diff = (nqe.COIN_SIDE - coin_tp_cost) * cost_mult
    if abs(fee_diff) > 1e-15:
        tp_credit = pd.Series(0.0, index=days)
        for i, p in enumerate(positions):
            td = p.get("tp_day")
            if td is not None and td in days and p.get("tp_closed_mult", 0.0) > 0:
                w_day = float(wf.at[td, i])
                m_day = float(p["mult"].at[td])
                closed_w = w_day * (p["tp_closed_mult"] / m_day) if m_day > 0 else 0.0
                tp_credit.at[td] += closed_w * fee_diff
        cost = cost - tp_credit

    pen_s = pd.Series(0.0, index=days)
    for i, p in enumerate(positions):
        if p["how"] == "delist" and wf[i].any():
            last_d = wf[i][wf[i] != 0].index[-1]
            pen_s.at[last_d] += float(wf.at[last_d, i]) * nqe.DELIST_PEN

    net = (gross - cost - pen_s).fillna(0.0)
    yrs = len(days) / 365.0
    stats = dict(
        ann_turnover=round(float(trade.sum().sum() / yrs), 2),
        avg_gross=round(float(wf.sum(axis=1).mean()), 3),
        total_cost_pct=round(float(cost.sum() * 100.0), 2),
    )
    return net, stats


def eval_hedge_suite(K, KM, FDM, events, days, hedge_sym="BTCUSDT"):
    """Run baseline NL_TP50 + all 5 DD-control rules on one hedge leg."""
    positions = []
    sigs = []
    entry_dates = []
    for s, L, E in events:
        p = nqe.simulate_position(KM[s], KM[hedge_sym], FDM.get(s, {}), FDM[hedge_sym], E, nqe.H_DAYS, nls.STOP, tp_drop=0.50)
        if p is not None:
            positions.append(p)
            sigs.append(pre_entry_sigma(K[s], L, E))
            entry_dates.append(E)

    base_net, base_tstats = build_scaled_book(positions, days)
    # Strictly causal 20-day realized portfolio volatility of unscaled NL_TP50 (known at t-1 close -> used on day t)
    vol20 = base_net.rolling(20, min_periods=10).std().shift(1) * np.sqrt(365.0)

    out_nets, out_c2, out_tstats = {"NL_TP50_BASE": base_net}, {}, {"NL_TP50_BASE": base_tstats}
    for name, _, cfg in RULES:
        kind = cfg["kind"]
        if kind == "DAILY_VT":
            dscale = (cfg["target_vol"] / vol20).clip(cfg["floor"], 1.0).fillna(1.0)
            net, ts = build_scaled_book(positions, days, daily_scale=dscale, cost_mult=1.0)
            net2, _ = build_scaled_book(positions, days, daily_scale=dscale, cost_mult=2.0)
        elif kind == "ENTRY_VT":
            em = []
            for E in entry_dates:
                v = vol20.get(E, np.nan)
                m = float(np.clip(cfg["target_vol"] / v, cfg["floor"], 1.0)) if (np.isfinite(v) and v > 0) else 1.0
                em.append(m)
            net, ts = build_scaled_book(positions, days, entry_mults=em, cost_mult=1.0)
            net2, _ = build_scaled_book(positions, days, entry_mults=em, cost_mult=2.0)
        elif kind == "COIN_IVOL":
            em = [float(np.clip(cfg["ref_sig"] / s, cfg["floor"], 1.0)) for s in sigs]
            net, ts = build_scaled_book(positions, days, entry_mults=em, cost_mult=1.0)
            net2, _ = build_scaled_book(positions, days, entry_mults=em, cost_mult=2.0)
        elif kind == "COMBO":
            em = []
            for E, s in zip(entry_dates, sigs):
                v = vol20.get(E, np.nan)
                m_vt = float(np.clip(cfg["target_vol"] / v, cfg["vt_floor"], 1.0)) if (np.isfinite(v) and v > 0) else 1.0
                m_iv = float(np.clip(cfg["ref_sig"] / s, cfg["ivol_floor"], 1.0))
                em.append(max(cfg["floor"], m_vt * m_iv))
            net, ts = build_scaled_book(positions, days, entry_mults=em, cost_mult=1.0)
            net2, _ = build_scaled_book(positions, days, entry_mults=em, cost_mult=2.0)
        else:
            raise ValueError(kind)
        out_nets[name] = net
        out_c2[name] = net2
        out_tstats[name] = ts
    return out_nets, out_c2, out_tstats, len(positions)


def cagr_pct(x: pd.Series) -> float:
    eq = float((1.0 + x.fillna(0.0)).prod())
    yrs = len(x) / 365.0
    return round((eq ** (1.0 / yrs) - 1.0) * 100.0, 1) if eq > 0 and yrs > 0 else -100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args()

    K, F = nqe.load_data()
    KM = {s: nqe._to_map(d) for s, d in K.items()}
    FDM = {s: nls.daily_funding(r).to_dict() for s, r in F.items()}
    days = pd.date_range(rc.SEL0, rc.END - DAY, freq="D")
    events = nqe.eligible_events(K, F)

    nets, nets_c2, tstats, n_pos = eval_hedge_suite(K, KM, FDM, events, days, "BTCUSDT")
    base_net = nets["NL_TP50_BASE"]

    # 1) Exact parity check against nl_quant_exits_daily.csv NL_TP50
    ref_tp50 = pd.read_csv(ROOT / "analysis/reports/nl_quant_exits_20261206/raw/nl_quant_exits_daily.csv", index_col=0, parse_dates=True)["NL_TP50"].reindex(days).fillna(0.0)
    parity_err = float((base_net - ref_tp50).abs().max())
    assert parity_err < 1e-12, f"Parity mismatch vs NL_TP50: {parity_err}"

    base_m = nqe.metrics(base_net)
    base_m["cagr_pct"] = cagr_pct(base_net)
    base_m["ann_vol_pct"] = round(float(base_net.std(ddof=1) * np.sqrt(365) * 100.0), 1)
    base_m["calmar"] = round(base_m["cagr_pct"] / abs(base_m["dd_pct"]), 2) if base_m["dd_pct"] < 0 else 0.0

    # Reference engines for synergy
    H_SPK = pd.read_csv(ROOT / "analysis/reports/f1_quant_harvest_20261206/raw/f1_quant_harvest_daily.csv", index_col=0, parse_dates=True)["H_SPIKE30_VOLCAP10"].reindex(days).fillna(0.0)
    XSM_SPK = pd.read_csv(ROOT / "analysis/reports/xsm_quant_harvest_20261206/raw/xsm_quant_harvest_daily.csv", index_col=0, parse_dates=True)["ALL7_BOTH_SPIKE_30S"].reindex(days).fillna(0.0)

    results = {}
    for name, fam, cfg in RULES:
        net = nets[name]
        net2 = nets_c2[name]
        m = nqe.metrics(net)
        m["cagr_pct"] = cagr_pct(net)
        m["ann_vol_pct"] = round(float(net.std(ddof=1) * np.sqrt(365) * 100.0), 1)
        m["calmar"] = round(m["cagr_pct"] / abs(m["dd_pct"]), 2) if m["dd_pct"] < 0 else 0.0
        m2 = nqe.metrics(net2)

        d_sh, p_pair = nqe.paired_month_block_p(net, base_net, reps=BOOT, seed=SEED)
        top5 = net.nlargest(5).index
        d_ex5 = round(rc.sharpe(net.drop(top5)) - rc.sharpe(base_net.drop(top5)), 3)

        # Apples-to-apples 2x leverage diagnostic (only when ann_vol <= 25%)
        m_2x = nqe.metrics(net * 2.0)
        m_2x["cagr_pct"] = cagr_pct(net * 2.0)

        results[name] = dict(
            family=fam, cfg=cfg, metrics=m, cost2x_sharpe=m2["sharpe"],
            delta_sharpe=round(float(d_sh), 3), delta_cost2x=round(float(m2["sharpe"] - base_m["sharpe"]), 3),
            delta_ex5=d_ex5, paired_p=round(float(p_pair), 4),
            tstats=tstats[name], lev2x=m_2x,
            corr_h=round(float(net.corr(H_SPK)), 3), corr_xsm=round(float(net.corr(XSM_SPK)), 3),
        )

    for fam in ("nl_daily_vt_v1", "nl_entry_sizing_v1"):
        names = [n for n, f, _ in RULES if f == fam]
        qs = pt.bh_adjust([results[n]["paired_p"] for n in names])
        for n, qv in zip(names, qs):
            r = results[n]
            r["family_q"] = round(float(qv), 4)
            m = r["metrics"]
            pos_per = sum((m[k] - base_m[k]) >= 0 for k in ("h1", "h2", "test"))
            gates = dict(
                paired_p=r["paired_p"] <= 0.10,
                family_q=r["family_q"] <= 0.20,
                dd_cut=(m["dd_pct"] >= base_m["dd_pct"] + 15.0) and (m["ulcer"] <= base_m["ulcer"] * 0.70),
                periods_ok=(pos_per >= 2) and (m["test"] >= 0.80),
                cost2x_ok=(r["delta_cost2x"] > 0) and (r["cost2x_sharpe"] >= 1.20),
                ex5_ok=r["delta_ex5"] > 0,
            )
            r["gates"] = gates
            r["n_gates"] = sum(gates.values())
            r["status"] = "PAPER-IZLEME" if all(gates.values()) else "RED"

    # Descriptive: check best passing (or best Sharpe) on ETH & SOL hedge + 3-engine synergy
    best_name = max(results, key=lambda n: (results[n]["status"] == "PAPER-IZLEME", results[n]["metrics"]["sharpe"]))
    eth_nets, eth_c2, eth_ts, _ = eval_hedge_suite(K, KM, FDM, events, days, "ETHUSDT")
    sol_nets, sol_c2, sol_ts, _ = eval_hedge_suite(K, KM, FDM, events, days, "SOLUSDT")
    desc = {}
    for h_tag, h_nets, h_c2 in (("ETH", eth_nets, eth_c2), ("SOL", sol_nets, sol_c2)):
        for nm in ("NL_TP50_BASE", "NL_DAILY_VT20", "NL_DAILY_VT25", "NL_ENTRY_VT20", "NL_ENTRY_VT20_IVOL"):
            s = h_nets[nm]
            m = nqe.metrics(s)
            m["cagr_pct"] = cagr_pct(s)
            m["calmar"] = round(m["cagr_pct"] / abs(m["dd_pct"]), 2) if m["dd_pct"] < 0 else 0.0
            if nm in h_c2:
                m["cost2x_sharpe"] = nqe.metrics(h_c2[nm])["sharpe"]
            desc[f"{h_tag}_{nm}"] = m

    # 3-engine synergy at 1x of DD-controlled NL (since its DD is only ~17%, 0.5x or 1.0x fits cleanly!)
    for tag, s_nl in (("BTC_" + best_name, nets[best_name]), ("ETH_" + best_name, eth_nets[best_name]), ("SOL_" + best_name, sol_nets[best_name])):
        for w_nl in (0.5, 1.0):
            comb = H_SPK + 0.5 * XSM_SPK + w_nl * s_nl
            mc = nqe.metrics(comb)
            mc["cagr_pct"] = cagr_pct(comb)
            desc[f"SYN_H_05XSM_{w_nl:.1f}_{tag}"] = mc

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    payload = dict(
        plan=PLAN, parity_err=parity_err, events=n_pos,
        base=dict(metrics=base_m, tstats=tstats["NL_TP50_BASE"]),
        results=results, best=best_name, descriptive=desc,
    )
    (OUT / "raw/nl_dd_control.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    pd.DataFrame(nets).to_csv(OUT / "raw/nl_dd_control_daily.csv")

    lines = [
        "# Sonuçlar: `NL_TP50` Drawdown & Risk Bütçesi Kontrolü (`nl_dd_control_20261206`)",
        "",
        f"- **Plan:** `{PLAN}` (commit `530c5e9c`)",
        f"- **Eşlik (Parity) vs `NL_TP50`:** `{parity_err:.2e}` (`{n_pos}` olay, `0.0` parity).",
        f"- **Baz (`NL_TP50`, BTC hedge):** Sharpe **`{base_m['sharpe']:.2f}`** (`h1 {base_m['h1']:.2f} / h2 {base_m['h2']:.2f} / test {base_m['test']:.2f}`), CAGR **`{base_m['cagr_pct']:+.1f}%`**, Vol `{base_m['ann_vol_pct']:.1f}%`, MaxDD **`{base_m['dd_pct']:.1f}%`**, Ulcer **`{base_m['ulcer']:.2f}`**, Calmar `{base_m['calmar']:.2f}`, yıllık ciro `{tstats['NL_TP50_BASE']['ann_turnover']:.1f}×`.",
        "",
        "## Ön-Kayıtlı 5 Kural (Tam `20 bps` Rebalance Maliyetli vs Sıfır Ekstra Ciro)",
        "",
        "| Kural | Aile | Sharpe | ΔSh | `2×` Maliyet Sh | `P(Δ≤0)` | BH `q` | `h1 / h2 / test` | CAGR | MaxDD | Ulcer | Calmar | Ciro/yıl | `2×` Boy CAGR / DD | Kapı | Durum |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for name, fam, _ in RULES:
        r = results[name]
        m = r["metrics"]
        l2 = r["lev2x"]
        lines.append(
            f"| `{name}` | `{fam}` | **{m['sharpe']:.2f}** | `{r['delta_sharpe']:+.3f}` | `{r['cost2x_sharpe']:.2f}` | `{r['paired_p']:.4f}` | `{r['family_q']:.4f}` | "
            f"`{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | `{m['cagr_pct']:+.1f}%` | **{m['dd_pct']:.1f}%** | **{m['ulcer']:.2f}** | `{m['calmar']:.2f}` | "
            f"`{r['tstats']['ann_turnover']:.1f}×` | `{l2['cagr_pct']:+.1f}% / {l2['dd_pct']:.1f}%` | `{r['n_gates']}/6` | **{r['status']}** |"
        )
    lines += [
        "",
        "## Betimleyici — Küçük Sermaye (`ETH` / `SOL`) Hedge & 3-Motor Sinerji",
        "",
        "| Seri | Sharpe | `2×` Mal. | `h1 / h2 / test` | CAGR | MaxDD | Ulcer | PosMo |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for k, m in desc.items():
        c2s = f"`{m['cost2x_sharpe']:.2f}`" if "cost2x_sharpe" in m else "—"
        lines.append(
            f"| `{k}` | **{m['sharpe']:.2f}** | {c2s} | `{m['h1']:.2f} / {m['h2']:.2f} / {m['test']:.2f}` | `{m['cagr_pct']:+.1f}%` | `{m['dd_pct']:.1f}%` | `{m['ulcer']:.2f}` | `{m['pos_mo_pct']:.1f}%` |"
        )
    (OUT / "RESULTS_nl_dd_control.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not a.no_ledger:
        from research_eval import LEDGER, _git, append_ledger
        commit, dirty = _git()
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        for name, fam, _ in RULES:
            r = results[name]
            append_ledger(LEDGER, dict(
                at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                name=name, family=fam, source="nl_dd_control", plan=PLAN,
                code_sha=sha + name, commit=commit, tool_dirty=dirty, hold=nqe.H_DAYS,
                posthoc=False, trades=n_pos, sharpe=r["metrics"]["sharpe"],
                p=r["paired_p"], q=r["family_q"], dsr=None, status=r["status"],
                flags=[f"DD={r['metrics']['dd_pct']}%", f"ULC={r['metrics']['ulcer']}", f"C2X={r['cost2x_sharpe']}", f"GATES={r['n_gates']}/6"],
            ))
    print(json.dumps(dict(
        parity_err=parity_err,
        base=(base_m["sharpe"], base_m["cagr_pct"], base_m["dd_pct"], base_m["ulcer"]),
        summary={k: (v["metrics"]["sharpe"], v["cost2x_sharpe"], v["metrics"]["cagr_pct"], v["metrics"]["dd_pct"], v["metrics"]["ulcer"], v["paired_p"], v["status"], v["n_gates"]) for k, v in results.items()},
    ), indent=1))


if __name__ == "__main__":
    main()
