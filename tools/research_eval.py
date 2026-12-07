"""One gate for every candidate rule: same simulation, luck controls, robustness, source check, risk card, portfolio contribution, trial ledger, decision.

The decision implements docs/RESEARCH_PROTOCOL.md (2026-10-23, standalone signal). It does not add new acceptance rules; quality problems are reported as flags.
Status: INVALID (fails causality / signal checks), RED, VARYANT (passes but repeats an existing source, so not a new leg), PAPER-IZLEME.
Scope: daily 00:00 UTC decisions, fixed hold in days, BTC / ETH / SOL. Intraday rules are not supported.

Candidates live in tools/candidates.py. Plans must still be committed before results (protocol); this tool does not replace them.
Usage: python tools/research_eval.py OUT_DIR --family big_move_v1 [--only A,B] [--no-ledger] [--ledger PATH] [--draws 2000] [--reps 500]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import big_move_crowd as m  # noqa: E402
import big_move_study as b  # noqa: E402
import exit_sim as xs  # noqa: E402
import market_regime as mr  # noqa: E402
import portfolio_inventory as pi  # noqa: E402
import regime_direction_rules as rd  # noqa: E402
import regime_manager as rm  # noqa: E402

LEDGER = ROOT / "analysis/reports/trial_ledger.jsonl"
_DEFAULT_LEDGER = LEDGER
FORWARD_COLUMNS = ("norm",)  # known only after the hold; signals never see them
ROUND_TRIP = 0.001
BIG = 1.5
MIN_TRADES = 30
P_MAX, Q_MAX, RANDOM_MAX = 0.10, 0.20, 0.10
SAME_CORR, SAME_OVERLAP, F1_CORR = 0.70, 0.70, 0.60
ONE_SIDED = 0.80
F1_SIDE_MAX, PORTFOLIO_P_MAX = 0.60, 0.10
CAPITALS, LOT_MIN_TRADABLE = (200.0, 1000.0), 0.70
COIN_WEIGHT = 1 / 3
PRIOR_TRIALS, PRIOR_TRIAL_SHARPE_STD = 300, 0.53  # analysis/reports/overfit_20261030: realistic N >= 100, 300 is the conservative end; std of 66 logged daily candidates
MIN_LEDGER_FOR_STD = 30


@dataclass(frozen=True)
class Candidate:
    name: str
    signal: Callable[[pd.DataFrame], pd.Series]
    mechanism: str
    source: str
    family: str
    plan: str = ""
    hold: int = 3
    posthoc: bool = False
    params: tuple = ()
    exits: object = None  # exit_sim.Exits for hourly stops / take-profits; None = time exit


# ------------------------------------------------------------------ pure parts
def validate_signal(sig):
    """The signal must be a Series of -1 / 0 / +1 (NaN allowed, read as 0)."""
    v = pd.Series(sig).dropna().unique()
    bad = [x for x in v if x not in (-1.0, 0.0, 1.0)]
    if bad:
        raise ValueError(f"signal values must be -1, 0, +1; got {bad[:5]}")
    return pd.Series(sig)


def causal_ok(fn, frames, idxs):
    """True when the signal at k is the same computed on data ending at k. Returns (ok, first failure)."""
    for s, d in frames.items():
        full = fn(d).reindex(d.index).fillna(0.0).to_numpy()
        for k in idxs:
            if k >= len(d):
                continue
            cut = fn(d.iloc[:k + 1]).reindex(d.index[:k + 1]).fillna(0.0).to_numpy()
            if cut[k] != full[k]:
                return False, dict(coin=s, k=int(k), truncated=float(cut[k]), full=float(full[k]))
    return True, None


def luck_stats(gross, nd, rt=ROUND_TRIP, big=BIG):
    """Trade statistics for arrays of shape (n) or (reps, n). nd = normalised move in the trade's direction."""
    net = np.asarray(gross, float) - rt
    nd = np.asarray(nd, float)
    is_big, wrong = nd >= big, nd <= -big
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(net_bps=net.mean(-1) * 1e4, win=(net > 0).mean(-1), big_right=is_big.mean(-1), big_wrong=wrong.mean(-1),
                    rest_net_bps=(net * ~is_big).sum(-1) / (~is_big).sum(-1) * 1e4,
                    avg_win_bps=(net * (net > 0)).sum(-1) / (net > 0).sum(-1) * 1e4, avg_loss_bps=(net * (net <= 0)).sum(-1) / (net <= 0).sum(-1) * 1e4)


def drop_best(net, k):
    """Mean of the trades left after removing the best k (same on each row of a 2-D array)."""
    return np.sort(np.asarray(net, float), axis=-1)[..., ::-1][..., k:].mean(-1)


def side_permutation_p(side, raw_return, draws, rng):
    """Share of side shuffles (same entries) with a mean signed return at least as high as the real sides. raw_return: unsigned by position."""
    side, raw = np.asarray(side, float), np.asarray(raw_return, float)
    perm = rng.permuted(np.tile(side, (draws, 1)), axis=1)
    return float(np.mean((perm * raw).mean(1) >= (side * raw).mean()))


def source_match(corrs, overlaps, event_refs=("COIL_BREAK", "CROWD_COIL")):
    """Name of the first existing source this candidate repeats, or None.
    Entry overlap counts only against event legs: F1 and TREND_LONG hold a position on most days, so a high same-side share says nothing about them."""
    if corrs.get("F1", 0.0) >= F1_CORR:
        return "F1"
    for k, v in corrs.items():
        if v >= SAME_CORR or (k in event_refs and overlaps.get(k, 0.0) >= SAME_OVERLAP):
            return k
    return None


def decide(r, q):
    """Protocol gates for a standalone signal. r: p, periods (dict of sums), trades, one_sided, posthoc, random_p, same_source."""
    gates = dict(p_mean=r["p"] <= P_MAX, family_q=q <= Q_MAX, periods_nonnegative=all(v >= 0 for v in r["periods"].values()), min_trades=r["trades"] >= MIN_TRADES)
    if r["one_sided"] or r["posthoc"]:
        gates["random_control"] = r["random_p"] <= RANDOM_MAX
    status = "RED" if not all(gates.values()) else ("VARYANT" if r["same_source"] else "PAPER-IZLEME")
    return status, gates


def portfolio_candidate(status, paired_p):
    """Extra portfolio test; it does not change the protocol status. Independence is judged on returns (correlation, via VARYANT), not on sharing F1's side: F1_SIDE_CROWDED is only a warning."""
    return bool(status == "PAPER-IZLEME" and paired_p <= PORTFOLIO_P_MAX)


def flags_for(r):
    out = []
    if r.get("f1_same_side", 0.0) > F1_SIDE_MAX:
        out.append("F1_SIDE_CROWDED")
    if r.get("tradable_200", 1.0) < LOT_MIN_TRADABLE:
        out.append("LOT_BLOCKED")
    if r["random_p"] > RANDOM_MAX:
        out.append("RANDOM_NOT_BEATEN")
    if r["delay1_sharpe"] < 0.6 * r["sharpe"]:
        out.append("DELAY_FRAGILE")
    if r["cost2_sharpe"] < 0.7 * r["sharpe"]:
        out.append("COST_FRAGILE")
    if r["ex_top20_sum_pct"] < 0:
        out.append("CONCENTRATED")
    if r["test_sharpe"] < 0.5:
        out.append("RECENT_WEAK")
    if r["skew"] < 0:
        out.append("NEG_SKEW")
    if r["dsr"] < 0.5:
        out.append("LOW_DSR")
    if r["same_source"]:
        out.append(f"SAME_SOURCE:{r['same_source']}")
    return out


def factor_exposures(y, F, nw_ols, lags=10):
    """Daily net regressed on factor returns with Newey-West errors. Rows with a missing factor are dropped."""
    d = pd.concat([pd.Series(y, name="_y"), F], axis=1).dropna()
    coef, t = nw_ols(d["_y"].to_numpy(), d[list(F.columns)].to_numpy(), lags)
    fit = np.column_stack([np.ones(len(d)), d[list(F.columns)].to_numpy()]) @ coef
    r2 = 1 - ((d["_y"].to_numpy() - fit) ** 2).sum() / ((d["_y"] - d["_y"].mean()) ** 2).sum()
    return dict(alpha_annual_pct=round(float(coef[0]) * 365 * 100, 2), alpha_t=round(float(t[0]), 2), r2=round(float(r2), 3), betas={c: dict(beta=round(float(coef[i + 1]), 3), t=round(float(t[i + 1]), 2)) for i, c in enumerate(F.columns)})


def stress_tail(x, refs, market, stress_sigma=2.0, tail=0.05):
    """Correlation on market stress days, overlap of the worst days with each reference, mean on the market's worst and best days."""
    rvol = market.rolling(30, min_periods=20).std().shift(1)
    stress = (market.abs() >= stress_sigma * rvol).to_numpy()
    worst_x = (x <= x.quantile(tail)).to_numpy()
    crash, rally = (market <= market.quantile(tail)).to_numpy(), (market >= market.quantile(1 - tail)).to_numpy()
    out = dict(stress_days=int(stress.sum()), mean_on_crash_pct=round(float(x[crash].mean()) * 100, 3), mean_on_rally_pct=round(float(x[rally].mean()) * 100, 3), corr_stress={}, tail_overlap={})
    for k in refs:
        y = refs[k]
        out["corr_stress"][k] = round(float(x[stress].corr(y[stress])), 2)
        w = (y <= y.quantile(tail)).to_numpy()
        out["tail_overlap"][k] = round(float((worst_x & w).sum() / worst_x.sum()), 2)
    return out


def lot_weights(w, close, entries, hold, coin, equity, target_qty, coin_weight=COIN_WEIGHT):
    """Daily weights after lot limits at a fixed account size. Returns (weights, tradable entries). w is the unconstrained weight before the coin weight."""
    out, ok = np.zeros(len(w)), 0
    v, c = np.asarray(w, float), np.asarray(close, float)
    for i in entries:
        q = target_qty(v[i] * coin_weight, equity, c[i], coin) if v[i] else 0.0
        if q:
            ok += 1
            out[i:i + hold] = q * c[i] / equity / coin_weight
    return out, ok


def code_sha(c):
    extra = repr(c.exits) if c.exits is not None else ""  # no suffix without exits, so earlier ledger rows keep their identity
    return hashlib.sha256((inspect.getsource(c.signal) + repr(c.params) + str(c.hold) + extra).encode()).hexdigest()[:16]


def read_ledger(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _is_valid_number(value) -> bool:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return False
    return math.isfinite(float(value))


def _numeric_ledger_sharpes(ledger_path) -> list[float]:
    if ledger_path is None:
        return []
    vals: list[float] = []
    for row in read_ledger(ledger_path):
        if not isinstance(row, dict):
            continue
        raw = row.get("sharpe")
        if _is_valid_number(raw):
            vals.append(float(raw))
    return vals


def compute_global_dsr(
    returns,
    ledger_path: Path | str | None = LEDGER,
    pre_ledger: int = PRIOR_TRIALS,
    ann: float = 365.0,
) -> dict:
    """Compute Bailey & Lopez de Prado (2014) PSR and Global DSR for a per-period return series.

    Uses standard zero-skill null variance ``V_sr = 1 / T`` at ``n_trials_total`` for ``dsr``
    (deterministic, scale-invariant, and immune to small-sample overlay outliers), and also reports
    ``dsr_empirical`` using cross-sectional ledger variance when at least 2 numeric Sharpe rows exist.
    Returns ``dsr=0.0, psr=0.0`` cleanly when ``returns`` has zero variance or fewer than 4 finite observations.
    """
    import global_dsr_audit as gda

    ann_f = float(ann)
    if ann_f <= 0.0 or not math.isfinite(ann_f):
        raise ValueError(f"ann must be finite and > 0; got {ann}")

    resolved_ledger = LEDGER if ledger_path is _DEFAULT_LEDGER else ledger_path
    sharpes = _numeric_ledger_sharpes(resolved_ledger)
    n_ledger_trials = len(sharpes)
    n_trials_total = max(1, n_ledger_trials + int(pre_ledger))
    v_emp = (
        float(np.var(np.asarray([s / math.sqrt(ann_f) for s in sharpes], dtype=float), ddof=1))
        if n_ledger_trials >= 2
        else None
    )

    if returns is None:
        arr = np.empty(0, dtype=float)
    else:
        raw = np.asarray(
            list(returns) if not isinstance(returns, (np.ndarray, pd.Series)) else returns,
            dtype=float,
        ).ravel()
        arr = raw[~np.isnan(raw)]

    finite_ok = bool(np.all(np.isfinite(arr)))
    n_obs = int(len(arr)) if finite_ok else int(np.sum(np.isfinite(arr)))
    emax_z = float(gda.expected_max_sr_z(n_trials_total))
    sr_0_emp_ann = float(math.sqrt(v_emp * ann_f) * emax_z) if v_emp is not None else None

    def _zero_result() -> dict:
        sr_0_ann = float(math.sqrt((1.0 / n_obs) * ann_f) * emax_z) if n_obs >= 1 else 0.0
        return {
            "n_obs": n_obs,
            "n_ledger_trials": n_ledger_trials,
            "pre_ledger": int(pre_ledger),
            "n_trials_total": n_trials_total,
            "ann": ann_f,
            "sr_hat": 0.0,
            "sr_ann": 0.0,
            "g3": 0.0,
            "g4": 3.0,
            "se_sr": 0.0,
            "expected_max_z": emax_z,
            "psr": 0.0,
            "dsr": 0.0,
            "sr_0_ann": sr_0_ann,
            "v_sr": float(1.0 / n_obs) if n_obs >= 1 else 0.0,
            "dsr_empirical": 0.0 if v_emp is not None else None,
            "sr_0_empirical_ann": sr_0_emp_ann,
            "v_sr_empirical": v_emp,
            "min_trl_95": None,
        }

    if not finite_ok or n_obs < 4 or float(np.ptp(arr)) <= 0.0 or float(np.std(arr, ddof=1)) <= 0.0:
        return _zero_result()

    try:
        res_null = gda.compute_dsr(arr, n_trials=n_trials_total, sr_var=1.0 / n_obs, ann=ann_f)
        res_emp = (
            gda.compute_dsr(arr, n_trials=n_trials_total, sr_var=v_emp, ann=ann_f)
            if v_emp is not None
            else None
        )
    except ValueError:
        return _zero_result()

    return {
        "n_obs": int(res_null["n_obs"]),
        "n_ledger_trials": n_ledger_trials,
        "pre_ledger": int(pre_ledger),
        "n_trials_total": n_trials_total,
        "ann": ann_f,
        "sr_hat": float(res_null["sr_hat"]),
        "sr_ann": float(res_null["sr_ann"]),
        "g3": float(res_null["g3"]),
        "g4": float(res_null["g4"]),
        "se_sr": float(res_null["se_sr"]),
        "expected_max_z": float(res_null["expected_max_z"]),
        "psr": float(res_null["psr"]),
        "dsr": float(res_null["dsr"]),
        "sr_0_ann": float(res_null["sr_0_ann"]),
        "v_sr": float(res_null["sr_var"]),
        "dsr_empirical": float(res_emp["dsr"]) if res_emp is not None else None,
        "sr_0_empirical_ann": float(res_emp["sr_0_ann"]) if res_emp is not None else None,
        "v_sr_empirical": v_emp,
        "min_trl_95": res_null["min_trl_95"],
    }


def append_ledger(path, row, strict_dsr: bool = False):
    """Append-only; a trial with the same name, code and plan is not counted twice. Returns True when written."""
    if strict_dsr and not _is_valid_number(row.get("dsr")):
        raise ValueError("append_ledger(strict_dsr=True) requires a finite numeric 'dsr'")
    rows = read_ledger(path)
    if any((x["name"], x["code_sha"], x["plan"]) == (row["name"], row["code_sha"], row["plan"]) for x in rows):
        return False
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def trial_counts(rows):
    """(number of trials, std of annual Sharpe across trials) including the pre-ledger estimate."""
    sh = [x["sharpe"] for x in rows if x.get("sharpe") is not None]
    return PRIOR_TRIALS + len(rows), float(np.std(sh, ddof=1)) if len(sh) >= MIN_LEDGER_FOR_STD else PRIOR_TRIAL_SHARPE_STD


@contextmanager
def scaled_costs(ce, mult):
    a, b_ = ce.MAKER, ce.FALLBACK
    ce.MAKER, ce.FALLBACK = a * mult, b_ * mult
    try:
        yield
    finally:
        ce.MAKER, ce.FALLBACK = a, b_


def _git():
    run = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return run("rev-parse", "--short", "HEAD"), bool(run("status", "--porcelain", "--", "tools/research_eval.py", "tools/candidates.py"))


def _clean(o):
    return o.item() if hasattr(o, "item") else str(o)


# ------------------------------------------------------------------ simulation context
class Ctx:
    REF_SIGNALS = (("COIL_BREAK", b.coil_break), ("CROWD_COIL", m.crowd_coil))

    def __init__(self, draws=2000, reps=500, seed=20261109):
        import crowd_context_all as ca
        import crowd_economics as ce
        import crowd_serious20 as s20
        import crowd_stack_robust as sr
        import research_core as rc
        self.ca, self.ce, self.s20, self.sr, self.rc, self.draws, self.reps = ca, ce, s20, sr, rc, draws, reps
        self.costs = rc.use_costs("REAL_USDT_BNB")
        self.lab = rc.lab()
        self.days = self.lab.days
        self.rng = np.random.default_rng(seed)
        self.P = m.add_crowd(b.panel(self.lab, ca), self.lab)
        self.frames = {s: d.drop(columns=list(FORWARD_COLUMNS)) for s, d in self.P.items()}
        self.sl = rc.sleeves()
        self.mask = (self.sl.index >= rc.SEL0) & (self.sl.index < rc.END)
        mk = pd.concat([self.lab.fr[s]["close"].reindex(self.days).pct_change(fill_method=None) for s in ("BTC", "ETH", "SOL")], axis=1).mean(axis=1).shift(-1)
        self.market = mk.reindex(self.sl.index).fillna(0.0)
        btc = self.lab.fr["BTC"]
        self.reg = rm.regime_labels(btc["tsmom"].reindex(self.days), b.trailing_pct(btc["rv7_rv90"].reindex(self.days))).reindex(self.sl.index)
        for s, d in self.frames.items():
            d["cell"] = self.reg.reindex(d.index).fillna("NA")  # BTC trend x volatility label known at the decision
        self._cand = {}
        rets = {s: self.lab.fr[s]["close"].reindex(self.days).pct_change(fill_method=None).shift(-1) for s in self.P}
        trend = pd.concat([rets[s] * np.sign(rd.tsmom(self.frames[s])) for s in self.P], axis=1).mean(axis=1)
        rv = self.market.rolling(7, min_periods=5).std()
        self.factors = pd.DataFrame(dict(MARKET=self.market, TREND=trend.reindex(self.sl.index), VOL_CHANGE=np.log(rv.where(rv > 0)).diff()))[self.mask]
        import money_flow as mf
        cl = pd.DataFrame({s: self.lab.fr[s]["close"].reindex(self.days) for s in self.P})
        kl = {s: mf.kl(ca.REFSNAP / f"historical/{s}USDT_1h.parquet", self.lab.grid)[0] for s in self.P}
        qv = sum(kl[s]["quote_volume"].astype(float).rolling(24, min_periods=24).sum().reindex(self.days) for s in self.P)
        self.dims = mr.dimensions(cl["BTC"], btc["tsmom"].reindex(self.days), cl.pct_change(fill_method=None), qv, mr.load_iv()).reindex(self.sl.index)
        self.ohlc = {s: {k: kl[s][k].astype(float).to_numpy() for k in ("open", "high", "low", "close")} for s in self.P}
        self._exit_cache = {}
        self._grid_pos = {s: self.lab.grid.get_indexer(self.P[s].index) for s in self.P}
        self.ref_net = dict(F1=self.sl["CROWD_F1"], TREND_LONG=self.sl["TREND_LONG"])
        self.ref_set = {"F1": self._daily_sides({s: self.lab.w[s].where(self.lab.fr[s]["z24"].reindex(self.days).abs() >= 0.75, 0.0) for s in ca.REF}),
                        "TREND_LONG": self._daily_sides({s: self.lab.fr[s]["tsmom"].reindex(self.days).clip(lower=0) for s in ca.REF})}
        for k, fn in self.REF_SIGNALS:
            x = self.run(fn, 3)
            self.ref_net[k] = x["net"].reindex(self.sl.index).fillna(0.0)
            self.ref_set[k] = {(q["coin"], q["t"], q["side"]) for q in x["rows"]}

    def _daily_sides(self, W):
        return {(s, t, float(np.sign(v))) for s, w in W.items() for t, v in w.dropna().items() if v != 0}

    def book(self, W, mode):
        rc, parts = self.rc, []
        for s in self.ca.REF:
            n, _, _ = self.ce.coin_book(self.lab.fr[s], W[s], pd.Series(1 / 3, index=self.days), mode, self.lab.wins.get(s) if mode == "maker" else None)
            x = self.s20.win(n, self.sr.START, self.sr.END)
            parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    def _exit_trade(self, s, i, side, hold, exits):
        """Exit of one trade entered at the close of day i. Cached: random-entry controls reuse it."""
        key = (s, i, side, hold, exits)
        if key not in self._exit_cache:
            g = self._grid_pos[s][i]
            k_ = self.ohlc[s]
            a_, z = g + 1, g + 1 + hold * 24
            c0 = k_["close"][g]
            sg = float(self.P[s]["sig"].iloc[i])
            k, px, why = xs.exit_path(k_["open"][a_:z], k_["high"][a_:z], k_["low"][a_:z], k_["close"][a_:z], c0, side, *xs.distances(exits, sg))
            self._exit_cache[key] = dict(g=g, k=k, px=float(px), why=why, gross=side * (float(px) / c0 - 1), nd=np.log1p(side * (float(px) / c0 - 1)) / (sg * math.sqrt(hold)))
        return self._exit_cache[key]

    def _exit_book(self, entries, hold, exits, cost_mult):
        """Daily net of trades with hourly exits. Entries pay the taker-side cost, stops add slippage, take-profits are limit orders."""
        rc, parts = self.rc, []
        for s in self.ca.REF:
            f = self.lab.fr[s]
            cl, fund, r = f["close"].to_numpy(), f["fund_hourly"].reindex(self.lab.grid).fillna(0.0).to_numpy(), np.zeros(len(self.lab.grid))
            cl = self.ohlc[s]["close"]
            for i, side, size in entries[s]:
                e = self._exit_trade(s, i, side, hold, exits)
                g, k = e["g"], e["k"]
                pos = side * size * COIN_WEIGHT
                bars = xs.bar_returns(cl[g + 1:g + 2 + k], cl[g], side, k, e["px"])
                r[g + 1:g + 2 + k] += abs(pos) * bars - pos * fund[g + 1:g + 2 + k]
                r[g + 1] -= abs(pos) * self.ce.FALLBACK * cost_mult
                r[g + 1 + k] -= abs(pos) * xs.exit_cost(e["why"], self.ce.MAKER * cost_mult, self.ce.FALLBACK * cost_mult)
            n = pd.Series(r, index=self.lab.grid)
            x = self.s20.win(n.groupby(n.index.floor("D")).sum(), self.sr.START, self.sr.END)
            parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    def run(self, fn, hold, delay=0, mode="maker", cost_mult=1.0, exits=None):
        rc, W, rows, entries = self.rc, {}, [], {}
        for s, d in self.frames.items():
            full = self.P[s]
            sig = validate_signal(fn(d)).reindex(d.index).fillna(0.0).shift(delay).fillna(0.0)
            W[s], ent = b.weights(sig, d["size"], hold)
            c, nrm = full["c"].to_numpy(), b.forward_norm(full["c"], full["sig"], hold).to_numpy()
            entries[s] = []
            for i in ent:
                t = d.index[i]
                if exits is not None and i + hold < len(c) and np.isfinite(d["size"].iloc[i]):
                    entries[s].append((i, float(sig.iloc[i]), float(d["size"].iloc[i])))
                if rc.SEL0 <= t < rc.END and i + hold < len(c) and np.isfinite(nrm[i]):
                    side = float(sig.iloc[i])
                    if exits is None:
                        rows.append(dict(coin=s, i=i, t=t, side=side, gross=side * (c[i + hold] / c[i] - 1), nd=side * nrm[i]))
                    else:
                        e = self._exit_trade(s, i, side, hold, exits)
                        rows.append(dict(coin=s, i=i, t=t, side=side, gross=e["gross"], nd=e["nd"]))
        if exits is not None:
            return dict(net=self._exit_book(entries, hold, exits, cost_mult), rows=rows)
        with scaled_costs(self.ce, cost_mult):
            net = self.book(W, mode)
        return dict(net=net, rows=rows)

    def lot_check(self, fn, hold, exits=None):
        """Sharpe and share of tradable entries at real account sizes, with the lot rule of tools/crowd_paper_lots.py (Binance filters of 2026-11-09). With hourly exits only the tradable share is reported."""
        import crowd_paper_lots as lots
        rc, out = self.rc, {}
        for cap in CAPITALS:
            W, tot, ok = {}, 0, 0
            for s, d in self.frames.items():
                sig = validate_signal(fn(d)).reindex(d.index).fillna(0.0)
                w, ent = b.weights(sig, d["size"], hold)
                ent = [i for i in ent if rc.SEL0 <= d.index[i] < rc.END]
                v, n = lot_weights(w.to_numpy(), d["c"].to_numpy(), ent, hold, s, cap, lots.target_qty)
                W[s] = pd.Series(v, index=d.index)
                tot, ok = tot + len(ent), ok + n
            out[str(int(cap))] = dict(tradable_share=round(ok / tot, 3) if tot else None, sharpe=None if exits is not None else round(rc.sharpe(self.book(W, "maker").reindex(self.sl.index).fillna(0.0)[self.mask]), 2))
        return out

    def candidates_for(self, hold):
        if hold not in self._cand:
            rc, out = self.rc, {}
            for s, d in self.P.items():
                n = b.forward_norm(d["c"], d["sig"], hold).to_numpy()
                ok = (d.index >= rc.SEL0) & (d.index < rc.END) & np.isfinite(n)
                ok[-hold:] = False
                ix = pd.Series(np.flatnonzero(ok), index=d.index[ok])
                out[s] = dict(month={p: g.to_numpy() for p, g in ix.groupby(ix.index.tz_localize(None).to_period("M"))}, c=d["c"].to_numpy(), n=n)
            self._cand[hold] = out
        return self._cand[hold]

    def luck(self, rows, hold, exits=None):
        """Same coin, month and side random entries (with the same exits); side permutation; drop-best comparison."""
        cand = self.candidates_for(hold)
        n = len(rows)
        gross = np.array([q["gross"] for q in rows])
        nd = np.array([q["nd"] for q in rows])
        act = luck_stats(gross, nd)
        Rg, Rn = np.zeros((self.reps, n)), np.zeros((self.reps, n))
        for j, q in enumerate(rows):
            c = cand[q["coin"]]
            pool = c["month"][q["t"].tz_localize(None).to_period("M")]
            ix = pool[self.rng.integers(len(pool), size=self.reps)]
            if exits is None:
                Rg[:, j], Rn[:, j] = q["side"] * (c["c"][ix + hold] / c["c"][ix] - 1), q["side"] * c["n"][ix]
            else:
                e = {int(v): self._exit_trade(q["coin"], int(v), q["side"], hold, exits) for v in np.unique(ix)}
                Rg[:, j], Rn[:, j] = [e[int(v)]["gross"] for v in ix], [e[int(v)]["nd"] for v in ix]
        sim = luck_stats(Rg, Rn)
        out = {k: dict(actual=round(float(act[k]), 3), random=round(float(np.nanmean(sim[k])), 3), p=round(float(np.mean(sim[k] >= act[k])), 4)) for k in act}
        side = np.array([q["side"] for q in rows])
        out["side_permutation_p"] = round(side_permutation_p(side, side * gross, self.draws, self.rng), 4)
        out["drop_best"] = {str(k): dict(actual=round(float(drop_best(gross - ROUND_TRIP, k)) * 1e4, 1), random=round(float(np.mean(drop_best(Rg - ROUND_TRIP, k))) * 1e4, 1)) for k in (3, 5, 10, 20) if k < n}
        return out

    def evaluate(self, c, n_trials, trial_std, ledger_path=_DEFAULT_LEDGER):
        rc = self.rc
        idxs = np.linspace(400, len(self.days) - 2, 25).astype(int)
        ok, fail = causal_ok(c.signal, self.frames, idxs)
        if not ok:
            return dict(name=c.name, status="INVALID", reason="lookahead", detail=fail)
        base = self.run(c.signal, c.hold, exits=c.exits)
        x, rows = base["net"], base["rows"]
        if not rows:
            return dict(name=c.name, status="INVALID", reason="no trades")
        full = x.reindex(self.sl.index).fillna(0.0)[self.mask]
        rc_, H1, H2, TEST = rc, (full.index < rc.HALF), ((full.index >= rc.HALF) & (full.index < rc.SEL1)), (full.index >= rc.SEL1)
        s = lambda y: round(rc_.sharpe(y), 2)  # noqa: E731
        sides = np.array([q["side"] for q in rows])
        rep = self.series_report(full, c.name, [q["t"] for q in rows], n_trials, trial_std, keys={(q["coin"], q["t"], q["side"]) for q in rows}, ledger_path=ledger_path)
        lk = self.luck(rows, c.hold, c.exits)
        rob = dict(sharpe=s(full), taker=s(self.run(c.signal, c.hold, mode="taker", exits=c.exits)["net"]), cost2=s(self.run(c.signal, c.hold, cost_mult=2.0, exits=c.exits)["net"]))
        for d_ in (1, 2):
            v = self.run(c.signal, c.hold, delay=d_, exits=c.exits)["net"].reindex(full.index).fillna(0.0)
            rob[f"delay{d_}"] = dict(sharpe=s(v), half1=s(v[H1]), half2=s(v[H2]), test=s(v[TEST]))
        return dict(name=c.name, family=c.family, plan=c.plan, source=c.source, mechanism=c.mechanism, hold=c.hold, posthoc=c.posthoc, code_sha=code_sha(c), net=full, exits=repr(c.exits),
                    trades=len(rows), long_share=round(float(np.mean(sides > 0)), 3), one_sided=bool(max(np.mean(sides > 0), np.mean(sides < 0)) > ONE_SIDED), robustness=rob, luck=lk, lots=self.lot_check(c.signal, c.hold, c.exits), **rep)

    def series_report(self, full, name, trade_times, n_trials, trial_std, keys=None, ledger_path=_DEFAULT_LEDGER):
        """Everything that needs only a daily net series: periods, risk card, source check, portfolio, regimes, exposures, stress, DSR."""
        rc = self.rc
        H1, H2, TEST = (full.index < rc.HALF), ((full.index >= rc.HALF) & (full.index < rc.SEL1)), (full.index >= rc.SEL1)
        s = lambda y: round(rc.sharpe(y), 2)  # noqa: E731
        periods = dict(half1=float(full[H1].sum()) * 100, half2=float(full[H2].sum()) * 100, test=float(full[TEST].sum()) * 100)
        sel = full.index < rc.SEL1
        cor, tcor, ov = {}, {}, {}
        for k, y in self.ref_net.items():
            if k == name:
                continue
            yy = y.reindex(full.index).fillna(0.0)
            cor[k], tcor[k] = round(float(full[sel].corr(yy[sel])), 2), round(float(full[TEST].corr(yy[TEST])), 2)
            if keys:
                ov[k] = round(len(keys & self.ref_set[k]) / len(keys), 3)
        refs = pd.DataFrame({k: v.reindex(full.index).fillna(0.0) for k, v in self.ref_net.items() if k != name})
        Y = pd.DataFrame(dict(F1=self.sl["CROWD_F1"], TREND=self.sl["TREND_LONG"]))[self.mask].assign(CAND=full)
        selm = Y.index < rc.SEL1
        B = rc.combine(Y, ("F1", "TREND"), selm)
        from gate_reeval import paired_gain
        if float(full[selm].std()) > 0.0:
            A = rc.combine(Y, ("F1", "TREND", "CAND"), selm, scale_to=B)
            contrib = dict(base=(s(B[selm]), s(B[TEST])), with_candidate=(s(A[selm]), s(A[TEST])), paired=paired_gain(B.to_numpy(), A.to_numpy()), effective_bets=dict(without=round(pi.effective_bets(refs.corr()), 2), with_candidate=round(pi.effective_bets(refs.assign(CAND=full).corr()), 2)))
            contribution = rc.contribution(full.reindex(self.sl.index).fillna(0.0), self.sl)
        else:
            contrib = dict(base=(s(B[selm]), s(B[TEST])), with_candidate=(s(B[selm]), s(B[TEST])), paired=paired_gain(B.to_numpy(), B.to_numpy()), effective_bets=dict(without=round(pi.effective_bets(refs.corr()), 2), with_candidate=round(pi.effective_bets(refs.corr()), 2)))
            contribution = {"status": "NOT_ESTIMABLE_ZERO_SELECTION_VOLATILITY"}
        reg = self.reg[self.mask].reindex(full.index)
        tt = pd.DatetimeIndex(trade_times)
        cells = {cl: dict(days=int((reg == cl).sum()), sum_pct=round(float(full[(reg == cl).to_numpy()].sum()) * 100, 2), sharpe=s(full[(reg == cl).to_numpy()]) if (reg == cl).sum() > 20 and full[(reg == cl).to_numpy()].std() > 0 else None, trades=int(sum(self.reg.get(t, "NA") == cl for t in tt))) for cl in rm.CELLS}
        gdsr = compute_global_dsr(full, ledger_path=ledger_path)
        return dict(p=round(b.p_mean_le_zero(full, self.draws, self.rng), 4), periods={k: round(v, 2) for k, v in periods.items()}, period_sharpe=dict(half1=s(full[H1]), half2=s(full[H2]), test=s(full[TEST])), risk=pi.profile(full, self.market[self.mask], rc),
                    source_check=dict(corr_selection=cor, corr_test=tcor, entry_overlap=ov, same_source=source_match(cor, ov)), portfolio=contrib, regime=cells, regime_dimensions={k: mr.regime_table(full, self.dims[k][self.mask], list(trade_times)) for k in self.dims.columns},
                    exposures=factor_exposures(full, self.factors, rc.nw_ols), stress=stress_tail(full, refs, self.market[self.mask].reindex(full.index)), trial_count=n_trials, trial_sharpe_std=round(trial_std, 3),
                    dsr=float(gdsr["dsr"]), psr=float(gdsr["psr"]), dsr_empirical=gdsr["dsr_empirical"], n_trials_total=int(gdsr["n_trials_total"]), n_ledger_trials=int(gdsr["n_ledger_trials"]), sr_0_ann=float(gdsr["sr_0_ann"]), sr_0_empirical_ann=gdsr["sr_0_empirical_ann"],
                    contribution=contribution)

    def evaluate_series(self, name, net, trades, trial_times=(), n_trials=None, trial_std=None, q=0.0):
        """Gate for rules that are not one-leg daily trades (two-leg carry, later intraday): daily net already built by its own simulator. No side-based luck control exists for them."""
        led = trial_counts(read_ledger(LEDGER))
        full = pd.Series(net).reindex(self.sl.index).fillna(0.0)[self.mask]
        rep = self.series_report(full, name, list(trial_times), n_trials or led[0], trial_std if trial_std is not None else led[1])
        gdsr = compute_global_dsr(full, ledger_path=LEDGER)
        rep.update(
            dsr=float(gdsr["dsr"]),
            psr=float(gdsr["psr"]),
            dsr_empirical=gdsr["dsr_empirical"],
            n_trials_total=int(gdsr["n_trials_total"]),
            n_ledger_trials=int(gdsr["n_ledger_trials"]),
            sr_0_ann=float(gdsr["sr_0_ann"]),
            sr_0_empirical_ann=gdsr["sr_0_empirical_ann"],
        )
        status, gates = decide(dict(p=rep["p"], periods=rep["periods"], trades=trades, one_sided=False, posthoc=False, random_p=0.0, same_source=rep["source_check"]["same_source"]), q)
        return dict(name=name, status=status, gates=gates, trades=trades, **rep)


def summarise(r, q):
    a = dict(p=r["p"], periods=r["periods"], trades=r["trades"], one_sided=r["one_sided"], posthoc=r["posthoc"], random_p=r["luck"]["net_bps"]["p"], same_source=r["source_check"]["same_source"])
    status, gates = decide(a, q)
    fl = flags_for(dict(random_p=a["random_p"], delay1_sharpe=r["robustness"]["delay1"]["sharpe"], cost2_sharpe=r["robustness"]["cost2"], sharpe=r["robustness"]["sharpe"], ex_top20_sum_pct=r["risk"]["ex_top20_sum_pct"], test_sharpe=r["period_sharpe"]["test"], skew=r["risk"]["skew"], dsr=r["dsr"], same_source=a["same_source"], f1_same_side=r["source_check"]["entry_overlap"].get("F1", 0.0), tradable_200=r["lots"]["200"]["tradable_share"] or 0.0))
    r.update(q=round(q, 4), status=status, gates=gates, flags=fl, portfolio_candidate=portfolio_candidate(status, r["portfolio"]["paired"]["p_gain_le_0"]))
    return r


def markdown(family, results):
    L = [f"# Aday değerlendirme: {family}", "", "`tools/research_eval.py` çıktısı. Karar kuralları `docs/RESEARCH_PROTOCOL.md`; bayraklar karar değil uyarıdır.", "",
         "| aday | karar | işlem | Sharpe | taker / maliyet×2 | 1 gün gecikme | half1 / half2 / test % | P | q | rastgele p | DSR | etkin bahis | bayraklar |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["status"] == "INVALID":
            L.append(f"| {r['name']} | INVALID ({r['reason']}) | | | | | | | | | | | |")
            continue
        p, rb = r["periods"], r["robustness"]
        eb = r["portfolio"]["effective_bets"]
        L.append(f"| {r['name']} | **{r['status']}** | {r['trades']} | {rb['sharpe']} | {rb['taker']} / {rb['cost2']} | {rb['delay1']['sharpe']} | {p['half1']} / {p['half2']} / {p['test']} | {r['p']} | {r['q']} | {r['luck']['net_bps']['p']} | {r['dsr']} | {eb['without']} → {eb['with_candidate']} | {', '.join(r['flags']) or '—'} |")
    for r in results:
        if r["status"] == "INVALID":
            continue
        k, sc, pf = r["luck"], r["source_check"], r["portfolio"]
        L += ["", f"## {r['name']}", f"Mekanizma: {r['mechanism']} Kaynak: `{r['source']}`. Plan: {r['plan'] or '—'}. Kod: `{r['code_sha']}`.", "",
              f"- Şans: net {k['net_bps']['actual']} / rastgele {k['net_bps']['random']} bps (p {k['net_bps']['p']}); büyük doğru {k['big_right']['actual']} / {k['big_right']['random']} (p {k['big_right']['p']}); kalan {k['rest_net_bps']['actual']} / {k['rest_net_bps']['random']} bps; yön karıştırma p {k['side_permutation_p']}.",
              f"- En iyi işlemler çıkınca (net / rastgele bps): {k['drop_best']}.", f"- Kaynak: korelasyon {sc['corr_selection']}, test {sc['corr_test']}, giriş örtüşmesi {sc['entry_overlap']}, aynı kaynak: {sc['same_source']}.",
              f"- Portföy (F1 + TREND_LONG, seçim / test): {pf['base']} → {pf['with_candidate']}; eşleştirilmiş kazanç {pf['paired']}.", f"- Risk: {r['risk']}.", f"- Rejim: {r['regime']}.", f"- Rejim boyutları: {r['regime_dimensions']}.", f"- Faktör maruziyeti: {r['exposures']}.", f"- Stres ve kuyruk: {r['stress']}.", f"- Lot (hesap boyu): {r['lots']}."]
    return "\n".join(L) + "\n"


def overlay_paired_gain(baseline, variant):
    """Date-paired confidence intervals at the original portfolio allocation."""
    from gate_reeval import blocks

    base, candidate = baseline.to_numpy(), variant.to_numpy()
    rng = np.random.default_rng(7)
    delta = candidate - base
    indices = np.asarray([blocks(len(base), rng) for _ in range(2000)])
    net_samples = delta[indices].sum(axis=1) * 100
    base_paths, candidate_paths = base[indices], candidate[indices]

    def sharpe_paths(paths):
        sigma = paths.std(axis=1, ddof=1)
        return np.divide(paths.mean(axis=1) * math.sqrt(365), sigma,
                         out=np.zeros_like(sigma), where=sigma > 0)

    def confidence(gain, samples):
        return dict(gain=float(gain), ci90=np.quantile(samples, [.05, .95]).tolist(),
                    p_gain_le_0=float(np.mean(samples <= 0)))

    return dict(net_pct_points=confidence(delta.sum() * 100, net_samples),
                sharpe=confidence((sharpe_paths(candidate[None, :]) - sharpe_paths(base[None, :]))[0],
                                  sharpe_paths(candidate_paths) - sharpe_paths(base_paths)))


def _overlay_episodes(symbol, baseline, gated, gross_price):
    side = np.sign(baseline)
    changes = side.ne(side.shift(fill_value=0))
    boundaries = baseline.index.to_series()[changes]
    ends = boundaries.shift(-1)
    episode = baseline.index.to_series().where(changes).ffill()
    # The price increment at the midnight close still belongs to the prior target.
    decision = (gross_price.index - pd.Timedelta(hours=1)).floor("D")
    gross_by_episode = gross_price.groupby(episode.reindex(decision).to_numpy()).sum()
    return [dict(coin=symbol, start=t.isoformat(),
                 end=ends[t].isoformat() if pd.notna(ends[t]) else None,
                 side=int(side[t]), verdict=gated.at[t, "episode_verdict"],
                 gross_price_bps=float(gross_by_episode.get(t, 0.0) * 10_000))
            for t in gated.index[gated["episode_start"]]]


def _overlay_window(series, episodes, start, end):
    net_bps = series.loc[(series.index >= start) & (series.index < end)] * 10_000
    increments = np.r_[0.0, net_bps.to_numpy()].cumsum()
    return dict(return_basis="unlevered_fixed_notional_bps",
                trade_count=sum(row["verdict"] == "accepted" and row["end"] is not None and
                                start <= pd.Timestamp(row["start"]) and pd.Timestamp(row["end"]) < end
                                for row in episodes),
                net_bps=float(net_bps.sum()), gross_winner_bps=float(net_bps.clip(lower=0).sum()),
                gross_loser_bps=float(net_bps.clip(upper=0).sum()),
                max_dd_bps=float((np.maximum.accumulate(increments) - increments).max()))


def evaluate_crowd_entry_overlay(plan):
    """Evaluate the registered F1 entry overlay on the canonical daily target book."""
    import crowd_context_all as ca
    import crowd_economics as ce
    import research_core as rc
    from crowd_entry_overlay import gate_episodes, price_rejection

    profile = plan["execution"]["profile_id"]
    costs = rc.use_costs(profile)
    context = rc.lab()
    portfolio = rc.crowd(0.75, profile)
    allocation = pd.Series(COIN_WEIGHT, index=context.days)
    daily, episodes = {}, []
    train_end = pd.Timestamp(plan["split"]["train_end"])
    begin = pd.Timestamp(plan["split"]["evaluation_start"])
    end = pd.Timestamp(plan["scope"]["end"])
    window = pd.date_range(begin, end, freq="D", inclusive="left")
    for symbol in ca.REF:
        frame = context.fr[symbol]
        original = rc.crowd_targets(symbol)
        if original.loc[original.index < train_end].ne(0).any():
            raise ValueError("registered warm-up unexpectedly contains nonzero F1 targets")
        path = ca.REFSNAP / f"historical/{symbol}USDT_1h.parquet"
        ohlc = pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close"])
        ohlc.index = pd.to_datetime(ohlc.pop("timestamp"), utc=True) + pd.Timedelta(hours=1)
        # Read the source before grid reindexing so duplicate source bars cannot qualify as complete days.
        gated = gate_episodes(original, price_rejection(ohlc))
        books = {}
        for name, targets in (("base", original), ("overlay", gated["weight"])):
            net, exposure, turnover, hourly = ce.coin_book(frame, targets, allocation, "maker",
                                                            context.wins[symbol], components=True)
            cash = hourly.drop(columns="held_weight").groupby(hourly.index.floor("D")).sum()
            cash["exposure"], cash["turnover"], cash["net"] = exposure, turnover, net
            np.testing.assert_allclose(net, cash["gross_price_pnl"] + cash["funding_pnl"] - cash["fee"] -
                                       cash["slippage"], atol=1e-12, rtol=0)
            books[name] = cash
            if name == "base":
                window_gross = hourly["gross_price_pnl"].where(hourly.index.floor("D").isin(window), 0.0)
                episodes.extend(_overlay_episodes(symbol, original, gated, window_gross))
        daily[symbol] = pd.concat(books, axis=1).reindex(portfolio.index)

    totals = sum(daily.values())
    base, variant = totals["base"]["net"], totals["overlay"]["net"]
    np.testing.assert_array_equal(base.to_numpy(), portfolio.to_numpy(), err_msg="unfiltered F1 parity")
    if not window.isin(base.index).all() or context.grid[-1] < end:
        raise ValueError("canonical F1 lacks the complete registered cashflow dates")
    totals = totals.loc[window]
    base, variant = base.loc[window], variant.loc[window]
    daily = {symbol: book.loc[window] for symbol, book in daily.items()}
    paired = overlay_paired_gain(base, variant)
    period_gain = {}
    for name, start, end in rc.PERIODS:
        mask = (base.index >= start) & (base.index < end)
        baseline_sharpe = rc.sharpe(base[mask])
        overlay_sharpe = rc.sharpe(variant[mask]) if variant[mask].std() > 0 else 0.0
        period_gain[name] = dict(net_pct_points=float((variant[mask] - base[mask]).sum() * 100),
                                 sharpe=float(overlay_sharpe - baseline_sharpe))
    passed = (all(item["gain"] > 0 and item["p_gain_le_0"] <= .10 for item in paired.values()) and
              all(min(period_gain[name].values()) >= 0 for name in ("half1", "half2", "test")))
    in_scope = [row for row in episodes if begin <= pd.Timestamp(row["start"]) < end]
    skipped = [row["gross_price_bps"] for row in in_scope if row["verdict"] != "accepted"]
    skipped_carry_in = sum(row["gross_price_bps"] for row in episodes
                           if pd.Timestamp(row["start"]) < begin and row["verdict"] != "accepted")
    accepted = sum(row["verdict"] == "accepted" for row in in_scope)
    episode_frame = pd.DataFrame(in_scope)
    starts = pd.to_datetime(episode_frame["start"], utc=True)
    episode_frame["period"] = np.select([starts < rc.HALF, starts < rc.SEL1], ["half1", "half2"], default="test")
    counts = episode_frame.groupby(["period", "coin", "side", "verdict"]).size().rename("episodes").reset_index()
    cashflow_delta = (totals["overlay"] - totals["base"]).sum()
    np.testing.assert_allclose(cashflow_delta["gross_price_pnl"], -(sum(skipped) + skipped_carry_in) / 10_000,
                               atol=1e-12, rtol=0)

    def card(net, name, n):
        cagr = ((1 + net).prod() ** (365 / len(net)) - 1) * 100
        performance = rc.perf(net)
        if not np.isfinite(performance["sharpe"]):
            performance["sharpe"] = 0.0
        return {**performance, "cagr_pct": float(cagr), "net_arithmetic_pct": float(net.sum() * 100),
                "avg_exposure_pct": float(totals[name]["exposure"].mean() * 100),
                "net_bps_per_episode": float(net.sum() * 10_000 / n) if n else None}

    comparison = dict(costs=costs, baseline_exact_parity=True,
                      first_day=base.index[0].isoformat(), last_day=base.index[-1].isoformat(),
                      baseline=card(base, "base", len(in_scope)), overlay=card(variant, "overlay", accepted),
                      episodes=dict(baseline=len(in_scope), accepted=accepted, blocked=len(skipped),
                                    breakdown=counts.to_dict("records")),
                      avoided_gross_price_loss_pct=-sum(min(x, 0) for x in skipped) / 100,
                      missed_gross_price_profit_pct=sum(max(x, 0) for x in skipped) / 100,
                      skipped_carry_in_gross_bps=float(skipped_carry_in),
                      cashflow_delta_pct=(cashflow_delta * 100).to_dict(),
                      paired=paired, period_gain=period_gain,
                      portfolio_contribution=(rc.contribution(variant, rc.sleeves(profile).loc[window])
                                              if variant.loc[variant.index < rc.SEL1].std() > 0 else
                                              {"status": "NOT_ESTIMABLE_ZERO_SELECTION_VOLATILITY"}))
    empty = variant.iloc[:0]
    metrics = dict(train_diagnostic=_overlay_window(empty, [], train_end, train_end),
                   evaluation=_overlay_window(variant, episodes, begin, end),
                   holdout=_overlay_window(variant, episodes, pd.Timestamp(plan["split"]["holdout_start"]), end),
                   recent_120d=_overlay_window(variant, episodes, end - pd.Timedelta(days=120), end))
    reason = ("Giriş teyidi önceden belirtilen eşleştirilmiş getiri ve Sharpe ölçütlerini karşıladı." if passed else
              "Giriş teyidi önceden belirtilen eşleştirilmiş getiri ve Sharpe ölçütlerini karşılamadı.")
    ca_, cb_ = comparison["baseline"], comparison["overlay"]
    summary = (f"{reason}\n\n"
               f"| Ölçüm | F1 | Teyitli giriş |\n|---|---:|---:|\n"
               f"| Epizot | {len(in_scope)} | {accepted} |\n"
               f"| Aritmetik net getiri | %{ca_['net_arithmetic_pct']:.2f} | %{cb_['net_arithmetic_pct']:.2f} |\n"
               f"| Yıllık bileşik getiri | %{ca_['cagr_pct']:.2f} | %{cb_['cagr_pct']:.2f} |\n"
               f"| Sharpe | {ca_['sharpe']:.2f} | {cb_['sharpe']:.2f} |\n"
               f"| Maksimum düşüş | %{ca_['max_dd_pct']:.2f} | %{cb_['max_dd_pct']:.2f} |\n\n"
               f"Atlanan epizotların kapsam içindeki önlenen brüt fiyat zararı "
               f"{comparison['avoided_gross_price_loss_pct']:.2f} puan, kaçırılan brüt fiyat kârı "
               f"{comparison['missed_gross_price_profit_pct']:.2f} puan. "
               "Funding, ücret ve kayma farkı tam iki defterde hesaplandı.\n\n"
               f"Ortak tam nakit akışı günleri {window[0]:%Y-%m-%d}–{window[-1]:%Y-%m-%d}. "
               "F1 defterinde gece yarısı kapanışına ait nakit akışı kapanış tarihine yazılır. "
               "Tarihsel veri önceden görülmüştür. Binance global hesap oranı küçük hesapları ayrı gözlemlemez. "
               "Günlük kapanış saatleri nominaldir. Bu kıyas ileri gözlem izni vermez.\n")
    ledger = {"episode_rows": episodes, "daily": {symbol: {name: book[name].reset_index(names="date")
               .assign(date=lambda x: x["date"].astype(str)).to_dict("records") for name in ("base", "overlay")}
               for symbol, book in daily.items()}, "return_unit": "fraction of fixed portfolio reference notional"}
    return dict(comparison=comparison, ledger=ledger, summary=summary, metrics=metrics, train_observations=[],
                status="PASS" if passed else "FAIL", reason=reason,
                trial_ledger_row=dict(trades=accepted, sharpe=cb_["sharpe"],
                                      p=paired["sharpe"]["p_gain_le_0"], source="CROWD_F1"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--family", action="append")
    ap.add_argument("--overlay-plan", type=Path)
    ap.add_argument("--registration", type=Path)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=500)
    a = ap.parse_args()
    if a.overlay_plan or a.registration:
        if not (a.overlay_plan and a.registration) or a.family or a.only or a.no_ledger:
            ap.error("registered overlays require --overlay-plan and --registration, with a ledger and no candidate family")
        from registered_daily_overlay import run_registered_overlay
        print(run_registered_overlay(ROOT, a.registration, Path(a.out), Path(a.ledger),
                                     evaluate_crowd_entry_overlay, plan_path=a.overlay_plan))
        return
    if not a.family:
        ap.error("--family is required for standalone rules")
    import candidates as reg
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    ctx = Ctx(a.draws, a.reps)
    commit, dirty = _git()
    for fam in a.family:
        path = out / f"{fam}.json"
        if path.exists():
            raise SystemExit(f"{path} exists; reports are not overwritten")
        cs = [c for c in reg.FAMILIES[fam] if not only or c.name in only]
        n, std = trial_counts(read_ledger(a.ledger))
        res = [ctx.evaluate(c, n + i + 1, std, ledger_path=a.ledger) for i, c in enumerate(cs)]
        valid = [r for r in res if r["status"] != "INVALID"] if any("status" in r for r in res) else res
        valid = [r for r in res if r.get("status") != "INVALID"]
        q = b.bh({r["name"]: r["p"] for r in valid}) if valid else {}
        for r in valid:
            summarise(r, q[r["name"]])
        nets = pd.DataFrame({r["name"]: r.pop("net") for r in valid})
        pbo = None
        if nets.shape[1] >= 2:
            z = ctx.rc.pbo_cscv(nets.to_numpy(), S=16)
            pbo = dict(pbo=round(z["pbo"], 3), n_splits=z["n_splits"], configurations=int(nets.shape[1]))
        if not a.no_ledger:
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for r in valid:
                append_ledger(a.ledger, dict(at=at, name=r["name"], family=fam, source=r["source"], plan=r["plan"], code_sha=r["code_sha"], commit=commit, tool_dirty=dirty, hold=r["hold"], posthoc=r["posthoc"], trades=r["trades"], sharpe=r["robustness"]["sharpe"], p=r["p"], q=r["q"], dsr=r["dsr"], status=r["status"], flags=r["flags"]))
        path.write_text(json.dumps(dict(schema_version="research_eval_v1", family=fam, commit=commit, tool_dirty=dirty, costs=ctx.costs, family_pbo=pbo, results=res), ensure_ascii=False, indent=1, default=_clean), encoding="utf-8")
        (out / f"{fam}.md").write_text(markdown(fam, res) + f"\nAile PBO (ailenin en iyisini seçme kuralı): {pbo}.\n", encoding="utf-8")
        if len(nets):
            nets.to_parquet(out / f"{fam}_daily_net.parquet")
        for r in res:
            print(r["name"], r["status"], r.get("flags", r.get("reason")), flush=True)


if __name__ == "__main__":
    main()
