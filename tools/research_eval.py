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
import portfolio_inventory as pi  # noqa: E402
import regime_manager as rm  # noqa: E402

LEDGER = ROOT / "analysis/reports/trial_ledger.jsonl"
FORWARD_COLUMNS = ("norm",)  # known only after the hold; signals never see them
ROUND_TRIP = 0.001
BIG = 1.5
MIN_TRADES = 30
P_MAX, Q_MAX, RANDOM_MAX = 0.10, 0.20, 0.10
SAME_CORR, SAME_OVERLAP, F1_CORR = 0.70, 0.70, 0.60
ONE_SIDED = 0.80
F1_SIDE_MAX, PORTFOLIO_P_MAX = 0.60, 0.10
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


def portfolio_candidate(status, f1_same_side, paired_p):
    """Extra portfolio test used by plans that ask for an independent source; it does not change the protocol status."""
    return bool(status == "PAPER-IZLEME" and f1_same_side <= F1_SIDE_MAX and paired_p <= PORTFOLIO_P_MAX)


def flags_for(r):
    out = []
    if r.get("f1_same_side", 0.0) > F1_SIDE_MAX:
        out.append("F1_SIDE_CROWDED")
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


def code_sha(c):
    return hashlib.sha256((inspect.getsource(c.signal) + repr(c.params) + str(c.hold)).encode()).hexdigest()[:16]


def read_ledger(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def append_ledger(path, row):
    """Append-only; a trial with the same name, code and plan is not counted twice. Returns True when written."""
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
        self._cand = {}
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

    def run(self, fn, hold, delay=0, mode="maker", cost_mult=1.0):
        rc, W, rows = self.rc, {}, []
        for s, d in self.frames.items():
            full = self.P[s]
            sig = validate_signal(fn(d)).reindex(d.index).fillna(0.0).shift(delay).fillna(0.0)
            W[s], ent = b.weights(sig, d["size"], hold)
            c, nrm = full["c"].to_numpy(), b.forward_norm(full["c"], full["sig"], hold).to_numpy()
            for i in ent:
                t = d.index[i]
                if rc.SEL0 <= t < rc.END and i + hold < len(c) and np.isfinite(nrm[i]):
                    side = float(sig.iloc[i])
                    rows.append(dict(coin=s, i=i, t=t, side=side, gross=side * (c[i + hold] / c[i] - 1), nd=side * nrm[i]))
        with scaled_costs(self.ce, cost_mult):
            net = self.book(W, mode)
        return dict(net=net, rows=rows)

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

    def luck(self, rows, hold):
        """Same coin, month and side random entries; side permutation; drop-best comparison."""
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
            Rg[:, j], Rn[:, j] = q["side"] * (c["c"][ix + hold] / c["c"][ix] - 1), q["side"] * c["n"][ix]
        sim = luck_stats(Rg, Rn)
        out = {k: dict(actual=round(float(act[k]), 3), random=round(float(np.nanmean(sim[k])), 3), p=round(float(np.mean(sim[k] >= act[k])), 4)) for k in act}
        side = np.array([q["side"] for q in rows])
        out["side_permutation_p"] = round(side_permutation_p(side, side * gross, self.draws, self.rng), 4)
        out["drop_best"] = {str(k): dict(actual=round(float(drop_best(gross - ROUND_TRIP, k)) * 1e4, 1), random=round(float(np.mean(drop_best(Rg - ROUND_TRIP, k))) * 1e4, 1)) for k in (3, 5, 10, 20) if k < n}
        return out

    def evaluate(self, c, n_trials, trial_std):
        rc = self.rc
        idxs = np.linspace(400, len(self.days) - 2, 25).astype(int)
        ok, fail = causal_ok(c.signal, self.frames, idxs)
        if not ok:
            return dict(name=c.name, status="INVALID", reason="lookahead", detail=fail)
        base = self.run(c.signal, c.hold)
        x, rows = base["net"], base["rows"]
        if not rows:
            return dict(name=c.name, status="INVALID", reason="no trades")
        full = x.reindex(self.sl.index).fillna(0.0)[self.mask]
        H1, H2, TEST = (full.index < rc.HALF), ((full.index >= rc.HALF) & (full.index < rc.SEL1)), (full.index >= rc.SEL1)
        s = lambda y: round(rc.sharpe(y), 2)  # noqa: E731
        periods = dict(half1=float(full[H1].sum()) * 100, half2=float(full[H2].sum()) * 100, test=float(full[TEST].sum()) * 100)
        lk = self.luck(rows, c.hold)
        sides = np.array([q["side"] for q in rows])
        risk = pi.profile(full, self.market[self.mask], rc)
        rob = dict(sharpe=s(full), taker=s(self.run(c.signal, c.hold, mode="taker")["net"]), cost2=s(self.run(c.signal, c.hold, cost_mult=2.0)["net"]))
        for d_ in (1, 2):
            v = self.run(c.signal, c.hold, delay=d_)["net"].reindex(full.index).fillna(0.0)
            rob[f"delay{d_}"] = dict(sharpe=s(v), half1=s(v[H1]), half2=s(v[H2]), test=s(v[TEST]))
        sel = full.index < rc.SEL1
        cor, tcor, ov, keys = {}, {}, {}, {(q["coin"], q["t"], q["side"]) for q in rows}
        for k, y in self.ref_net.items():
            if k == c.name:
                continue
            yy = y.reindex(full.index).fillna(0.0)
            cor[k], tcor[k] = round(float(full[sel].corr(yy[sel])), 2), round(float(full[TEST].corr(yy[TEST])), 2)
            ov[k] = round(len(keys & self.ref_set[k]) / len(keys), 3)
        same = source_match(cor, ov)
        refs = pd.DataFrame({k: v.reindex(full.index).fillna(0.0) for k, v in self.ref_net.items() if k != c.name})
        Y = pd.DataFrame(dict(F1=self.sl["CROWD_F1"], TREND=self.sl["TREND_LONG"]))[self.mask].assign(CAND=full)
        selm = Y.index < rc.SEL1
        B, A = rc.combine(Y, ("F1", "TREND"), selm), rc.combine(Y, ("F1", "TREND", "CAND"), selm, scale_to=rc.combine(Y, ("F1", "TREND"), selm))
        from gate_reeval import paired_gain
        contrib = dict(base=(s(B[selm]), s(B[TEST])), with_candidate=(s(A[selm]), s(A[TEST])), paired=paired_gain(B.to_numpy(), A.to_numpy()), effective_bets=dict(without=round(pi.effective_bets(refs.corr()), 2), with_candidate=round(pi.effective_bets(refs.assign(CAND=full).corr()), 2)))
        reg = self.reg[self.mask].reindex(full.index)
        cells = {cl: dict(days=int((reg == cl).sum()), sum_pct=round(float(full[(reg == cl).to_numpy()].sum()) * 100, 2), sharpe=s(full[(reg == cl).to_numpy()]) if (reg == cl).sum() > 20 and full[(reg == cl).to_numpy()].std() > 0 else None, trades=int(sum(self.reg.get(q["t"], "NA") == cl for q in rows))) for cl in rm.CELLS}
        dsr = round(rc.dsr(full, n_trials, trial_std / math.sqrt(365)), 3)
        p = round(b.p_mean_le_zero(full, self.draws, self.rng), 4)
        return dict(name=c.name, family=c.family, plan=c.plan, source=c.source, mechanism=c.mechanism, hold=c.hold, posthoc=c.posthoc, code_sha=code_sha(c), net=full,
                    trades=len(rows), long_share=round(float(np.mean(sides > 0)), 3), one_sided=bool(max(np.mean(sides > 0), np.mean(sides < 0)) > ONE_SIDED), p=p, periods={k: round(v, 2) for k, v in periods.items()},
                    period_sharpe=dict(half1=s(full[H1]), half2=s(full[H2]), test=s(full[TEST])), risk=risk, robustness=rob, luck=lk, source_check=dict(corr_selection=cor, corr_test=tcor, entry_overlap=ov, same_source=same), portfolio=contrib, regime=cells,
                    trial_count=n_trials, trial_sharpe_std=round(trial_std, 3), dsr=dsr, psr=round(rc.psr(full), 3), contribution=rc.contribution(full.reindex(self.sl.index).fillna(0.0), self.sl))


def summarise(r, q):
    a = dict(p=r["p"], periods=r["periods"], trades=r["trades"], one_sided=r["one_sided"], posthoc=r["posthoc"], random_p=r["luck"]["net_bps"]["p"], same_source=r["source_check"]["same_source"])
    status, gates = decide(a, q)
    fl = flags_for(dict(random_p=a["random_p"], delay1_sharpe=r["robustness"]["delay1"]["sharpe"], cost2_sharpe=r["robustness"]["cost2"], sharpe=r["robustness"]["sharpe"], ex_top20_sum_pct=r["risk"]["ex_top20_sum_pct"], test_sharpe=r["period_sharpe"]["test"], skew=r["risk"]["skew"], dsr=r["dsr"], same_source=a["same_source"], f1_same_side=r["source_check"]["entry_overlap"].get("F1", 0.0)))
    r.update(q=round(q, 4), status=status, gates=gates, flags=fl, portfolio_candidate=portfolio_candidate(status, r["source_check"]["entry_overlap"].get("F1", 0.0), r["portfolio"]["paired"]["p_gain_le_0"]))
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
              f"- Portföy (F1 + TREND_LONG, seçim / test): {pf['base']} → {pf['with_candidate']}; eşleştirilmiş kazanç {pf['paired']}.", f"- Risk: {r['risk']}.", f"- Rejim: {r['regime']}."]
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--family", action="append", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=500)
    a = ap.parse_args()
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
        res = [ctx.evaluate(c, n + i + 1, std) for i, c in enumerate(cs)]
        valid = [r for r in res if r["status"] != "INVALID"] if any("status" in r for r in res) else res
        valid = [r for r in res if r.get("status") != "INVALID"]
        q = b.bh({r["name"]: r["p"] for r in valid}) if valid else {}
        for r in valid:
            summarise(r, q[r["name"]])
        nets = pd.DataFrame({r["name"]: r.pop("net") for r in valid})
        if not a.no_ledger:
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for r in valid:
                append_ledger(a.ledger, dict(at=at, name=r["name"], family=fam, source=r["source"], plan=r["plan"], code_sha=r["code_sha"], commit=commit, tool_dirty=dirty, hold=r["hold"], posthoc=r["posthoc"], trades=r["trades"], sharpe=r["robustness"]["sharpe"], p=r["p"], q=r["q"], dsr=r["dsr"], status=r["status"], flags=r["flags"]))
        path.write_text(json.dumps(dict(schema_version="research_eval_v1", family=fam, commit=commit, tool_dirty=dirty, costs=ctx.costs, results=res), ensure_ascii=False, indent=1, default=_clean), encoding="utf-8")
        (out / f"{fam}.md").write_text(markdown(fam, res), encoding="utf-8")
        if len(nets):
            nets.to_parquet(out / f"{fam}_daily_net.parquet")
        for r in res:
            print(r["name"], r["status"], r.get("flags", r.get("reason")), flush=True)


if __name__ == "__main__":
    main()
