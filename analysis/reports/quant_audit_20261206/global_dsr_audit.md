# Global Deflated Sharpe Ratio (DSR) & Trial-Ledger Audit (`quant_audit_20261206`)

Bailey & Lopez de Prado (2014) exact per-period DSR/PSR audit across `analysis/reports/trial_ledger.jsonl` and the 2026-12-06 Quant Upgrade sleeves/portfolios (`2022-03-01` -> `2026-10-13`, `T = 1688` days), plus Pillar 3A read-only TP telemetry design for `tools/xsm_paper.py:watch()`.

---

## 1. Trial Ledger Audit (`analysis/reports/trial_ledger.jsonl`)

- **Total rows:** `289` (`285` with numeric Sharpe, `4` with `sharpe = null` screen rows)
- **Unique plans / families:** `68` plans · `92` families
- **Status breakdown:** `RED = 228`, `PAPER-IZLEME = 35`, `KABUL = 0`, other (`DROP`, `SCREEN_FAIL`, `FAIL`, `SHADOW`, `PAPER-ADAYI`, `OK`, `MEASURED`, `GRID`, `VARYANT`, `REFERENCE`, `RISK_RULE`, `XSM_ZERO_WEIGHT_WATCH`) = `26`
- **Missing / uncomputed `dsr`:** `248 / 289` rows have `dsr is None` (`202` explicit `null` + `46` omitted key); `32 / 35` `PAPER-IZLEME` rows lack `dsr`.
- **2026-12-06 batch:** `54` rows (`PAPER-IZLEME = 17`, `RED = 37`, `dsr is None = 54` across `8` plans).
- **Cross-sectional Sharpe distribution (n=285):** mean `0.946`, std `1.036` (`V_sr = 0.002938` daily), median `1.070`, IQR `1.430`, min/p10/p25/p75/p90/max = `-4.11 / -0.19 / 0.26 / 1.69 / 1.88 / 7.58`.

### Variance Benchmark Diagnostic (`V_sr`)

| Benchmark | `std_ann` | `V_sr` (daily) | `SR_0` (`N=20 / 100 / 289 / 589`) | Context |
|---|---:|---:|---|---|
| All-Ledger `V_sr` (default) | `1.0355` | `0.002938` | `1.968 / 2.620 / 2.986 / 3.212` | Cross-sectional variance of all 285 logged non-null Sharpes in trial_ledger.jsonl (includes overlays + carry outliers). |
| Standard Null `V_sr = 1/T` | `0.4650` | `0.000592` | `0.884 / 1.177 / 1.341 / 1.442` | Theoretical zero-skill Sharpe sampling variance V_sr = 1 / T for T = 1688 daily observations. |
| Standalone Prior (`0.53^2/365`) | `0.5300` | `0.000770` | `1.007 / 1.341 / 1.528 / 1.644` | Historical standalone daily candidate std from analysis/reports/overfit_20261030. |

> **Why All-Ledger `std_ann = 1.0355` is larger than `1/sqrt(T) = 0.4650`:** (1) `trial_ledger.jsonl` mixes **overlays** on top of already high-Sharpe bases (`F1/H/XSM/NL`, shifting absolute Sharpes upward, whereas 2026-12-06 overlay `delta_sharpe` std is `0.184`), and (2) it contains small-sample/intraday outliers (`CARRY_POS 7.58` on 22 trades, `CARRY_HIGH 4.94` on 6 trades, `XS_HR_REV -4.11`). Excluding `carry_v1` drops `std_ann` to `0.931`; standalone daily candidates in `overfit_20261030` had `0.530`.

---

## 2. Global PSR & DSR Evaluation (`N_eff = 20, 100, 289, 589`)

### Primary Table — Cross-Sectional Ledger Variance (`V_sr = 0.002938`, `std_ann = 1.036`) & Standard Null (`V_sr = 1/T`, `std_ann = 0.465`)

| Strategy / Portfolio | `SR_ann` | `sr_hat` | `g3` (Skew) | `g4` (Kurt) | `se_sr` | `PSR` (`N=1`) | `DSR` Ledger `N=20 / 100 / 289 / 589` | `DSR` `1/T` `N=20 / 100 / 289 / 589` | `CAGR` / `MaxDD` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `H_base` | `2.149` | `0.11248` | `4.146` | `43.040` | `0.01988` | `1.000000` | `0.6830 / 0.1072 / 0.0137 / 0.0026` | `0.9996 / 0.9948 / 0.9833 / 0.9686` | `+118.1%` / `-18.1%` |
| `H_SPIKE30_VOLCAP10` | `2.324` | `0.12166` | `2.425` | `19.357` | `0.02140` | `1.000000` | `0.8081 / 0.2345 / 0.0528 / 0.0150` | `0.9998 / 0.9975 / 0.9919 / 0.9845` | `+117.9%` / `-17.5%` |
| `XSM_ALL7_BOTH_SPIKE_30S` | `1.844` | `0.09653` | `0.318` | `5.104` | `0.02409` | `0.999969` | `0.3938 / 0.0458 / 0.0065 / 0.0015` | `0.9816 / 0.9265 / 0.8629 / 0.8089` | `+73.7%` / `-33.3%` |
| `XSM_SUN_BOTH_SPIKE_30S` | `1.720` | `0.09004` | `0.103` | `5.415` | `0.02434` | `0.999892` | `0.2969 / 0.0264 / 0.0032 / 0.0007` | `0.9639 / 0.8787 / 0.7926 / 0.7250` | `+101.5%` / `-44.7%` |
| `NL_TP50_BASE` | `1.293` | `0.06770` | `0.163` | `11.459` | `0.02436` | `0.997277` | `0.0735 / 0.0022 / 0.0001 / 0.0000` | `0.8106 / 0.5990 / 0.4593 / 0.3746` | `+70.3%` / `-50.0%` |
| `NL_DAILY_VT20` | `1.676` | `0.08773` | `0.058` | `7.839` | `0.02445` | `0.999834` | `0.2658 / 0.0216 / 0.0025 / 0.0005` | `0.9551 / 0.8575 / 0.7634 / 0.6917` | `+39.4%` / `-17.4%` |
| `1x_SPLIT_50_25_25` | `3.190` | `0.16698` | `1.815` | `13.285` | `0.02154` | `1.000000` | `0.9985 / 0.9169 / 0.6899 / 0.4792` | `1.0000 / 1.0000 / 1.0000 / 1.0000` | `+89.7%` / `-7.4%` |
| `2x_STACK` | `3.190` | `0.16698` | `1.815` | `13.285` | `0.02154` | `1.000000` | `0.9985 / 0.9169 / 0.6899 / 0.4792` | `1.0000 / 1.0000 / 1.0000 / 1.0000` | `+244.9%` / `-14.4%` |

### Standalone-Prior Sensitivity (`V_sr = 0.53^2 / 365 = 0.000770`) & Diversification

| Strategy / Portfolio | `DSR` Prior `N=20 / 100 / 289 / 589` | `MinTRL (95%)` Days |
|---|---|---:|
| `H_base` | `0.9987 / 0.9833 / 0.9489 / 0.9083` | `144` |
| `H_SPIKE30_VOLCAP10` | `0.9994 / 0.9919 / 0.9742 / 0.9520` | `142` |
| `XSM_ALL7_BOTH_SPIKE_30S` | `0.9655 / 0.8628 / 0.7538 / 0.6685` | `285` |
| `XSM_SUN_BOTH_SPIKE_30S` | `0.9373 / 0.7924 / 0.6600 / 0.5653` | `335` |
| `NL_TP50_BASE` | `0.7306 / 0.4591 / 0.3068 / 0.2258` | `592` |
| `NL_DAILY_VT20` | `0.9239 / 0.7633 / 0.6240 / 0.5275` | `355` |
| `1x_SPLIT_50_25_25` | `1.0000 / 1.0000 / 1.0000 / 0.9999` | `77` |
| `2x_STACK` | `1.0000 / 1.0000 / 1.0000 / 0.9999` | `77` |

- **3-Leg Diversification:** `corr(H, XSM) = -0.0153`, `corr(H, NL) = +0.0391`, `corr(XSM, NL) = +0.0330` -> **`2.994 / 3.0` effective independent bets**.
- **Scale invariance note (`1x_SPLIT_50_25_25` vs `2x_STACK`):** `2x_STACK = 2 * 1x_SPLIT_50_25_25` preserves `sr_hat` (`0.16698`), `g3` (`1.815`), `g4` (`13.285`), `se_sr` (`0.02154`), `PSR`, and `DSR` identically while scaling `CAGR` (`+89.7%` -> `+244.9%`) and `MaxDD` (`-7.4%` -> `-14.4%`).
- **Interpretation:** Under the conservative all-ledger variance (`V_sr = 0.002938`, `SR_0_ann(289) = 2.986`), no standalone sleeve clears `DSR >= 0.95` at `N >= 100`, whereas the orthogonal 3-engine blend (`SR = 3.190`) achieves `DSR = 0.9985 (N=20)` / `0.9169 (N=100)` / `0.6899 (N=289)` / `0.4792 (N=589)`. Under the theoretical `V_sr = 1/T` null (`SR_0_ann(589) = 1.442`), `H_SPIKE30_VOLCAP10` (`DSR = 0.9845`) and the 3-engine portfolio (`DSR = 1.0000`) pass `>= 0.95` across all `N` up to `589`.

---

## 3. Pillar 3A — Read-Only `3σ` TP Orderbook & 1m Telemetry Design (`tools/xsm_paper.py:watch()`)

Currently `tools/xsm_paper.py:open_legs()` (`L468-478`) and `watch()` (`L480-496`) monitor only the `50%` stop level (`stops.jsonl`), leaving `leg_spike()` (`L282-332`) blind to whether real-time `3.0σ` limit TP touches clear the resting orderbook queue (`maker` vs `through50` `+50 bps` clearance in `SPIKE_BOOKS`).

### ~15-Line Read-Only Design (Zero Order Endpoints, `stops.jsonl` Untouched)

1. **Isolated store path:** Add `self.tp_touches = self.dir / "tp_touches.jsonl"` in `Store.__init__` (`L342`). Never write TP events into `stops.jsonl`, because `open_legs()` excludes `(sub, day0, sym) in seen(stops)` from ongoing stop checks.
2. **Causal daily TP target in `watch()`:** Iterate active non-missed primary `K` sub-book rows (`r['sub'].startswith('K')`, `r['day'] <= D < r['day'] + HORIZON`) not in `stop_seen | tp_seen`. Using cached disk klines (`kl_cache.setdefault(s, st.kl(s))`) and `x['sig30']` from `decisions.jsonl` (fallback `0.05`):
   - `pc = x['open'] if D == r['day'] else close_at(kl, D)` (if `pc is None`, fail-closed `continue` until the daily `00:00 UTC` kline job persists `D - 1`),
   - `dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * (x.get('sig30') or 0.05)))`,
   - `tp_px = pc * (1.0 + side * dist)`.
3. **Single-ticker trigger + per-symbol cache:** Reuse the `/fapi/v1/ticker/price` snapshot already fetched in `watch()` (`L484`). On `p >= tp_px` (long) or `p <= tp_px` (short), fetch `bars` (`limit=2` 1m) and `book` (`/fapi/v1/depth?symbol={s}&limit=20`) at most once per `(sym, m)` across all 42 sub-books, and append to `st.tp_touches` with `tp_level=tp_px`, `dist=round(dist, 4)`, `price=p`, `through_bps=round(side * (p - tp_px) / tp_px * 1e4, 1)`, `bars=bar`, `bids=book.get('bids')`, `asks=book.get('asks')`.

```python
# Sketch inside tools/xsm_paper.py:watch(st, now_ms) — read-only telemetry (~15 lines)
tp_seen = {(r['sub'], r['day0'], r['sym']) for r in read_jsonl(st.tp_touches)}
stop_seen = {(r['sub'], r['day0'], r['sym']) for r in read_jsonl(st.stops)}
kl_cache, snap_cache, D, m = {}, {}, now_ms // DAY, now_ms // 60_000 * 60_000
for r in read_jsonl(st.decisions):
    if r.get('missed') or not r['sub'].startswith('K') or not (r['day'] <= D < r['day'] + HORIZON):
        continue
    for s, x in r['legs'].items():
        key = (r['sub'], r['day'], s)
        if not x.get('open') or key in stop_seen or key in tp_seen or s not in px:
            continue
        side = 1.0 if x['w'] > 0 else -1.0
        pc = x['open'] if D == r['day'] else close_at(kl_cache.setdefault(s, st.kl(s)), D)
        if not pc or pc <= 0: continue
        dist = max(SPIKE_LO, min(SPIKE_HI, SPIKE_MULT * (x.get('sig30') or 0.05)))
        tp_px = pc * (1.0 + side * dist)
        if (px[s] >= tp_px if side > 0 else px[s] <= tp_px):
            bar, book = snap_cache.setdefault(s, (get(f'/fapi/v1/klines?symbol={s}&interval=1m&startTime={m-60_000}&limit=2'), get(f'/fapi/v1/depth?symbol={s}&limit=20')))
            append_jsonl(st.tp_touches, dict(sub=r['sub'], day0=r['day'], day=D, sym=s, side=side, tp_level=tp_px, dist=round(dist, 4), price=px[s], at=iso(now_ms), at_ms=now_ms, through_bps=round(side*(px[s]-tp_px)/tp_px*1e4, 1), bars=bar, bids=book.get('bids'), asks=book.get('asks')))
            tp_seen.add(key)
```
