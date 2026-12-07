# TradeBOTU Execution & Orderbook Audit / Emir Iletim ve Emir Defteri Denetimi

- Generated (UTC): `2026-12-07T12:59:26Z`

## 1. Live vs Dry Mirror (`H_SOL_SPK_25` & `H_SOL_25`)

| Track | Present | Equity ($) | Return (%) | Fills (L/M) | Mkt Fallback | TP (P/F/R) | Stops (P/T) | Mismatch/Err | Entry Slip (bps) | Comm ($) | Funding ($) |
|---|---|---:|---:|---|---:|---|---|---|---:|---:|---:|
| Live | True | 24.53 | 7.09% | 0 (0/0) | - | 0/0/0 | 21/1 | 0/4 | - | 0.0126 | 0.0059 |
| H_SOL_SPK_25 | True | 25.00 | 0.00% | 0 (0/0) | - | 0/0/0 | 0/0 | 0/0 | - | 0.0000 | - |
| H_SOL_25 | True | 25.00 | 0.00% | 0 (0/0) | - | 0/0/0 | 0/0 | 0/0 | - | 0.0000 | - |

- **Live vs H_SOL_SPK_25**: diff `$-0.47` (`-1.87%`), return diff `7.09%`, fill diff `0`, slippage diff `-`
- **Live vs H_SOL_25**: diff `$-0.47` (`-1.87%`)
- Note: Live account has `0` executed fills so far (clean zero-state).

## 2. XSM Watch Microstructure (`stops.jsonl` & `tp_touches.jsonl`, deduplicated by `(day0, sym)`)

### Stops: `15` unique (`80` raw)

- `slip_bps`: mean `2436.5`, median `176.7`, p90 `6197.0`, max `6368.4`
- Top-20 side depth ($): mean `116987`, median `7279`, min `1438`

| Order Size ($) | Snapshots | Impact Mean (bps) | Median (bps) | P90 (bps) | Max (bps) | Vs Level Mean (bps) | Fits Top-20 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $25 | 15 | 793.8 | 60.5 | 3031.3 | 3583.1 | 2752.8 | 100.0% (15/15) |
| $100 | 15 | 798.8 | 62.9 | 3036.6 | 3583.1 | 2755.1 | 100.0% (15/15) |
| $500 | 15 | 808.9 | 63.7 | 3086.0 | 3589.0 | 2759.4 | 100.0% (15/15) |

### TP Touches: `0` unique (`0` raw)

- `through_bps`: mean `-`, median `-`, p90 `-`, max `-`
- Pass rates: `>= 0 bps` `-` | `>= 25 bps` `-` | `>= 50 bps` `-` (n=0)
- Top-20 liquidity at/better than `tp_px`: n=`0`, nonzero `-`, mean `$-`, median `$-`, p90 `$-`
