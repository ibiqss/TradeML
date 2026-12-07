# Pillar 1A: XSM True Fixed-Qty & Microstructure Reality Audit

- **Date:** 2026-12-06T19:30:46+00:00
- **Universe:** 669 Binance USD-M coins (`data/snapshots/binance_um_1d_20261122`), `2022-03-01` -> `2026-10-13` (1688 eval days)
- **Old Parity Check (`xsm_quant_harvest`):** ALL7 Old BASE Sharpe `1.08`, Old BOTH_SPIKE_30S Sharpe `1.84`

---

## 1. Main Comparison: Daily-Reset vs True Fixed-Qty (669 Coins)

### 1A. `XSM_ALL7` (7-Weekday Average, Primary Surface)

| Model | Sharpe | h1 / h2 / test | CAGR % | MaxDD % | Ulcer | PosMo % | TP / Stop / Delist | Month-Boot vs FQ_BASE | Stat10 P |
|---|---:|---|---:|---:|---:|---:|---|---|---:|
| Old Reset BASE | 1.08 | -0.64 / 2.46 / 1.05 | 43.0% | -53.1% | 25.58 | 50.0% | 0 / 453 / 7 | +0.159 (P=0.0720) | 0.0890 |
| Old Reset BOTH_SPIKE_30S | 1.84 | 0.04 / 2.96 / 2.40 | 73.7% | -33.3% | 14.72 | 69.6% | 2826 / 397 / 5 | +0.918 (P=0.0005) | 0.0020 |
| True Fixed-Qty BASE | 0.93 | -0.69 / 2.32 / 0.63 | 37.9% | -55.1% | 28.98 | 51.8% | 0 / 453 / 7 | — | — |
| True Fixed-Qty BOTH_SPIKE_30S | 1.69 | -0.03 / 2.81 / 2.13 | 64.7% | -33.2% | 15.67 | 69.6% | 2826 / 397 / 5 | +0.768 (P=0.0045) | 0.0065 |
| Fixed-Qty SPIKE_30S Harsh (30% delist + 5bps TP) | 1.67 | -0.09 / 2.80 / 2.12 | 63.2% | -34.8% | 16.76 | 69.6% | 2826 / 397 / 5 | +0.743 (P=0.0055) | 0.0070 |

### 1B. `XSM_SUN` (Sunday Weekday 6)

| Model | Sharpe | h1 / h2 / test | CAGR % | MaxDD % | Ulcer | PosMo % | Month-Boot vs FQ_BASE | Stat10 P |
|---|---:|---|---:|---:|---:|---:|---|---:|
| Old Reset BASE | 1.54 | 0.27 / 2.12 / 2.25 | 106.4% | -50.2% | 19.82 | 58.9% | +0.199 (P=0.0665) | 0.0810 |
| Old Reset BOTH_SPIKE_30S | 1.72 | 0.76 / 2.37 / 1.96 | 101.5% | -44.7% | 15.27 | 67.9% | +0.380 (P=0.1110) | 0.1240 |
| True Fixed-Qty BASE | 1.34 | 0.27 / 1.76 / 1.89 | 98.9% | -49.7% | 20.73 | 53.6% | — | — |
| True Fixed-Qty BOTH_SPIKE_30S | 1.65 | 0.78 / 2.29 / 1.75 | 93.9% | -43.0% | 15.44 | 69.6% | +0.305 (P=0.1605) | 0.1770 |
| Fixed-Qty SPIKE_30S Harsh (30% delist + 5bps TP) | 1.64 | 0.77 / 2.29 / 1.74 | 93.2% | -43.1% | 15.53 | 69.6% | +0.297 (P=0.1660) | 0.1825 |

---

## 2. Directional Drift Measurement (`abs(sum(signed_w))`)

| Surface & Model | Nom Mean | Nom Max | Nom P95 | MTM Mean | MTM Max | MTM P95 | MTM Mean Signed | Mean Gross MTM | Days abs(Net)>10% (MTM) | TP-Active Days (MTM Mean / Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ALL7` FQ_BASE | 0.0115 | 0.1964 | 0.0536 | 0.0302 | 0.2650 | 0.0925 | +0.0112 | 0.9809 | 4.0% | 0.0% |
| `ALL7` FQ_BOTH_SPIKE_30S | 0.0763 | 0.4107 | 0.1964 | 0.0840 | 0.3594 | 0.2055 | -0.0549 | 0.8579 | 34.0% | 0.0894 / 0.3594 (92.2%) |
| `ALL7` OLD_BASE | 0.0115 | 0.1964 | 0.0536 | 0.0302 | 0.2650 | 0.0925 | +0.0112 | 0.9809 | 4.0% | 0.0% |
| `ALL7` OLD_BOTH_SPIKE_30S | 0.0763 | 0.4107 | 0.1964 | 0.0840 | 0.3594 | 0.2055 | -0.0549 | 0.8579 | 34.0% | 0.0894 / 0.3594 (92.2%) |
| `SUN` FQ_BASE | 0.0124 | 0.2500 | 0.1250 | 0.0416 | 0.6496 | 0.1545 | +0.0137 | 0.9833 | 11.6% | 0.0% |
| `SUN` FQ_BOTH_SPIKE_30S | 0.0921 | 0.5000 | 0.3750 | 0.1043 | 0.5884 | 0.3507 | -0.0603 | 0.8503 | 44.0% | 0.1802 / 0.5884 (51.6%) |
| `SUN` OLD_BASE | 0.0124 | 0.2500 | 0.1250 | 0.0416 | 0.6496 | 0.1545 | +0.0137 | 0.9833 | 11.6% | 0.0% |
| `SUN` OLD_BOTH_SPIKE_30S | 0.0921 | 0.5000 | 0.3750 | 0.1043 | 0.5884 | 0.3507 | -0.0603 | 0.8503 | 44.0% | 0.1802 / 0.5884 (51.6%) |

---

## 3. Microstructure Ablation & Forensics

### 3A. Step-by-Step Bridge (ALL7 & SUN)

| Variant | ALL7 Sharpe | ALL7 CAGR % | ALL7 MaxDD % | SUN Sharpe | SUN MaxDD % | Month-Boot P vs FQ_BASE (ALL7 / SUN) |
|---|---:|---:|---:|---:|---:|---|
| `FQ_BOTH_SPIKE_30S_FUNDFRAC10` | 1.73 | 66.8% | -33.2% | 1.66 | -43.0% | 0.0025 / 0.1440 |
| `FQ_BOTH_SPIKE_30S_TAKERTP_PEN1` | 1.68 | 64.1% | -33.3% | 1.64 | -43.1% | 0.0045 / 0.1660 |
| `FQ_BOTH_SPIKE_30S_MAKERTP_PEN30` | 1.68 | 63.8% | -34.8% | 1.65 | -43.0% | 0.0045 / 0.1605 |
| `FQ_BASE_PEN30` | 0.91 | 37.2% | -56.1% | 1.34 | -49.7% | 1.0000 / 1.0000 |

### 3B. Daily-Reset Bias Forensics (`FQ - OLD` Matched Legs)

- **BASE**: `long_all` n=6722 mean=-0.8bps (sum=-54.8%), `short_all` n=6722 mean=-3.9bps (sum=-258.5%), `long_win` n=2750 mean=+54.1bps (sum=+1487.9%), `long_loss` n=3972 mean=-38.8bps (sum=-1542.7%), `short_win` n=3760 mean=-22.6bps (sum=-851.0%), `short_loss` n=2962 mean=+20.0bps (sum=+592.5%), `stop_long` n=200 mean=-103.9bps (sum=-207.7%), `stop_short` n=253 mean=-208.0bps (sum=-526.2%), `delist_all` n=7 mean=-1929.6bps (sum=-135.1%)
- **BOTH_SPIKE_30S**: `long_all` n=6722 mean=-11.5bps (sum=-775.7%), `short_all` n=6722 mean=-9.4bps (sum=-633.0%), `long_win` n=3163 mean=-42.8bps (sum=-1354.5%), `long_loss` n=3559 mean=+16.3bps (sum=+578.8%), `short_win` n=3875 mean=-19.1bps (sum=-739.7%), `short_loss` n=2847 mean=+3.8bps (sum=+106.8%), `stop_long` n=154 mean=+451.4bps (sum=+695.1%), `stop_short` n=243 mean=-278.2bps (sum=-676.1%), `delist_all` n=5 mean=+92.0bps (sum=+4.6%)

### 3C. Delist Events Under True Fixed-Qty

- **`FQ_BASE` (7 leg-events):** VET(2022-03-31, side=+1, mark=0.92x, tot=-9.5%), ZIL(2022-03-31, side=+1, mark=1.00x, tot=-1.2%), OGN(2022-03-31, side=-1, mark=0.91x, tot=+7.9%), LUNA(2022-05-11, side=-1, mark=0.00x, tot=+97.5%), ANC(2022-05-11, side=-1, mark=0.12x, tot=+85.0%), LUNA(2022-05-13, side=+1, mark=1.00x, tot=-1.1%), AKRO(2022-05-25, side=+1, mark=0.67x, tot=-33.5%)
- **`FQ_BOTH_SPIKE_30S` (5 leg-events):** VET(2022-03-31, side=+1, mark=0.92x, tot=-9.5%), ZIL(2022-03-31, side=+1, mark=1.00x, tot=-1.2%), OGN(2022-03-31, side=-1, mark=0.91x, tot=+7.9%), LUNA(2022-05-13, side=+1, mark=1.00x, tot=-1.1%), AKRO(2022-05-25, side=+1, mark=0.67x, tot=-33.5%)
- **`FQ_BOTH_SPIKE_30S_HARSH` (5 leg-events):** VET(2022-03-31, side=+1, mark=0.92x, tot=-36.0%), ZIL(2022-03-31, side=+1, mark=1.00x, tot=-30.1%), OGN(2022-03-31, side=-1, mark=0.91x, tot=-18.6%), LUNA(2022-05-13, side=+1, mark=1.00x, tot=-30.1%), AKRO(2022-05-25, side=+1, mark=0.67x, tot=-52.9%)

### 3D. Portfolio Synergy Check (`H_SPIKE30_VOLCAP10 + 0.5 x XSM`)

- `H_SPK_plus_05_FQ_BASE_ALL7`: Sharpe `2.43`, CAGR `161.9%`, MaxDD `-24.0%`, Ulcer `8.46`, PosMo `73.2%`, h1/h2/test `2.19/2.65/2.54`
- `H_SPK_plus_05_FQ_BASE_SUN`: Sharpe `2.55`, CAGR `223.8%`, MaxDD `-24.5%`, Ulcer `8.11`, PosMo `78.6%`, h1/h2/test `2.42/2.35/3.14`
- `H_SPK_plus_05_FQ_BOTH_SPIKE_30S_ALL7`: Sharpe `2.83`, CAGR `183.5%`, MaxDD `-18.9%`, Ulcer `5.92`, PosMo `80.4%`, h1/h2/test `2.74/2.74/3.23`
- `H_SPK_plus_05_FQ_BOTH_SPIKE_30S_SUN`: Sharpe `2.85`, CAGR `211.9%`, MaxDD `-17.5%`, Ulcer `5.88`, PosMo `82.1%`, h1/h2/test `2.96/2.68/3.11`
- `H_SPK_plus_05_FQ_BOTH_SPIKE_30S_HARSH_ALL7`: Sharpe `2.82`, CAGR `182.3%`, MaxDD `-18.9%`, Ulcer `5.94`, PosMo `80.4%`, h1/h2/test `2.72/2.73/3.22`
- `H_SPK_plus_05_FQ_BOTH_SPIKE_30S_HARSH_SUN`: Sharpe `2.85`, CAGR `211.3%`, MaxDD `-17.6%`, Ulcer `5.89`, PosMo `82.1%`, h1/h2/test `2.95/2.68/3.11`
