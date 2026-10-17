# Spot balina akışı ve C3 günlük — sonuç (2026-10-17)

Plan: `PLAN_spot_whales_c3.md` (commit ca6be194 + ek 3981e151, veri inmeden). JSON: `spot_whales/spot_whales_c3.json`, post-hoc
`spot_whales/c3d_posthoc.json`. Spot + futures aggTrades 1h, 1750 gün × 3 coin, eksik yok.

## Ön kayıtlı sonuç — 24 testten 1 kabul
| kural | seçim Sharpe (yarılar) | son 11 ay | şans p | CROWD korelasyonu | not |
|---|---|---|---|---|---|
| **C3D spot akışı vs perp akışı, 24s, 1g** | **0.71 (0.55 / 0.95)** | **1.66** | **0.004 (Holm 0.096)** | **−0.01** | KABUL; CROWD'a %30 → 1.72 |
| C3D aynı, 3g | 0.52 (−0.01 / 1.33) | 1.72 | 0.014 | −0.01 | ilk yarı ~0 |
| C3D 72s | 0.22–0.24 | 1.41 / 2.79 | 0.05–0.09 | ~0 | |
| C3D balina (≥10k) tanımı | 0.04–0.18 | −0.37 … 2.01 | 0.06–0.22 | ~−0.1 | |
| WH balina akışı devam (8 test) | −0.01 … 0.83 | −0.29 … 1.18 | 0.000–0.30 | 0.21–0.45 | yarılar tutarsız, CROWD ile ilişkili |
| K1 emilim | 0.48 / 0.42 | −0.62 / −1.36 | 0.03 / 0.10 | ~0 | |
| K2 balina alıyor + perakende short | 0.78 / 0.85 | 1.44 / 1.02 | 0.09 / 0.07 | 0.49 / 0.56 | her yıl pozitif ama CROWD'un aynası |
| K3 trend uyumu | 0.32 / 0.57 | 1.20 / 0.98 | 0.10 / 0.04 | 0.21 / 0.33 | |
| K4 C3D + emilim | 0.11 / 0.58 | −0.51 / −0.90 | 0.38 / 0.11 | ~0 | |
| CROWD katmanı (balina hizalı) | 1.30 | 1.84 | — | — | seçimde M'nin (1.56) altında → red |

## Post-hoc sağlamlık — C3D 24s 1g
- Sinyal günü: BTC 17, ETH 8, SOL 12 → **4.6 yılda toplam 37 olay** (yılda ~8). Olay başı net ortalama +92 bps, medyan +75, isabet %59.
- **Kazancın %86'sı en iyi 5 olaydan**; onlar çıkarılınca toplam +%11.3 → +%1.6.
- Eşik platosu: perp eşiği 0.75'e inince çöküyor (seçim 0.02–0.28); perp ≥ 1 iken spot eşiği 0.75–1.25 aralığında 0.6–0.85.
- Spot aggTrades yerine spot 1h mumlarının taker hacmiyle hesaplanan sinyal birebir aynı (z korelasyonu 1.000, gün uyumu %100) →
  bu kural yeni aggTrades verisine ihtiyaç duymuyor; eski spot mumlarıyla da aynı.

## Hüküm
Ön kayıtlı kurala göre KABUL, ama pratikte kırılgan: çok seyrek (37 olay) ve kazanç birkaç olaya yığılmış. Bağımsız (korelasyon ~0) ve ucuz
izlenebilir olduğu için PAPER_TRACK adayı; canlı kurala eklenmez. Spot büyük işlem (balina) akışı tek başına ya da katman olarak bilgi
katmıyor.
