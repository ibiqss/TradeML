# Piyasa yapıcı gamma'sı + IN_LONG boğa bacağı — sonuç (2026-10-18)

Planlar: `PLAN_dealer_gamma.md` (5d66b2ad), `PLAN_in_long_robust.md` (a9755d0d). Araçlar `tools/deribit_gex.py`, `tools/gamma_edge.py`,
`tools/in_long_robust.py`; ham `raw/dealer_gamma.json`, `raw/in_long_robust.json`; GEX serisi `analysis/strategy_factory/ideas/gamma_20261018/`.

## GEX
Taker = müşteri varsayımıyla piyasa yapıcı çoğu gün gamma'da short (BTC ortalama −15 M $ / %1 hareket, ETH −7 M $). Binance perp günlük hacminin
~binde biri: kripto opsiyon hedge akışı vadeli piyasanın yanında küçük (SPX 0DTE'deki gibi baskın değil).

## G1 / G1b — mekanizma yok
| ölçü | BTC (tüm / seçim / son 11 ay) | ETH | havuz |
|---|---|---|---|
| G1 ertesi gün RV üzerine z(GEX), c (t) | +0.018 (1.1) / +0.024 (1.3) / −0.003 (−0.1) | −0.018 (−1.4) / −0.012 (−0.8) / −0.058 (−1.7) | 0.000 (0.0) |
| G1 z(GEX0, 24 s içinde dolan) | +0.009 (0.6) | −0.014 (−1.0) | −0.003 (−0.2) |
| G1b gün içi 1h otokorelasyon, z(GEX) | +0.003 (1.0) | −0.003 (−0.7) | 0.000 (0.1) |
| G1b z(GEX0) | +0.001 (0.1) | −0.008 (−1.8); son 11 ay −0.022 (−2.6) | −0.004 (−1.1) |
BTC'de işaret beklenenin tersi (gamma tercil yüksek → RV artıyor). ETH'de beklenen yönde zayıf iz; yalnız ETH 0DTE son 11 ay otokorelasyonu t −2.6 (tek nokta, çoklu test).

## G2 / G3 / G4 — 0 / 3 kabul
| test | seçim Sharpe (yarılar) | son 11 ay | son 3 ay | şans p |
|---|---|---|---|---|
| G2 short gamma günü momentum | −0.66 (−0.95 / −0.24) | −0.85 | −%12.0 | 0.30 |
| G3 long gamma günü dönüş | −1.17 (−1.79 / −0.71) | −1.76 | −%22.2 | 0.99 |
| G4 TREND_LONG, z(GEX) > 0 iken yarım | 1.40 (1.46 / 1.37) vs 1.32 (1.40 / 1.22) | 0.05 vs 0.60 | %2.5 vs %7.3 | — |
G4 seçimde +0.08 ama son 11 ayda bacağı öldürüyor → red.

## Post-hoc: IN_LONG (para girişi long kuralı) üçlünün boğa bacağı olarak
| boğa bacağı | piyasada | bacak Sharpe seçim / 11 ay | üçlü seçim (yarılar) | üçlü 11 ay | son 3 ay | DD |
|---|---|---|---|---|---|---|
| TREND_LONG (mevcut) | — | 1.32 / 0.60 | 2.16 (2.60 / 1.60) | 1.78 (+%62) | +%16.2 | −19.6 |
| IN_LONG BASE 72 s | %9 | 0.96 / 0.89 | 2.13 (2.22 / 2.09) | 2.00 (+%76) | +%26.1 | −18.7 |
| IN_LONG TREND 72 s | %7 | 1.23 / 1.44 | 2.17 (2.28 / 2.08) | 2.26 (+%90) | +%30.3 | −17.9 |
| IN_LONG MACRO 72 s | %6 | 1.44 / 1.43 | 2.34 (2.48 / 2.20) | 2.25 (+%94) | +%33.0 | −18.4 |
| 24 s varyantları (3) | %3–4 | 0.59–0.77 / 0.38–1.13 | 1.94–1.96 | 1.79–2.15 | | |
| TREND_LONG + IN_LONG (72 s, 3 bağlam) | | | 2.22 / 2.23 / 2.35 | 1.90 / 2.05 / 2.04 | | |

Ön kayıtlı aday kuralı: **sağlanmadı** (BASE/72 s seçimde −0.03, TREND/72 s +0.01; 6 varyantın yalnız 1'inde seçim iyileşmesi > 0).
Okuma: seçim döneminde IN_LONG, TREND_LONG'dan iyi değil; seçimdeki +0.18 MACRO/72 s'yi seçmekten geliyor. Son 11 ayda bütün 72 s varyantları
üçlüyü +0.22…+0.48 iyileştiriyor ama bu dönem fikrin motivasyonu (görülmüş). TREND_LONG + IN_LONG karışımı üç 72 s bağlamında da her iki dönemde
hafif iyileşme veriyor (seçim +0.06…+0.19, 11 ay +0.12…+0.27): en az seçilmiş bulgu bu. Bacak piyasada %6–9 kalıyor; eşit riskte işlem anında
kaldıraç yüksek. Kanıt değil; en fazla paper/forward izleme adayı.

**Düzeltme notu (2026-10-18, sonradan bulundu):** `tools/money_flow.py` OIZ'yi `sum_open_interest_value` (USD) ile hesaplıyor; USD değeri fiyatla mekanik
olarak birlikte hareket eder, bu yüzden IN_LONG'un "OI artıyor" koşulu kısmen "fiyat artıyor" demek. IN_LONG sonuçları bu kirlilikle okunmalı.
Yeni tercüman (`tools/market_story.py`) OI'yi kontrat (coin) adediyle ölçüyor. K2/C4 zaten coin adedi kullanıyor (etkilenmiyor).
