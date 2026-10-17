# Borsalar arası funding arbitrajı ve CROWD'u başka borsada işlemek — sonuç (2026-10-17)

Plan: `PLAN_xex_funding.md` (commit 2da4544e). JSON: `xex_funding/xex_funding.json`. Baz (borsalar arası fiyat farkı) riski modellenmedi →
Sharpe'lar olduğundan yüksek görünür; getiriler funding farkı − maliyettir. Sermaye = bir bacağın notional'ı.

## 1 — Funding arbitrajı: 0 / 2 kabul
| çift | eşik / maliyet | seçim yıllık net (yarılar Sharpe) | son 11 ay yıllık | yıllık: 2022 / 23 / 24 / 25 / 26 |
|---|---|---|---|---|
| Binance–Hyperliquid | %10, taker | −%6.7 (−2.3 / −9.6) | −%9.7 | — / 1.7 / −7.5 / −11.4 / −10.2 % |
| Binance–Hyperliquid | %10, maker | +%5.9 (11.8 / 3.8) | −%1.2 | — / 13.0 / 6.5 / −0.4 / −1.2 % |
| Binance–Hyperliquid | %20, maker | +%5.3 | −%0.06 | — / 12.1 / 5.2 / 0.2 / −0.1 % |
| Binance–Bybit | %10–40, taker | −%6.1 … +%1.6 | ≤ 0 | yalnız 2022 pozitif |
| Binance–Bybit | %20, maker | +%2.3 | −%0.02 | 10.6 / −0.3 / −0.1 / −0.1 / 0 % |
Taker maliyetle hiçbir ayar pozitif değil. Maker maliyetle Hyperliquid farkı 2023'te yılda ~%13, 2024'te ~%6 kazandırmış, 2025'ten beri sıfır /
negatif — fark arbitrajla kapanmış. Bybit farkı yalnız 2022'de vardı.

## 2 — CROWD aynı kararlarla, funding başka borsadan (betimleyici)
| funding | seçim toplam / Sharpe | son 11 ay toplam / Sharpe | 2023-05'ten seçim sonuna |
|---|---|---|---|
| Binance | +%449 / 1.56 | +%59.1 / 1.55 | +%137 |
| Bybit | +%444 / 1.54 | +%59.1 / 1.55 | +%136 |
| Hyperliquid | +%416 / 1.51 | +%59.0 / 1.55 | +%123 |
Bybit'te işlemek Binance'le neredeyse aynı; Hyperliquid funding'i 2023–25'te CROWD'a ~14 puan (2.4 yılda) daha pahalı, son 11 ayda fark yok.

## Hüküm
Funding arbitrajı REJECTED: 2023–24'te maker emirle gerçek bir fırsattı, bugün kapanmış. CROWD'u Bybit'te ya da (son dönemde) Hyperliquid'de işlemek
getiriyi anlamlı değiştirmiyor — borsa seçimi küçük sermaye / lot / güvenilirlik gibi operasyonel ölçütlerle yapılabilir.
