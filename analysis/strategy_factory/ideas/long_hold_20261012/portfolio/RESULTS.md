# Trend-long + K2/C4 birleşimi (2026-10-12, betimleyici, kanıt değil)

Araç `tools/trend_k2c4_portfolio.py`; ham trend_k2c4.json. Pencere 2022-03 → 2026-10. Trend kolu: vol hedefli long-only TSMOM
(%15/coin). K2/C4 kolu: yapısal stop, K2 168h, C4 72h, işlem başı notional = F × özsermaye, 20 bps, funding, saatlik MTM;
coin başına tek açık K2/C4 pozisyonu (107 işlem, 27'si atlandı). Getiriler günlük bileşik.

| | yıllık % (aritmetik) | Sharpe | maks DD % | 2022 | 2023 | 2024 | 2025 | 2026 (Eki'ye kadar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| trend tek | 7.5 | 1.08 | −7.1 | −2.4 | 24.1 | 9.8 | 2.2 | 2.9 |
| K2+C4 tek, F 0.25 | 19.3 | 1.54 | −12.3 | 55.5 | 8.2 | 5.4 | 18.7 | 11.6 |
| **trend + K2/C4, F 0.25** | **26.8** | **1.85** | **−12.6** | 51.8 | 34.2 | 15.7 | 21.3 | 14.9 |
| trend + K2/C4, F 0.5 | 46.1 | 1.76 | −24.0 | 125.1 | 44.7 | 21.7 | 42.0 | 27.8 |

Korelasyon trend ↔ K2/C4: günlük 0.02, aylık −0.10. K2/C4 günlerin %18'inde PnL üretiyor.

Uyarılar:
- K2/C4 parametreleri 2022-03 → 2024-07'de seçildi; 2022–2024H1 örneklem içi. Test dönemi 2024-07 → 2026-10 (2025: +21.3, 2026: +14.9).
- Bu araştırma simülasyonu yapısal stop ve bileşik getiri kullanıyor; motor (sabit %3 stop, sabit 2 000 USDT, ayrı cüzdanlar) aynı
  işlemlerde F 0.2 karşılığı ~%11/yıl aritmetik verdi (engine/RESULTS.md). Mutlak seviyeler motor yapısal stop desteğiyle yeniden ölçülmeli.
- F seçilmedi, yalnız gösterildi; düşüş F ile orantılı büyüyor.
