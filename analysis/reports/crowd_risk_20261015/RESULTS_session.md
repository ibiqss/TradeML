# Seans profili, OI onaylı giriş, olay saati filtresi — sonuç (2026-10-17/18)

Plan: `PLAN_session.md` (commit 9abcf18c). JSON: `session/crowd_session.json`.

## A — Seans profili (2022-03 → 2026-10)
- Oynaklık ABD açılışında zirve: ortalama |saatlik getiri| BTC 14–16 UTC 42–51 bps (05–08 UTC 24–27), ETH 55–64 (32–35), SOL 77–86 (55–57).
- Ortalama yön: ABD seansı saatleri (14–17 UTC) ortalamada NEGATİF (BTC −2.5 / ETH −4.4 @ 14 UTC, SOL −5.3 @ 17 UTC); yükselişler 21–23 UTC
  (ABD kapanışı sonrası, +2…+4 bps) ve 04–06 UTC (Asya sabahı) saatlerinde.
- CROWD brüt kârının %42'si 13–20 UTC'de (günün 8 saati = %33 taban); en büyük tek saat 18 UTC (%16), 08 ve 12 UTC negatif.

## B — OI onaylı olay girişleri: REJECTED
| varyant | seçim Sharpe / toplam | son 11 ay Sharpe / toplam | M ile korelasyon |
|---|---|---|---|
| B0 eşik geçince hemen, 24 s | 0.16 / +%4.9 | −0.95 / −%8.8 | 0.25 |
| B6 6 saat sonra, koşulsuz | 0.16 / +%4.6 | −0.84 / −%6.9 | 0.32 |
| B6_OI 6 saat sonra, OI arttıysa | 0.29 / +%9.1 | −0.41 / −%2.8 | 0.20 |
Eşik geçiş anında girmek zayıf: CROWD'un kârı ilk geçişten değil, aşırılık sürerken 00:00 kararlarından geliyor.

## C — Olay saati filtresi (M üzerinde): REJECTED
C_SOFT (sabah geçişi ×0.5): seçim 1.61 (2.23 / 0.73), son 11 ay 1.46. C_HARD (×0): 1.58 (2.25 / 0.57), 1.27.

## Ek (betimleyici): aşırılığın yaşına göre karar başı net (tam coin ağırlığı, bps)
| yaş | tüm dönem | seçim | son 11 ay |
|---|---|---|---|
| 1. gün | +26.5 (n 610) | +25.8 | +29.2 |
| 2–3. gün | +28.8 | +29.6 | +25.8 |
| 4–7. gün | +25.4 | +23.9 | +31.3 |
| 8–14. gün | +2.9 | +5.5 | −8.1 |
| 15+ gün | +18.8 | +17.0 | +25.4 |
Kazanç aşırılığın ilk haftası boyunca düzgün; 2. hafta zayıf (iki dönemde de; standart hata ~±11 bps, zayıf kanıt).
