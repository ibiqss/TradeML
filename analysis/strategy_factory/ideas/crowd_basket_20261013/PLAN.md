# Farklı kaynaklı sepet — plan (2026-10-13, sonuç hesaplanmadan)

Amaç: aynı sinyalin varyantları yerine birbirinden farklı kaynaklı kollarla sepet. Araç `tools/crowd_basket.py`. Keşif seviyesi.

## Kollar (günlük net getiri, maliyet + funding dahil)
- A — CROWD_MA200: tools/crowd_forward.py kuralı (kalabalığa karşı, 200g SMA, ters tarafa yarım boyut; ±1/3 / coin).
- B — TOP_FOLLOW: top-trader POZİSYON L/S z'sinin (toptrader_z) 24h ortalaması > 1.5 → long, < −1.5 → short; günlük 00:00 UTC,
  24h, ±1/3 / coin, 10 bps + funding (agent_crowd_sources C2, L24 k1.5). **Uyarı: bu kolun sepete alınması testi gördükten sonra
  önerildi (P1 ile ilişkisiz ve testte pozitif); bu yüzden B'li sepetler kısmen sonradan bakılmıştır.**
- C — TREND_LONG: library.parquet ARCH_TREND_LONG (%15 vol hedefli long-only TSMOM).

## Ağırlıklar (yalnız seçim dönemi 2023-03-01 → 2025-10-31 ile; top-trader verisi 2023'ten)
EW (eşit), IV (ters oynaklık), ERC (eşit risk katkısı, seçim kovaryansı). Günlük sabit ağırlığa yeniden dengeleme (kollar arası netleşme
ve yeniden dengeleme maliyeti yok sayılır). Sepetler: A+B+C ve A+C (yalnız önceden belirlenmiş kollar).
**Ana seçim: ERC(A+B+C).** Raporlanır: her kol ve sepet için seçim / test (2025-11-01 → 2026-10-11) / son 3 ay toplam, Sharpe, maks DD,
yıllar; kollar arası korelasyon (seçim ve test). Karşılaştırma: A tek başına.
