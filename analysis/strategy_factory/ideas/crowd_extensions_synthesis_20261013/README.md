# Kalabalığa karşı (P1) — uzantılar sentezi (2026-10-13; keşif, kanıt değil)

3 paralel ajan; hepsinde seçim ≤ 2025-10, test 2025-11-01 → 2026-10-11 (son 11 ay) dokunulmadan, plan sonuçtan önce.
P1 (taban): Binance global hesap L/S z, 24h ort.; > 0.5 short, < −0.5 long; günlük 00:00 UTC karar, 24h tutma, coin başına ±1/3; 10 bps/taraf + funding.

| uzantı | önceden seçilen | seçim | son 11 ay | son 3 ay | not |
|---|---|---|---|---|---|
| taban P1 | — | +371% / 1.16 / −41% | +46% / 1.17 / −26.5% | +0.5% | bağımsız: +45% / 1.16 / −24% |
| **taraf: 200g SMA filtresi, ters tarafa yarım boyut** | **evet** | +350% / 1.35 / −26% | **+54% / 1.43 / −19%** | +3.0% | bağımsız: +51% / 1.41 / −18%; ızgara 15/15 testte pozitif |
| sinyal kaynağı: bileşik (C7) | evet | Sharpe 1.48 (2023+) | +9% / 0.42 | +1.1% | testte çöktü |
| zamanlama/boyut: saatlik + eşik 1.0 + ters vol | evet | +307% / 1.39 / −26% | +28% / 0.94 / −23% | +5.4% | |
| birleşim: %13 P1 + %87 TREND_LONG | evet | +68% / 1.46 / −7% | +9% / 1.00 / −4.5% | +3.6% | düşük getiri |

Sonradan bakılan (seçilmemiş; yalnız forward'da sınanabilir):
- OI filtresi (yalnız OI 72h z > 0): test +43% / 1.41 / −18%.
- P1 zamanlaması + ters oynaklık boyutu: test +79% / 1.57 / −24% (maruziyet 0.79 vs 0.68).
- Top-trader POZİSYON oranını takip: P1 ile korelasyon ~0, son 3 ayda +11…+28% (seçimde zayıf) → tamamlayıcı aday.

Ortak uyarılar: tek bir 11 aylık ayı testi, testte kazanç short tarafından (long taraf her varyantta ~0 veya negatif);
P1'in Sharpe'ı 2023-03 → 2025-10'da 0.85 (yükseği 2022'den); seçimde en iyi görünen sinyaller testte en kötüleri çıktı.
Forward adayı: **P1 + 200g SMA taraf filtresi (q = 0.5)** — önceden seçilen ve bağımsız doğrulanan tek iyileştirme.
