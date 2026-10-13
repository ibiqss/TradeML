# Son 40 günden çıkan hipotezler — geçmişte sınama planı (2026-10-13, sonuç hesaplanmadan)

Hipotezler 2026-09-01 → 2026-10-12 gözlemlerinden çıkarıldı; bu yüzden ana sınama ondan ÖNCEKİ dönemde: **2022-03-01 → 2025-08-31**.
Son 11 ay (2025-11-01 → 2026-10-11) yalnız bilgi için. Araç `tools/lessons40.py`. Günlük 00:00 UTC karar, özellikler
`tools/combo_context_study.py` (z = 90 g). z24 = 24h ortalaması. Olaylar coin başına ufuk boyunca çakışmaz.
İleri getiri yönle çarpılır (short = −getiri); 20 bps maliyet düşülür. t = haftalık kümelenmiş.

| kod | koşul (t anında) | yön | ufuk |
|---|---|---|---|
| H1 akıllı para çıkıyor | top-trader z24 son 10 günde ≥ 2.0 düştü ve şimdi < 0 | SHORT | 3 g, 7 g |
| H2 kalabalık long + ABD satıyor | kalabalık z24 ≥ 1 ve Coinbase primi z ≤ −1 | SHORT | 3 g, 7 g |
| H3 rally sonrası kaldıraç temizliği | son 14 g getiri ≥ +%10, funding z ≤ −0.5, OI 72h z ≤ −0.5 | SHORT | 3 g, 7 g |
| H4 sıkışma kurulumu | kalabalık z24 ≤ −1 ve top-trader z24 ≥ 1 | LONG | 3 g, 7 g |
| H5 kalabalık long, akıllı para değil | kalabalık z24 ≥ 1 ve top-trader z24 ≤ 0 | SHORT | 3 g, 7 g |
Okuma kuralı: bir hipotez "geçmişte doğrulandı" = ana sınama döneminde ≥ 20 olay, net ortalama > 0, t ≥ 2 (her iki ufuktan en az biri),
10 testte BH q ≤ 0.10. Ayrıca CROWD_MA200 ve TOP_FOLLOW ile örtüşme payı raporlanır (yeni bilgi mi, aynı sinyal mi).

## Güncelleme (2026-10-13, sonuç hesaplanmadan, kullanıcı isteği: 40 gün az, 6 ay olsun)
- Keşif penceresi: **2026-04-11 → 2026-10-11** (son 6 ay). Ana sınama dönemi buna göre **2022-03-01 → 2026-04-10** olur
  (H1–H5 için yukarıdaki okuma kuralı aynen geçerli). Son 6 ay ayrıca raporlanır.
- Ek tarama (Bölüm B): 12 özellik (kalabalık z24, top-trader z24, Coinbase primi z, funding z, OI 72h z, perp premium z, basis z,
  perp CVD 72h z, spot CVD 72h z, DVOL yüzdeliği, TSMOM, 7 g getiri) için keşif penceresinde günlük, coin havuzlu sıra korelasyonu
  (özellik → sonraki 3 g ve 7 g getiri). |IC|'si en yüksek 3 özellik, keşifteki işaretle, ana sınama döneminde tekrar ölçülür:
  IC, IC'nin haftalık kümelenmiş t'si ve uç beşte birlikler arası getiri farkı. "Genelleşiyor" = işaret aynı ve t ≥ 2.
