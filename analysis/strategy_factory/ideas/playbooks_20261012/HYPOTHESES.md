# Katmanlı playbook'lar — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/playbook_study.py`; özellikler `tools/combo_context_study.py` ile aynı (bilinme-zamanı ızgarası,
z = 90 g). Her playbook: BAĞLAM (rejim) → KURULUM (pozisyonlanma) → TETİK (fiyat, saatlik) → TEYİT (akış) → STOP (yapısal) → ÇIKIŞ (süre).
Uyarı: 2022-03 → 2026-10 verisinin tamamı daha önce başka testlerde görüldü; K1/K3 kurulumları combo S5/S3'e benziyor (S5/S3
sonuçları görülmüştü). Gerçek doğrulama ancak motor + forward ile olur.

## Ortak yürütme
Kurulum saatlik ızgarada aranır; tetik kurulumdan sonraki W saat içinde ilk saatlik kapanışta; teyit tetik anında kontrol edilir.
Giriş tetik mumunun kapanışı. Stop sonraki saatlik mumlarda kontrol edilir: LONG düşük ≤ stop → çıkış min(açılış, stop); SHORT ayna.
Değilse H saat sonra kapanışta çıkış. Net = yön × getiri − 20 bps − yön × (tutulan sürede ödenen funding).
Aynı coinde pozisyon kapanmadan yeni giriş yok. "Önceki 4h zirve" = son 4 saatlik mumun en yükseği (tetik mumu hariç).

| kod | yön | bağlam | kurulum | tetik (W) | teyit | stop | H |
|---|---|---|---|---|---|---|---|
| K1 trend flush reclaim | LONG | TSMOM ≥ 0.5 | 24h getiri z ≤ −1, OI 24h z ≤ −0.5, funding z ≤ 0 | kapanış > önceki 4h zirve (12h) | taker alış 4h > 0.5 | son 24h dibi | 72 |
| K2 düşüş trendinde rahatlama fade | SHORT | TSMOM ≤ −0.5 | 72h getiri z ≥ 1, OI 72h z ≥ 0.5, funding z ≥ 0 | kapanış < önceki 4h dip (12h) | taker alış 4h < 0.5 ve Coinbase primi z ≤ 0 | son 24h zirvesi | 72 |
| K3 yüksek vol kapitülasyon dönüşü | LONG | TSMOM ≤ 0 ve rv7g/rv90g ≥ 1.25 | 24h getiri z ≤ −2, OI 24h z ≤ −1.5, funding z ≤ 0 | kapanış > önceki 4h zirve (12h) | taker alış 4h > 30 g medyanı | son 24h dibi | 72 |
| K4 spot öncülüğünde kırılım | LONG | TSMOM ≥ 0.5 | kapanış 20 g zirvesinin 1 günlük vol yakınında (dist ≥ −1) | kapanış > önceki 20 g zirve (aynı mum) | Coinbase primi z ≥ 0.5, funding z ≤ 1, OI 24h > 0 | son 24h dibi | 72 |
| K5 kaldıraçlı sahte kırılım | SHORT | TSMOM ≤ 0.25 | son 8h içinde kapanış > o anki 20 g zirve | kapanış < kırılan seviye (8h) | (funding z ≥ 0.5 veya premium z ≥ 1) ve taker alış 4h < 0.5 | kırılımdan beri en yüksek | 48 |
| K6 sahte kırılım aşağı | LONG | TSMOM ≥ −0.25 | son 8h içinde kapanış < o anki 20 g dip | kapanış > kırılan seviye (8h) | (funding z ≤ −0.5 veya premium z ≤ −1) ve taker alış 4h > 0.5 | kırılımdan beri en düşük | 48 |
| K7 BTC öncülüğünde alt yetişmesi (ETH/SOL) | LONG | BTC TSMOM ≥ 0.5 | BTC 24h getiri z ≥ 1.5, coin 24h − BTC 24h ≤ −1% | coin kapanış > önceki 4h zirve (8h) | coin taker alış 4h > 0.5, coin OI 4h > 0 | son 24h dibi | 24 |
| K8 short squeeze ateşlemesi | LONG | TSMOM ≥ 0 | funding z ≤ −1, global L/S z ≤ −1 | kapanış > önceki 24h zirve (24h) | OI 4h < 0 ve taker alış 4h > 0.55 | son 24h dibi | 48 |

Combo S8 (sıkışmadan akışlı kırılım, 72h) değiştirilmeden yanında raporlanır (görülmüş, bu ailenin FDR'ına girmez).

## Geçme şartları (hepsi)
1. Güne göre kümelenmiş t (net getiri) ile BH q ≤ 0.10, 8 playbook üzerinde.
2. Net ortalama H1 (2022-03 → 2024-07) ve H2 (2024-07 → 2026-10) ikisinde de > 0, her yarıda ≥ 15 olay.
3. Zamanlama izi: girişi 4 saat geciktirmek (aynı stop ve çıkış süresi) net ortalamayı düşürmeli.
Geçenler bizim motorumuzdan (run_economic_engine, tools/idea_engine_screen.run_set) geçirilir; geçmeyenler ayarlanıp tekrar denenmez.
