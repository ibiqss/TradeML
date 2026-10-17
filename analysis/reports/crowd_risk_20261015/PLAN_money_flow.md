# Para giriş / çıkış zamanlaması (CROWD'dan bağımsız) — ön kayıt (2026-10-18, sonuçlardan önce)

Soru (kullanıcı): piyasaya para girmeye ve çıkmaya başladığı anları hacim, açık pozisyon ve akışla okuyup hareketin başında yön alabilir miyiz?
Araç `tools/money_flow.py`. Kalabalık oranı (CROWD girdisi) KULLANILMAZ. BTC/ETH/SOL perp; karar her 4 saatte (00, 04, …, 20 UTC); taker 10 bps/taraf
(momentum girişi hız ister) + gerçek funding; coin başı 1/3 sermaye; aynı coin ve aynı kuralda çakışan işlem açılmaz.
Dönemler: seçim 2022-03 → 2025-10 (yarılar 2022-03 → 2023-12 / 2024-01 → 2025-10), test 2025-11 → 2026-10-14.

## Ölçüler (karar anında bilinen, son 4 saat)
- VR = 4 saatlik vadeli quote hacmi / aynı 4 saatlik dilimin son 30 gündeki medyanı (gün içi mevsimsellik arındırılmış).
- OIZ = OI'nin 4 saatlik log değişiminin 90 günlük z'si (yeni pozisyon girişi > 0, kapanış < 0).
- TB = vadeli taker alım payı − 0.5; STB = spot taker alım payı − 0.5; SP = spot / vadeli quote hacim oranının 90 günlük z'si.
- R4 = 4 saatlik getiri; BRK = kapanış son 24 saatin en yükseği üstünde (+1) / en düşüğü altında (−1).
- Dış para: STAB = toplam stablecoin arzının 14 günlük % değişimi (gün D, D+1 01:00'da bilinir) > 0 → giriş rejimi.

## Kurallar (yön önceden sabit, eşikler sabit)
- IN_LONG (yeni para long'a giriyor): VR ≥ 2, OIZ ≥ 1, R4 > 0, BRK = +1, TB > 0, STB > 0 → long.
- IN_SHORT (yeni para short'a giriyor): VR ≥ 2, OIZ ≥ 1, R4 < 0, BRK = −1, TB < 0, STB < 0 → short.
- OUT_FLUSH (para çıkıyor, zorunlu kapanış): VR ≥ 2, OIZ ≤ −1.5, |R4| 90 günlük z ≥ 2 → hareketin TERSİ (tasfiye sonrası dönüş).
- SPOT_LED (gerçek para spot'tan giriyor): SP ≥ 1.5, VR ≥ 1.5, STB işareti = R4 işareti → R4 yönünde.
Bağlam varyantları: BASE; +MACRO (long yalnız STAB > 0, short yalnız STAB ≤ 0); +TREND (yön, 4 dönemli TSMOM işaretiyle aynıysa).
Tutma H ∈ {24, 72} saat. Toplam 4 × 3 × 2 = 24 test.

## Kabul (hepsi)
İşlem başı net ortalama seçimde > 0 ve gün kümeli t ≥ 2; iki yarı da pozitif; seçimde ≥ 30 işlem; test ortalaması > 0; zamanlama şansı testi: her işlem
için aynı coin, aynı ay, aynı yönde rastgele bir 4 saatlik karar anı (500 tekrar) — p ≤ 0.05; 24 test üzerinde Holm ≤ 0.10. CROWD P3 ile günlük
korelasyon raporlanır.
