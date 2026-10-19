# 15 dakikalık kırılım + sabit TP %2 / SL %1.2 (gösterilen platform stratejisinin mantığı) — ön kayıt (2026-10-19, sonuçlardan önce)

Kaynak: kullanıcının gösterdiği ekran ("Hızlı Kırılım 15m", "Dengeli Kırılım 15m"; TP %2, SL %1.2, %50 isabet, 10x; memecoin'ler). Tam tanımları bilinmiyor;
iki makul yorum önceden sabitleniyor. Önceki kırılım testleri (15M workbench, 1h/1d Donchian/indikatör taramaları) maliyete yenilmişti; burada fark sabit braket.
Veri: BTC/ETH/SOL perp 5m (refresh_20261014) → 15m barlar; memecoin verisi yok. Araç `tools/breakout15m.py`.
Giriş: sinyal barından sonraki 15m açılış. Çıkış: TP (+%2, limit = maker 1.8 bps) / SL (−%1.2, piyasa = taker 5 bps + 1 bp kayma) / 48 s sonra piyasa.
Giriş taker 5 bps. Yol 5m barlarla, aynı barda TP ve SL ise önce SL. Coin başına tek pozisyon.
- B1 hızlı: 15m kapanış > önceki 20 barın en yükseği ve 15m hacim > önceki 20 bar ortalamasının 1.5 katı → LONG; ayna → SHORT.
- B2 dengeli: 15m kapanış > önceki 96 barın (24 s) en yükseği ve 1h EMA50 eğimi (son 1h EMA50 > 4 saat önceki) yukarı → LONG; ayna → SHORT.
Dönemler: seçim 2022-03 → 2025-10 (yarılar 2024-01), son 11 ay 2025-11 → 2026-10-14.
Boş hipotez: aynı braket, aynı coin / aynı ay / aynı yön rastgele 15m girişi (300 tekrar) — braketin geometrisi ve maliyeti aynı, yalnız zamanlama farklı.
Kabul: seçimde net ortalama > 0, gün kümeli t ≥ 2, rastgeleden yüksek (p ≤ 0.05), iki yarı > 0; son 11 ay net > 0; Holm 2 test.
