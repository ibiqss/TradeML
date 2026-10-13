# Kalabalık oranı 5 dakikalık çözünürlükte — plan (2026-10-14, sonuç hesaplanmadan)

Soru (kullanıcı): kalabalık sinyali 1 saat/1 gün dışında 5 dakikada çalışır mı? Araç `tools/crowd_5m.py`. Keşif seviyesi.
Veri: refresh_20261011 metrics_5m (`count_long_short_ratio`, bilinme = create_time + 5 dk), perp 5m kapanış (bilinme = açılış + 5 dk).
Her 5 dk karar; z = oranın son W süredeki ortalama/std'sine göre z-skoru, W ∈ {1 gün (288), 3 gün (864)}.
Kural (kalabalığa karşı): z ≥ k → SHORT, z ≤ −k → LONG, k ∈ {2, 3}; giriş karar mumunun kapanışı; tutma H ∈ {1 s, 4 s, 12 s};
aynı coinde tutma süresi boyunca yeni giriş yok. Net = yön × getiri − maliyet; maliyet iki senaryo: taker 20 bps (şart), maker 4 bps (bilgi).
Seçim 2022-03-01 → 2025-10-31, test 2025-11-01 → 2026-10-11. t = güne göre kümelenmiş. BTC/ETH/SOL havuzlu ve coin bazında.
Okuma: bir hücre (W, k, H) "çalışıyor" = seçimde taker net > 0 ve t ≥ 2, testte taker net > 0. 12 hücre; BH (seçim p'leri) raporlanır.
