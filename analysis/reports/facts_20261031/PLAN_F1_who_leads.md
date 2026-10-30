# Olgu 1 — retail mi fiyatı takip ediyor, fiyat mı retail'i? (2026-10-31, sonuçlardan önce)

Tür: betimleyici olgu, işlem kuralı ve kabul kapısı yok. Veri: BTC/ETH/SOL, 2022-03-01 → 2026-10-14, saatlik ızgara (bilindiği an kuralları
research_core ile aynı: 1h kapanış açılış + 1 s, global hesap L/S oranı create_time + 5 dk, bayatlık 2 s).

Ölçümler (sabit):
1. Öncülük–gecikme: corr(Δlog oran_t, getiri_{t+k}), k = −48 … +48 saat; ayrıca günlük çözünürlükte k = −7 … +7 gün. k < 0 = fiyat önce.
2. Tepki payı: 24 saatlik Δlog oranın geçmiş getirilerle (1, 4, 24, 72, 168 s) doğrusal regresyon R²'si; katsayı işaretleri.
3. Ayrıştırma: oran z-seviyesi (90 gün z, CROWD'un girdisi) = geçmiş getirilerle açıklanan kısım + artık. Her bileşenin sonraki 24 s getiriyle
   korelasyonu (00:00 karar anlarında, coin başına ve havuzlu; bloklu bootstrap %90 güven aralığı, blok 10 gün).
Okuma kuralı: CROWD'un ters etkisi artıktan geliyorsa retail'in fiyattan bağımsız "fikri" yanlış; tepki kısmından geliyorsa CROWD aslında
gecikmeli fiyat etkisinin (momentum / geri dönüş) aynasıdır.
