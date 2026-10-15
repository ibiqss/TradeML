# C — CROWD_MA200'e zamanla daralan stop — ön kayıt (2026-10-15, sonuçlardan önce)

Kaynak: dış eleştiri ("time-decay stop"). Önceki bulgu: sabit 1.5×ATR stop 24 saatlik tutmada neredeyse hiç tetiklenmiyor (crowd_risk_20261013).
Araç `tools/crowd_timestop.py`. Motor: crowd_volclock günlük saat 5m motoru (BTC/ETH/SOL, eşit ağırlık, 10 bps/taraf, funding).
- Her 00:00 kararında ağırlık ≠ 0 ise giriş fiyatı P0 = 00:00 kapanışı, σ = son 30 günün günlük getiri std'si × P0 (yalnız geçmiş).
- Stop mesafesi zamanla doğrusal daralır (t = girişten bu yana saat, 0–24):
  - TD_HARD: 2σ → 0 (24. saatte giriş fiyatı)
  - TD_SOFT: 2σ → 1σ
  - Karşılaştırma: FIXED 2σ (daralmayan) ve stopsuz (BASE).
- Stop 5m low/high ile tetiklenir, dolum stop seviyesinden (açılış stop'un ötesindeyse açılıştan); stop sonrası bir sonraki 00:00 kararına kadar düz.
  Çıkış ve yeniden giriş 10 bps/taraf.
- Değerlendirme ve karar crowd_sizing ile aynı: risk eşitli; seçimde Calmar ve Sharpe stopsuzdan iyi VE son 11 ayda Sharpe ≥ stopsuz − 0.1.
  Raporlanan ayrıca: stop tetiklenme oranı, stoplanan işlemlerin stoplanmasaydı 24 saatlik getirisi (kaçırılan).
