# Sıkışmadan kırılım + trend sürme — plan (2026-10-13, sonuç hesaplanmadan)

Amaç (kullanıcı): şimdiki ve önümüzdeki piyasada kazandıracak, yönü önceden bilmeden piyasanın kırdığı yöne giren ve hareketi süren sistem.
Keşif seviyesi. Araç `tools/compression_breakout.py`. Veri: perp 1h → günlük OHLC (UTC), gerçek funding, 2022-01'den.

## Kural (coin başına, günlük kapanışta karar, ertesi açılışta değil — kapanışta giriş)
- Aralık: önceki N günün en yüksek tepesi (RH) ve en düşük dibi (RL).
- Sıkışma filtresi (seçilebilir): 14g gerçekleşen oynaklık / 180g medyanı ≤ 0.85.
- Teyit (seçilebilir): OI 3 günlük değişim > 0 (kırılımla yeni pozisyon açılıyor).
- Giriş: kapanış > RH → LONG; kapanış < RL → SHORT (coin düzken).
- İlk stop: aralığın orta noktası ((RH+RL)/2). İz süren stop: LONG için en yüksek kapanış − m × ATR(14), yalnız yukarı taşınır
  (SHORT ayna). Stop gün içi dip/tepe ile kontrol edilir, dolum min/max(açılış, stop).
- Boyut: işlem başı özsermayenin %1'i risk (giriş − ilk stop mesafesine göre), notional coin başına en çok 2x özsermaye; 3 coin aynı cüzdan.
- Maliyet: 10 bps/taraf + funding.

## Izgara ve seçim
N ∈ {10, 20, 30} gün × sıkışma {yok, var} × m ∈ {2, 3, 4} × teyit {yok, OI} = 36 nokta.
Seçim dönemi 2022-03-01 → 2025-11-01; ölçüt: seçim dönemi günlük getiri Sharpe'ı; en iyi noktanın ve tek adım komşularının medyanı (plato).
Test: **2025-11-01 → 2026-10-11 (son 11 ay), dokunulmadan.** Raporlanır: test toplam %, Sharpe, maks DD, işlem sayısı, kazanma oranı,
ortalama kazanç/kayıp; 36 noktanın test dağılımı (medyan, pozitif payı); al-tut ve TREND_LONG ile karşılaştırma; yıllar.
Ek: bugünkü (veri sonu) aralık seviyeleri ve sıkışma durumu, seçilen kuralla BTC/ETH/SOL için.
