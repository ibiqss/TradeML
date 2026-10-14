# Karar sıklığı × tahmin ufku — sonuçlar (2026-10-14; görülmüş tarih, betimleyici)

Plan: PLAN.md (commit e8e66687). Araç `tools/decision_frequency.py`; ham `decision_frequency.json`.
Mumlar 5 dakikalık veriden UTC hizalı kuruldu (1h, 4h, 12h, 1D). Not: OHLCV ve taker hacimleri için birleştirilmiş mum, borsanın aynı aralıktaki
mumuyla matematiksel olarak aynıdır (açılış ilk, kapanış son, yüksek/düşük max/min, hacimler toplam); 4 saatlik mum ek bilgi taşımaz.
Ölçüm yanlılıksız tahminciyle: tam örneklem, çakışmayan karar noktaları, 30 günlük blok bootstrap %90 GA; ekonomik test nedensel üçte birlik kuralı,
yön yalnız ilk yarı IC'sinden, 20 bps + funding.

## Bulgular
- **Karar sıklığı öngörülebilirliği değiştirmiyor.** Aynı (özellik, ufuk) farklı sıklıklarda neredeyse aynı IC: crowd_z 72 saat −0.058 (1h) / −0.062 (4h) /
  −0.062 (12h) / −0.041 (1D); mom_24h 24 saat −0.034 (1h, 4h, 12h). Geriye bakış saat cinsinden sabit tutulunca bilgi aynıdır.
- **Ön kayıtlı "umut verici" ölçütünü geçen tek özellik kalabalık konumlanması, 72 saat ufkunda** (1h, 4h, 12h kararlarda): brüt ~+56 bps, 20 bps sonrası
  ~+36 bps/işlem; ama ikinci yarıda yalnız +2…+4 bps. CROWD kenarıyla aynı kaynak.
- 168 saatte momentumun tersi (IC −0.087, net +27…+35 bps) güçlü görünüyor, ancak zaman ölçeği atlasının rastgele yürüyüş testinde aynı tahminci bu ufukta
  −0.06 sahte IC üretti → büyük kısmı tahminci yanlılığı.
- 24 saate kadar kısa vadeli geri dönüş (mom, akış, OI) istatistiksel olarak gerçek ama net her yerde negatif (−6 … −37 bps): maliyetin altında.
- Mum-yerli özellikler (son mumun getirisi/akışı) hiçbir sıklıkta maliyeti geçmiyor (en iyi: 12h karar, akış 72 saat +11 bps, ikinci yarıda −14).
- 336 saat (1D kararla 14 gün) hücreleri çok az bağımsız gözleme dayanıyor; yorumlanmadı.

## Okuma
Zaman ölçeğini (karar sıklığı ve mum boyu) değiştirmek bu veride yeni bir kenar ortaya çıkarmıyor; tek tutarlı öngörücü 72 saat civarında kalabalık
konumlanması. Bu, CROWD'un neden günlük karar + 1–3 günlük tutmayla çalıştığını da açıklıyor.
