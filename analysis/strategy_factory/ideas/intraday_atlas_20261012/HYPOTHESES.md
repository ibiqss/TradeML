# Intraday aile atlası (5m) ve edge zaman profili — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/intraday_atlas.py`. Veri: refresh_20261011 perp 5m (taker hacimleri), OI 5m, spot 1h (taker), saatlik
özellikler `tools/combo_context_study.py`. 2022-01'den yüklenir; karar 2022-03-01 → 2026-10-11 her 5m kapanışı. Bilinme zamanı:
5m mum açılış + 5 dk; OI anlık görüntü zaman damgasında; saatlik özellikler kendi bilinme zamanında (as-of).

## İmpuls ve aileler (u = işaret(son 15 dk log getiri); u = 0 olan noktalar dışarıda; z: 5m serilerde son 30 g, saatlik serilerde 90 g)
G1 impuls büyüklüğü: |z(15 dk getiri)| ≥ 2 büyük, 1–2 orta, < 1 küçük.
G2 perp akış: u · z(15 dk Σdelta/Σhacim): ≥ 0.5 destek, ≤ −0.5 karşı, arası nötr.
G3 spot akış (son tamamlanan saat): u · z(1 saat spot CVD oranı), aynı eşikler.
G4 OI: z(15 dk log OI değişimi) ≥ 0.5 birikim, ≤ −0.5 çözülme.
G5 büyük trend: u · TSMOM ≥ 0.5 trendle, ≤ −0.5 trende karşı, arası yatay.
G6 önceki saat: u · z(impulstan önceki 60 dk getiri) ≥ 0.5 devam, ≤ −0.5 dönüş, arası nötr.
G7 oynaklık: std(son 12 mum)/std(son 288 mum) ≥ 1.5 yüksek, ≤ 0.7 düşük.
G8 seans (UTC saat): 0–7 Asya, 8–13 Avrupa, 14–23 ABD.

## Ölçüm
Hücreler: seviye 1 (24) ve seviye 2 (28 çift × 9 = 252). Yön: TAKİP (u) ve FADE (−u). Ufuk: 15 dk, 30 dk, 1 saat, 4 saat.
Giriş karar mumunun kapanışı, çıkış ufuk sonundaki kapanış, stop yok, funding yok sayılır (≤ 4 saat).
Olaylar çakışabilir (her uygun 5m nokta); ortalama olay başına; t = güne göre kümelenmiş SE. Maliyet: taker 20 bps (şart),
maker 4 bps (yalnız bilgi; dolum modellenmedi).

## Keşif (eğitim 2022-03-01 → 2024-07-01) ve test (2024-07-01 → 2026-10-11)
Keşif: olayların düştüğü farklı gün ≥ 100, taker net > 0, t ≥ 3.0 (hücre × yön × ufuk). Test: gün ≥ 50, taker net > 0,
tek yönlü p ile keşfedilenler üzerinde BH q ≤ 0.10 → GEÇTİ. Aynı kural maker 4 bps ile ayrıca "MAKER_GÖSTERGE" olarak raporlanır.
Keşfedilen her hücre için brüt getiri eğrisi: 5, 15, 30 dk, 1, 2, 4, 12, 24 saat (eğitim ve test ayrı).
