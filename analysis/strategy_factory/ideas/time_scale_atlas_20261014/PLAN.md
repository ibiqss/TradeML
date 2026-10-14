# Zaman ölçeği atlası — ön kayıt (2026-10-14, sonuçlar hesaplanmadan)

Soru: piyasa hangi zaman ölçeğinde ve hangi "saatte" öngörülebilir? Strateji araması değil, betimleyici öngörülebilirlik haritası.
CROWD_MA200 bu çalışmada değişmez (forward kilidi sürer). Bütün tarih önceden incelendi → sonuçlar keşif düzeyindedir.
Araç `tools/time_scale_atlas.py`. Veri: refresh_20261011 5 dakikalık perp OHLCV + taker akışı + 5m metrikler (OI, kalabalık ve top-trader
oranı) + funding; BTC/ETH/SOL; 2022-01 → 2026-10-11 (ölçüm 2022-03'ten).

## Saatler (her biri ortalama ~24 bar/gün olacak şekilde, nedensel)
- TAKVİM: her saat başı (12 adet 5m bar).
- HACİM: 5m quote hacmi / son 30 günün saatlik ortalama quote hacmi; birikimli toplam her tam sayıyı geçtiğinde yeni bar.
- OYNAKLIK: 5m log getiri karesi / son 30 günün saatlik ortalama varyansı; aynı birikim kuralı.
Ufuklar h ∈ {1, 4, 8, 24, 72, 168} bar ("saat eşdeğeri").

## Özellikler (sabit, her saatte kendi barlarıyla hesaplanır)
mom24 (son 24 bar log getirisi), mom_h (son h bar getirisi, ufukla eşleşik), flow4 (son 4 bar Σ taker delta / Σ hacim), oi24 (son 24 bar log OI
değişimi), crowd_z (global hesap L/S oranının 90 gün z'si), top_z (top-trader pozisyon oranının 90 gün z'si), volr (son 24 bar getiri std /
son 720 bar std), funding (son ödenen funding oranı).

## Ölçüm
- Her (özellik, ufuk, saat): her coin ve her takvim ayında özellik ile sonraki h bar log getirisi arasındaki Spearman korelasyonu; ay-coin
  ortalaması, aylar arası t (aylar yaklaşık bağımsız; h ≤ 168 bar ≈ 1 hafta), iki yarı (2022-03 → 2024-06, 2024-07 → 2026-10) işaret tutarlılığı.
  BH-FDR bütün 144 test üzerinde (q ≤ 0.10).
- Ekonomik çeviri: özellik beşte birliklerinde (ay içi) üst − alt sonraki getiri farkı (bps, IC işaretine göre yönlü); 20 bps gidiş-dönüşle kıyas.
- S1 (hangi ufuklarda): IC'nin ufukla değişimi (sönüm eğrisi).
- S2 (hangi koşullarda kayboluyor): TAKVİM saatinde, her (özellik, ufuk) için IC'nin yüksek/düşük oynaklık (volr medyanı), trend (|mom24| üst/alt
  üçte bir) ve hacim (24 bar hacminin 30 g ortalamasına oranı medyanı) rejimlerinde ayrı hesaplanması.
- S3 (aktivite saati daha mı iyi): aynı (özellik, ufuk) için HACİM ve OYNAKLIK saatindeki |IC| − TAKVİM saatindeki |IC|; aylık blok bootstrap
  (1000) ile güven aralığı; aynı işaret şartı.
- Ömür (alpha'nın ömrü sabit mi): IC'nin ufukla sönümü yüksek ve düşük oynaklıkta ayrı; yarılanma ufku raporlanır.

## Karar (yalnız sonraki adımı seçmek için)
Bir (özellik, saat, ufuk) "aday ölçek": BH q ≤ 0.10, iki yarıda aynı işaret, beşte birlik farkı > 20 bps. Aday yoksa: bu veri ve bu özelliklerle
öngörülebilirlik zaman ölçeğinden bağımsız olarak maliyetin altında kabul edilir.
