# "Tutarlı coinleri seç" ileriye dönük testi — ön kayıt (2026-10-16, sonuçlardan önce)

Soru (kullanıcı): her zaman tutarlı davranan altcoinleri seçmek, ileride de iyi çalışan bir sepet verir mi? Araç `tools/crowd_consistent.py`,
veri ve kitaplar `crowd_serious20` ile aynı (20 ciddi alt, taker, coin başına tam ağırlık), iki sinyal: OWN ve BTCSIG_BTCREG.

## Yıllık ileriye kayan seçim
Her yılbaşı Y ∈ {2024, 2025, 2026} (2026 = 2026-01-01 → 2026-10-14), yalnız Y'den önceki veriyle (2022-03'ten):
- Uygun coin: Y'den önce en az 2 tam takvim yılı (365+ gün/yıl) verisi olan.
- TUTARLI: Y'den önceki her tam takvim yılında Sharpe > 0 VE tüm geçmiş Sharpe ≥ 0.5.
- EN İYİ (karşılaştırma): geçmiş Sharpe'ı en yüksek k coin (k = TUTARLI sayısı).
Y yılında eşit ağırlıklı sepet getirisi raporlanır. Karşılaştırmalar: aynı yıldaki tüm uygun coinler (ALL) ve aynı sayıda rastgele
seçilmiş uygun coin (2000 çekiliş, p = rastgelenin TUTARLI'yı geçme oranı). Ayrıca geçmiş Sharpe ile Y Sharpe'ı arasındaki sıra korelasyonu.

## Karar
TUTARLI işe yarar sayılır ancak: üç yılın toplamında (2024+2025+2026 birleşik) Sharpe > ALL ve rastgele p ≤ 0.10, en az 2/3 yılda
TUTARLI ≥ ALL. Aksi halde "tutarlılık seçimi ileriyi göstermiyor" — kapalı yollara eklenir.
