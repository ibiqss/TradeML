# Olgu 1 — retail fiyatı takip ediyor, fiyat retail'i değil (2026-10-31)

Plan: [PLAN_F1_who_leads.md](PLAN_F1_who_leads.md) (commit 54422e74). Araç `tools/fact_who_leads.py`, ham `raw/fact_who_leads.json`. 2022-03 → 2026-10, BTC/ETH/SOL.
Betimleyici; işlem kuralı yok. Ayrıştırma regresyonu tüm dönemde kuruldu (örneklem içi).

**1. Önce fiyat hareket ediyor, retail arkasından ters tarafa geçiyor.**
| | fiyat 1 s önce → oran (saatlik korelasyon) | aynı gün (günlük) | oran → sonraki 1–3 s / 1–3 gün fiyat |
|---|---|---|---|
| BTC | −0.40 | −0.64 | −0.01 / −0.01 … −0.06 |
| ETH | −0.32 | −0.62 | −0.02 / −0.01 … −0.04 |
| SOL | −0.22 | −0.40 | −0.01 / −0.05 |
Fiyat yükselince retail hesapları short'a döner (ya da long kapatır), düşünce long açar: tepkisel, harekete karşı işlem yapan bir kitle.
Oran değişimi sonraki fiyatı neredeyse hiç öncelemiyor.

**2. Retail'in pozisyon değişiminin yarısı geçmiş fiyatla açıklanıyor.** 24 saatlik oran değişiminin R²'si geçmiş getirilerle: BTC 0.49, ETH 0.45,
SOL 0.21. En büyük katsayı son 24 saatin getirisinde (negatif).

**3. CROWD'un ters etkisi tamamen retail'in fiyattan bağımsız kısmından geliyor.** 00:00'daki oran z-seviyesinin sonraki 24 s getiriyle korelasyonu:
| bileşen | havuzlu korelasyon (%90 GA) |
|---|---|
| tam z (CROWD'un girdisi) | −0.049 (−0.073, −0.026) |
| geçmiş fiyatla açıklanan kısım | +0.001 (−0.028, +0.029) |
| artık (fiyattan bağımsız kısım) | **−0.059 (−0.085, −0.030)** |
Üç coinde de aynı tablo. CROWD gizli bir momentum ya da geri dönüş etkisi değil: retail'in fiyata tepkisinin ötesinde kendi "fikriyle" açtığı
pozisyon yanlış çıkıyor. Fiyata tepki kısmı sinyale bir şey katmıyor, sadece gürültü ekliyor.

Bu olgudan doğan hipotez (ayrı ve önceden kayıtlı test ister): z-seviyesinden geçmiş fiyat etkisini **nedensel (geriye dönük kayan)** regresyonla çıkaran
"artık CROWD" sinyali, ham CROWD'dan daha temiz olabilir (örneklem içi korelasyon −0.049 → −0.059).
