# Seans hipotezi, OI onaylı giriş ve olay saati filtresi — ön kayıt (2026-10-17, sonuçlardan önce)

Hipotezler `RESULTS_anatomy.md` olay çalışmasından ve kullanıcının seans açıklamasından türedi (aynı tarih görülmüş → kanıt değil, forward adayı).
Araç `tools/crowd_session.py`. M = P3 CROWD_MA200 limit emirli (seçim 1.56, yarılar 2.14 / 0.80, son 11 ay 1.55).

## A — Seans profili (betimleyici)
BTC/ETH/SOL saatlik: UTC saatine göre ortalama getiri, ortalama |getiri|, hacim payı (2022-03 → 2026-10, yıllara göre). CROWD (M) kitabının saatlik
kârının UTC saatine göre dağılımı (pozisyon × saatlik getiri − funding; maliyet hariç).

## B — OI onaylı giriş (olay kitabı)
Olay = z24 ±0.5'i geçti (anatomi tanımı, aynı yönde ≥ 72 s ara). Ağırlık = o andaki CROWD_MA200 ağırlığı (trend tersine yarım). Varyantlar:
B0 hemen gir (olay saatinde), 24 s tut; B6 6 saat sonra gir, 24 s tut (koşulsuz); B6_OI 6 saat sonra yalnız OI(t+6) > OI(t) ise gir, 24 s tut.
Coin başına çakışan işlemler toplanmaz (tek pozisyon, yeni olay açıkken yok sayılır). Limit emir modeli, coin başı 1/3.
Kabul: B6_OI, B6'yı hem seçimde hem son 11 ayda ≥ 0.2 Sharpe geçer VE iki dönemde Sharpe ≥ 1.0. Ayrıca M ile korelasyon raporlanır.

## C — Olay saati filtresi (M üzerinde)
Her coin için son kalabalık eşiği geçişinin UTC saati (o anki aşırılığa ait). Geçiş 16:00–23:59 → ×1; 04:00–11:59 → C_SOFT ×0.5, C_HARD ×0;
diğer saatler ×1. Aynı riske ölçekli. Kabul (her biri): seçim ≥ M + 0.05, son 11 ay ≥ M + 0.05, iki yarıda M'den düşük değil.
