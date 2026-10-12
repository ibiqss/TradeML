# Playbook parametre walk-forward — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/playbook_param_wf.py`; yürütme/stop/maliyet `tools/playbook_study.py` (commit 4334df38) ile aynı.
Uyarı: sabit parametreli playbook'ların H2 sonuçları görüldü (commit 8c3807bb); bu çalışma o bilgiyi silemez.

## Bölme
Eğitim (seçim) = 2022-03-01 → 2024-07-01. Test = 2024-07-01 → 2026-10-11, seçilen parametreler değiştirilmeden.

## Izgaralar (her playbook 4 parametre × 3 değer = 81 nokta; diğer koşullar HYPOTHESES 4334df38'deki gibi)
| playbook | p1 | p2 | p3 | p4 = H (saat) |
|---|---|---|---|---|
| K1 | 24h getiri z ≤ {−0.5, −1, −1.5} | OI 24h z ≤ {0, −0.5, −1} | W {6, 12, 24} | {24, 48, 72} |
| K2 | 72h getiri z ≥ {0.5, 1, 1.5} | OI 72h z ≥ {0, 0.5, 1} | W {6, 12, 24} | {24, 48, 72} |
| K3 | 24h getiri z ≤ {−1.5, −2, −2.5} | OI 24h z ≤ {−1, −1.5, −2} | rv7g/rv90g ≥ {1.0, 1.25, 1.5} | {24, 48, 72} |
| K4 | Coinbase primi z ≥ {0, 0.5, 1} | funding z ≤ {0.5, 1, 1.5} | kırılım bakışı {10, 20, 40} gün | {24, 48, 72} |
| K5 | bağlam TSMOM ≤ {0, 0.25, 0.5} | kırılım bakışı {10, 20, 40} gün | W {4, 8, 16} | {24, 48, 72} |
| K6 | bağlam TSMOM ≥ {0, −0.25, −0.5} | kırılım bakışı {10, 20, 40} gün | W {4, 8, 16} | {24, 48, 72} |
| K7 | BTC 24h z ≥ {1, 1.5, 2} | coin − BTC 24h ≤ {−0.5%, −1%, −2%} | W {4, 8, 16} | {12, 24, 48} |
| K8 | funding z ≤ {−0.5, −1, −1.5} | global L/S z ≤ {−0.5, −1, −1.5} | W {12, 24, 48} | {24, 48, 72} |

## Seçim kuralı (yalnız eğitim verisi)
Uygun nokta: eğitimde ≥ 30 işlem (3 coin toplam) ve kendi net ortalaması > 0. Plato skoru = noktanın ve ızgarada tek adım
uzaklıktaki komşularının (eğitimde ≥ 10 işlemi olanlar) eğitim net ortalamalarının medyanı. En yüksek plato skorlu nokta seçilir;
uygun nokta yoksa playbook "seçim yok" olur.

## Test ve geçme (hepsi)
1. Test döneminde net ortalama > 0 ve ≥ 20 işlem.
2. Test t (güne göre kümelenmiş) ile tek yönlü p; seçimi olan playbook'lar üzerinde BH q ≤ 0.10.
3. Seçim değer katıyor mu: seçilen noktanın test getirisi, 81 noktanın test getirilerinin medyanından yüksek (rapor + şart).
Geçen motor adımına aday olur.
