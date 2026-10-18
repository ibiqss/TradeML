# Likidite süpürmesi / eşit tepe-dip — sonuç (2026-10-18)

Plan: `PLAN_liquidity_sweep.md` (commit 146bd867, sonuçlardan önce). Araç `tools/liquidity_sweep.py`; ham `raw/liquidity_sweep.json`.
BTC/ETH/SOL perp, 2022-03 → 2026-10-14, giriş sonraki bar açılışı, yol 5m (aynı barda önce stop), gidiş-dönüş 20 bps. **Kabul: 0 / 3.**

## A — "Eşit dip/tepe mıknatıstır" (kural 3, 6)
Gün başında en yakın eşit havuz E ile karşı yandaki tek pivot P; rastgele yürüyüş tabanına göre E'ye önce gitme fazlası (drift iptalli):

| ızgara | n | E önce | taban | fazlalık | %95 aralık |
|---|---:|---:|---:|---:|---|
| 1h k3 %0.10 (ana) | 1948 | 0.374 | 0.354 | +0.019 | −0.006 / +0.043 |
| 1h k3 %0.25 | 3307 | 0.419 | 0.392 | +0.027 | +0.007 / +0.047 |
| 1h k5 %0.10 / %0.25 | 1229 / 2385 | — | — | +0.001 / +0.019 | 0'ı içeriyor |
| 4h (4 nokta) | 788–2047 | — | — | −0.020 … −0.063 | çoğu 0'ı içeriyor; biri negatif |

Ana noktada mıknatıs yok; 1h'de en fazla ~2 puanlık zayıf bir eğilim, 4h'de ters yönde. "Fiyat likiditeden likiditeye gider" işlem yapılabilir büyüklükte değil.

## B — İşlem kuralları (ortalama R, işlem başı; net = 20 bps sonrası)

| aile | seçilen (seçimde en iyi) | seçim n / brüt / net / t | yarılar net | son 11 ay n / net | son 3 ay n / net | ızgara medyanı (seçim net) |
|---|---|---|---|---|---|---:|
| S1 eşit havuz süpürmesi (dönüş) | 4h k3 %0.10 | 51 / −0.03 / −0.21 / −0.9 | −0.56 / +0.14 | 21 / −0.40 | 6 / +1.19 | −0.27 |
| S2 eşit havuz kırılımı (devam) | 4h k5 %0.10 | 19 / +0.20 / +0.11 / +0.3 | −0.56 / +1.03 | 8 / +0.53 | 4 / +1.07 | −0.05 |
| S3 PDH/PDL, PWH/PWL süpürmesi | PW 4h | 250 / +0.05 / −0.10 / −0.6 | +0.04 / −0.22 | 60 / −0.70 | 19 / −0.44 | −0.23 |

- Brüt R her yerde ~0 (−0.15 … +0.20), yani martingale beklentisi: stop/hedef geometrisi tek başına edge üretmiyor. Maliyet 0.1–0.3R yiyor.
- 1h S1 (en çok işlem, n 220–868): brüt +0.02 … +0.10, net −0.21 … −0.30 (t −1.8 … −4.0). Son 11 ayda da negatif (−0.20 … −0.43).
- Klasik gün tepe/dip süpürmesi (PD 1h, n 1491): hedefe ulaşma %19, net −0.22R, t −3.1; son 11 ayda −0.63R.
- S2 4h'nin pozitif görünen noktaları 19–49 işlem; yarılar tutarsız (−0.56 / +1.03), ızgara medyanı negatif.
- Long/short ayrımı (seçim, net): hiçbir ailede iki taraf birlikte pozitif değil.

Post-hoc not (etiketli): maliyet yarıya (10 bps) inse bile 1h S1 en iyi nokta ≈ −0.06R; maker girişi de kurtarmaz.
Önceki V4 / M2 / V2 (sabit süreli süpürme testleri) ile aynı sonuç: fiyat geometrisinden çıkarılan "stop nerede" tahmini edge vermiyor.
