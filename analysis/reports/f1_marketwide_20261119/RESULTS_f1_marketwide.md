# H2 "Sistemik yığılma" — sonuç (2026-11-19)

Plan `PLAN_f1_marketwide.md` (commit 73b2d6f8, veri inmeden ve sonuçlardan önce). Araç `tools/f1_marketwide.py`, testler `tests/test_f1_marketwide.py`
(commit 564c17e8). Veri `data/snapshots/hydromancer_all_20261119` (426 gün, tüm perp piyasaları, 0 hata; `fetch_hydromancer.py --all-markets`).
Ham: `raw/f1_marketwide.json`, `raw/coin_days.csv`, `raw/per_market.parquet` (gün × piyasa toplamları). Sonuç tarafı 2026-10-14'e kadar.

**Hüküm: DESTEKLENMİYOR** (fark beklenenin tersi yönde).

## Veri
366 etiketli görüntü günü, gün başına medyan 309 piyasa. 508 F1 coin-günü, yüzdeliği tanımlı 453.

## T1 (birincil): piyasa geneli kırılgan kalabalık yükü yüksek (üst üçte bir) vs düşük (alt üçte bir)
| | n | ortalama R |
|---|---|---|
| MWP ≥ 2/3 | 226 | +5.7 bps |
| MWP ≤ 1/3 | 75 | +76.0 bps |
| fark | | **−70.3 bps**, %90 [−197, +24], P(fark ≤ 0) 0.86 |
| yarılar (2026-05-10) | | −348 / +15 |

## T2: ρ(MWP, R) = −0.04 [−0.13, +0.03]. T3 (yalnız diğer piyasalar, BTC/ETH/SOL hariç): fark −12.9 bps [−63, +37].

## İkincil (betimleyici)
- Yön: kalabalık long (F1 short) günlerinde −14 bps (32 / 36 gün); kalabalık short (F1 long) günlerinde −46 bps (194 / 39 gün).
- Yaygınlık (en büyük 50 piyasanın kaçında küçükler kalabalık yönünde): −8.6 bps [−99, +82].
- |R| ile ρ = +0.05: büyüklük de ayrılmıyor.

## Not
Üçte birlik grupların dengesiz olması (226 / 75) geçmişe göre yüzdeliğin bir eğilimi yakaladığını gösteriyor: kalabalık "short" yönündeki
(F1 long günleri) piyasa geneli kırılgan pay pencere boyunca yükselmiş, F1 long günleri yüksek gruba yığılmış. F1 long günleri bu dönemde zayıf
olduğundan (hl_positions: long +0.5 bps / short +35 bps) fark kısmen bu bileşimden geliyor. Yön ayrımında da iki tarafta fark negatif; beklenen
pozitif etki hiçbir kesitte yok.

## Okuma
Kırılgan kalabalığın piyasanın geneline yayılmış olması F1'i büyütmüyor; ne o coinde (H1) ne piyasa genelinde (H2) tasfiye yakıtı F1'in sonucunu
söylüyor. Hyperliquid hesap verisinden çıkan bütün öngörü testleri (hl_positions S3, hl_cohorts A–C, H1, H2) olumsuz; açık kalan tek şey
`PLAN_forward_small_load.md` ileri testi. F1'in tetikleyicisi bu veride görünmüyor. Bu aile kapandı.
