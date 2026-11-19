# H2 "Sistemik yığılma": piyasa geneline yayılmış kırılgan kalabalık F1'i büyütür mü — ön kayıt (2026-11-19, veri inerken, sonuçlardan önce)

## Mekanizmadan gelen gerekçe
F1'in en iyi 20 gününde üç coin birden aynı tarafta yığılmış (`mechanism_20261109`: aktif coin sayısı 2.65 vs 1.91, üçü aynı yönde %70 vs %23);
kalabalık dolu iken ekleyemiyor, kalabalık tarafında tasfiye ~5 kat (`f1_win_anatomy_20261112`). Hyperliquid'de küçük hesapların çoğu çapraz
teminatlı: bir piyasadaki zarar bütün pozisyonların teminatını eritir. Beklenti: kalabalığın kırılgan (tasfiyeye yakın) pozisyonu yalnız o coinde
değil **piyasanın genelinde** yüksekken tasfiyeler piyasalar arasında zincirlenir ve F1'in o günkü kazancı büyür. H1 (`f1_fuel_20261119`) coin içi
yakıtın koşu sonunu söylemediğini gösterdi; H2 tetikleyiciyi, piyasa genelinde soruyor.

## Veri
- Hyperliquid tüm perp piyasalarının günlük görüntüleri: `data/snapshots/hydromancer_all_20261119` (`tools/fetch_hydromancer.py --all-markets`,
  commit db1cf67e). Görüntü etiketi kuralı `hl_positions.label_day` (gece yarısından ≤ 6 s sonra).
- Sonuç tarafı yalnız **2026-10-14'e kadar** (BTC / ETH / SOL 2026-10-15 sonrası ileri test penceresidir, eşlenmez).
- F1 yönü `research_core.crowd_targets(s, 0.75)`; R(D) = s · (c[D + 24 s] / c[D] − 1), fiyat `rc.lab().fr[s]["close"]`.

## Tanımlar (sabit)
- Piyasa fiyatı p_m = Σ|notional| / Σ|size| (görüntüdeki o piyasanın satırları). Küçük hesap: hesap değeri < 100 bin USD (B1–B3, `hl_positions.bucket`).
- Kalabalık yönü: F1 short (s < 0) → long; F1 long → short.
- **MW(D, yön)** = tüm piyasalarda küçük hesapların o yöndeki, tasfiye fiyatı p_m'ye %10'dan yakın notionalı / tüm piyasalarda küçük hesapların
  toplam notionalı (iki yön). **D − 1 etiketli görüntüden.**
- **MWP(D, yön)** = MW(D, yön)'ün, aynı yöndeki kendi geçmiş değerleri (D − 1 ve öncesi görüntüler, en az 30 gözlem) içindeki yüzdelik sırası
  (yalnız geçmişle; geleceği görmez).
- F1 coin-günü (BTC / ETH / SOL, s ≠ 0) için MWP o coinin kalabalık yönüyle eşlenir.

## Testler ve hüküm (beklenti: yüksek MWP → daha yüksek R)
- **T1 (birincil):** ortalama R(MWP ≥ 2/3) − ortalama R(MWP ≤ 1/3) > 0. Haftalık blok bootstrap (2000, tohum 20261120), tek yönlü
  p = P(fark ≤ 0). **Destekleniyor:** fark > 0 ve p ≤ 0.10 ve pencerenin iki yarısında (tarih medyanı) ayrı ayrı > 0. **Desteklenmiyor:** fark ≤ 0.
  Arası **belirsiz**.
- **T2 (doz):** Spearman ρ(MWP, R) > 0; %90 aralık.
- **T3 (coin dışı):** T1, MW hesabından o günün coin'i ve BTC / ETH / SOL çıkarılarak (yalnız diğer piyasalar). Mekanizma piyasa geneli ise yön aynı
  kalmalı; betimleyici.
- İkincil (betimleyici): (a) yön ayrımı (kalabalık long / short); (b) yaygınlık: açık pozisyonu en büyük 50 piyasanın kaçında küçük hesaplar net
  kalabalık yönünde (oran), aynı üçlü karşılaştırma; (c) |R| ile ilişki (büyüklük).
- Hüküm destekleniyorsa sonraki adım ayrı ön kayıtlı boyutlandırma çalışması ve ileri izleme; bu çalışma kural üretmez.

## Güç ve sınırlar
~331 görüntü günü (Ekim–Aralık 2025 boşluğu, ilk 30 gün yüzdelik ısınması), ~500 F1 coin-günü; üçte birlikler ~170'er. Hyperliquid kalabalığı
Binance'inkini düzeyde izlemiyor. Çapraz teminatlı hesapların gerçek tasfiye fiyatı görüntüdeki `liquidation_price` ile ölçülür; hesap bazında
zincirleme etki doğrudan gözlenmez, yalnız piyasa toplamı.

## Nedensellik
MW yalnız D − 1 görüntüsünden, MWP yalnız geçmiş değerlerle. Test: D sonrası görüntüler bozulunca MWP(D) değişmez.

Araç `tools/f1_marketwide.py`, testler `tests/test_f1_marketwide.py`. Çıktı `RESULTS_f1_marketwide.md` + `raw/`.
