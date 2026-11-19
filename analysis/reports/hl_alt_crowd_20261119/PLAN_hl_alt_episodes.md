# Hyperliquid altcoin kalabalığı — F1 tarzı bölümler, hesap sayısı, balina ayrışması (PLAN, 2026-11-19)

Sonuçlardan önce yazıldı ve commit edildi. Önceki çalışma `RESULTS_hl_alt_crowd.md` (günlük beşte bir sepet, RED: brüt Sharpe 2.1, net 0.66,
ciro günde 0.78). Bu plan onun sonucuna bakılarak yazıldı; bu yüzden **hepsi ikinci tur denemesidir** ve deneme defterine öyle yazılır.
Araç `tools/hl_alt_episodes.py` (panel, evren, getiri, gecikme `tools/hl_alt_crowd.py`'den aynen), testler `tests/test_hl_alt_episodes.py`.

## Gerekçe (mekanizma)
- F1 her gün işlem yapmaz: kalabalık aşırıysa girer, normale dönünce çıkar → az ciro. Önceki testin kaybı maliyetti.
- F1'in ölçüsü **hesap sayısı** (Binance hesap L/S oranı); önceki test notional kullandı (bir balina yüzlerce küçüğü bastırabilir).
- F1 günlerinde ≥ 1 M hesaplar karşı tarafta (`hl_positions_20261113`); "küçükler bir yana yığılmış ve balinalar karşısında" daha temiz sinyal olmalı.

## Ölçüler (t görüntüsünde bilinen; evren ve kurallar önceki planla aynı: `:` yok, BTC/ETH/SOL yok, OI ≥ 5 M, yaş ≥ 60, küçük ≥ 100 hesap)
- zc = z(küçük hesap sayısı payı (cl − cs)/(cl + cs)), zn = z(küçük notional payı), zw = z(≥ 1 M notional payı); pencere önceki 60 görüntü (en az 30).
- Bölüm kuralı (histerezis): |x| ≥ 1.0 ise gir, |x| < 0.5 olunca ya da coin evrenden çıkınca çık; yön = −işaret(x) (kalabalığın karşısı).
- Ağırlık: aktif coin başına ±1 / max(n_aktif, 10) (brüt ≤ 1); piyasa riski, aynı gün uygun tüm coin'lerin eşit ağırlıklı sepetiyle tersine
  hedge edilir (net sıfır). Maliyet hedge dahil gerçek ciroda. Getiri eksikse o bacak o gün 0.
- Gecikme 2 (yayın ~35 h), 10 bps / taraf.

## Varyantlar (dört, hepsi sayılır; BH q dördü üzerinde)
- **E1 COUNT:** x = zc.
- **E2 NOTIONAL:** x = zn (aynı bölüm kuralıyla önceki ölçü; bölüm yapısının katkısını ayırır).
- **E3 COUNT_WHALE:** E1, yalnız girişte işaret(zw) = −işaret(zc) olduğunda (balinalar karşı tarafa kaymış); çıkış E1 gibi.
- **E4 DIVERGENCE:** x = (zc − zw) / 2 — küçükler ile balinaların ayrışması tek skor.

## Karar
PAPER-İZLEME (en iyi olası; seçim/test ayrımı yok, ~360 gün): net Sharpe > 0, 10 günlük blok bootstrap P(Sharpe ≤ 0) ≤ 0.10, iki yarı > 0,
BH q ≤ 0.20 ve **20 bps'de net Sharpe > 0**. Aksi halde RED.
Betimleyici: hedgesiz (yönlü) hali, long / short bacak, gecikme 0/1/3, aktif coin sayısı ve ciro, F1 korelasyonu, aylık tablo.
Eşik (1.0 / 0.5) ve pencere tek değer; ızgara yok.
