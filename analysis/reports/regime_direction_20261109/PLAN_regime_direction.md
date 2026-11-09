# Plan — rejime bağlı yön okuma, kalabalık verisiz (2026-11-09; sonuçlardan önce yazıldı)

**Soru.** Trend ve aralık konumu gibi rejim bilgisiyle, F1'den bağımsız bir yön kaynağı bulunabiliyor mu?

**Görülen.** Veri ve son 11 ay onlarca planda kullanıldı. `mechanism_20261109`'da TREND_SMA kontrolü (Sharpe 0.43, son 11 ay 1.14, F1 korelasyonu 0.24) ve 6 hücreli rejim haritası görüldü. En iyi sonuç PAPER-İZLEME olabilir.

**Kapsam dışı.** Trend içi geri çekilme (C4'e çok benziyor, kullanıcı kapattı). Kalabalık, büyük hesap, funding ve OI girdisi yok; yalnız kapanış fiyatı.

Değerlendirme `tools/research_eval.py`, aile `regime_direction_v1`, kurallar `tools/regime_direction_rules.py`, testler `tests/test_regime_direction_rules.py`. Parametre aramak yok; tek ufuk (72 s, önceki çalışmalarla aynı), tek eşik seti.

## Rejim (coin başına, 00:00 UTC, karar anında bilinir)
T = (işaret(c / c[−7 g] − 1) + işaret(c / c[−14 g] − 1) + işaret(c / c[−28 g] − 1) + işaret(c / c[−56 g] − 1)) / 4. T ≥ 0.5 yukarı, T ≤ −0.5 aşağı, arası yatay. Aralık konumu 30 günlük `pos30`.

## Dört kural (72 s, coin başına tek pozisyon, boyut girişte min(0.20 / yıllık σ, 2), coin ağırlığı 1/3)

| kural | mekanizma | koşul | yön |
|---|---|---|---|
| TREND_BOTH | trend kalıcılığı, iki yönde | T ≥ 0.5 / T ≤ −0.5 | yukarı long, aşağı short |
| TREND_SHORT | TREND_LONG'un eksik tarafı; düşüşte satış baskısı sürer | T ≤ −0.5 | short |
| RANGE_FADE | trend yokken fiyat aralığın kenarından döner | \|T\| < 0.5 ve `pos30` ≥ 0.8 / ≤ 0.2 | üstte short, altta long |
| REGIME_FLIP | yeni rejimin ilk günlerinde yeniden konumlanma akışı | T bugün ≥ 0.5 ve dün < 0.5 / bugün ≤ −0.5 ve dün > −0.5 | yeni rejim yönü |

## Karar
**Durum** (`research_eval`, protokol 2026-10-23): P(ortalama ≤ 0) ≤ 0.10, dört kuralın ailesinde BH q ≤ 0.20, half1 / half2 / test toplamları ≥ 0, en az 30 işlem, tek yönlü kuralda aynı coin / ay / yön rastgele kontrolü p ≤ 0.10, mevcut kaynağın tekrarı değil. Sonuç RED, VARYANT ya da PAPER-İZLEME.

**Portföy adayı** (hepsi, ek ölçüt): PAPER-İZLEME; girişlerin F1 ile aynı yönde olma payı ≤ 0.60 (rastgele beklenti yaklaşık 0.47); F1 + TREND_LONG'a eklemede eşleştirilmiş P(Sharpe kazancı ≤ 0) ≤ 0.10.

Portföy adayı çıkmazsa bu aile portföye bir şey eklemez; sonuçlar raporda ve deneme defterinde kalır. Geçen aday ayrı paper bacağı olarak önerilir; sunucu değişikliği kullanıcı onayı ister, Ocak planına girmez.

Her kural için rapor: şans kontrolleri, maliyet ×2, 1 ve 2 gün gecikme, kaynak kontrolü, risk kartı, rejim bazında net, DSR.
