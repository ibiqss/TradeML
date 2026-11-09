# Plan — altı piyasa koşulu, koşul başına bir kural (2026-11-09; sonuçlardan önce yazıldı)

**Soru.** BTC trendi × oynaklık ile ayrılan altı piyasa koşulunun her birinde, o koşula özgü bir mekanizma net getiri veriyor mu?

**Görülen.** 6 hücreli bacak haritası, tarama koşulları (taker ve aralık konumu dahil), RANGE_FADE ve COIL kuralları görüldü. Kurallar bunlardan etkilenmiş olabilir; sonuçlar en fazla PAPER-İZLEME olur. Son 11 ay bağımsız değildir. Yatay yüksek oynaklık hücresi 94 gün; az işlem nedeniyle RED beklenebilir.

Kural yalnız kendi hücresinde giriş açar. "Eksik rejimi doldurmak" kabul nedeni değildir; kapıyı geçmek gerekir.

Değerlendirme `tools/research_eval.py`, aile `regime_cell_v1`, kurallar `tools/regime_cell_rules.py`, testler `tests/test_regime_cell_rules.py`. Parametre aramak yok; tek ufuk 72 s. Boyut girişte min(0.20 / yıllık σ, 2), coin ağırlığı 1/3.

## Hücre (00:00 UTC, karar anında bilinir)
BTC `tsmom` ≥ 0.5 UP, ≤ −0.5 DOWN, arası RANGE. BTC `rv7_rv90`'ın önceki 365 gündeki yüzdeliği ≥ 0.5 HIVOL, altı LOVOL.

## Kurallar (coin başına; P = kendi önceki 365 gününe göre yüzdelik)

| kural | hücre | mekanizma | koşul | yön |
|---|---|---|---|---|
| CELL_UP_HV | UP/HIVOL | hacimli boğa hareketine yeni para akar | P(72 s getiri z) ≥ 0.80 ve P(hacim) ≥ 0.80 | long |
| CELL_UP_LV | UP/LOVOL | sakin yükselişte agresif alım birikimdir | P(`taker_buy_24h`) ≥ 0.80 | long |
| CELL_DN_HV | DOWN/HIVOL | zorunlu satış sürerken tepkiler satılır | 24 s getiri / σ ≥ 1 | short |
| CELL_DN_LV | DOWN/LOVOL | yavaş düşüşte OI artıp funding pozitifse long'lar sıkışır | P(OI) ≥ 0.80 ve funding z > 0 | short |
| CELL_RG_LV | RANGE/LOVOL | sakin yatayda fiyat aralık kenarından döner | aralık konumu ≥ 0.8 / ≤ 0.2 | üstte short, altta long |
| CELL_RG_HV | RANGE/HIVOL | trendsiz oynaklıkta aşırı hareket geri alınır | \|24 s getiri\| / σ ≥ 2 | hareketin tersi |

## Karar
**Durum** (protokol 2026-10-23): P(ortalama ≤ 0) ≤ 0.10, altı kuralın ailesinde BH q ≤ 0.20, half1 / half2 / test toplamları ≥ 0, en az 30 işlem, tek yönlü kuralda aynı coin / ay / yön rastgele kontrolü p ≤ 0.10, mevcut kaynağın tekrarı değil.

**Portföy adayı** (ek): PAPER-İZLEME ve F1 + TREND_LONG'a eklemede eşleştirilmiş P(Sharpe kazancı ≤ 0) ≤ 0.10. Bağımsızlık getiri korelasyonuyla ölçülür; F1 ile aynı yönde olmak eleme nedeni değildir.

Geçen kural ayrı paper bacağı olarak önerilir; sunucu değişikliği kullanıcı onayı ister, Ocak planına girmez.
