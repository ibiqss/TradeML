# Plan — spot-perp funding carry (2026-11-09; sonuçlardan önce yazıldı)

**Soru.** BTC / ETH / SOL'de long spot + short perp, F1'den bağımsız ve maliyet sonrası pozitif bir kaynak mı?

**Mekanizma.** Perp'te kaldıraç talebi fazla olduğunda long'lar short'lara funding öder. Delta-nötr pozisyon bu primi toplar. Karşı taraf: spot sermaye bağlamadan kaldıraçlı long isteyenler. Risk: baz açılması, perp short'un marjin baskısı, funding'in negatife dönmesi.

**Görülen.** Haftalık kesitte funding kısmı yıllık +%7, borsalar arası funding arbitrajı 2025 sonrası bitmiş görünüyordu; aynı dönemin spot-perp sonucu görülmedi. Son 11 ay bağımsız değildir. En iyi sonuç PAPER-İZLEME.

Araç `tools/carry_study.py`, muhasebe `tools/carry_sim.py`, kapı `research_eval.Ctx.evaluate_series`, testler `tests/test_carry_study.py`. Maliyet: perp 5 bps, spot 10 bps tek yön (spot ücreti varsayım), kaldıraç 3 ile özkaynak başına 0.75 notional. Coin ağırlığı 1/3. Parametre aramak yok.

## Sinyal
x = perp funding'in önceki 168 saatlik toplamı × 365 / 7 (yıllık, 00:00 UTC'de bilinir). Pozisyon sonraki karara kadar tutulur.

| ad | kural | rol |
|---|---|---|
| CARRY_ALWAYS | her zaman açık | referans, ailede değil |
| CARRY_POS | x ≥ %10 aç, x ≤ %0 kapat | aday |
| CARRY_HIGH | x ≥ %20 aç, x ≤ %5 kapat | aday |

## Karar
Protokol (2026-10-23): P(ortalama ≤ 0) ≤ 0.10, iki adayın ailesinde BH q ≤ 0.20, half1 / half2 / test toplamları ≥ 0, en az 30 giriş, kaynak tekrarı değil. Yön kullanılmadığı için rastgele giriş kontrolü uygulanmaz.

**Portföy adayı** (ek): PAPER-İZLEME ve F1 + TREND_LONG'a eklemede eşleştirilmiş P(Sharpe kazancı ≤ 0) ≤ 0.10.

Her aday için ayrıca raporlanır: funding / baz / maliyet ayrıştırması, 1 ve 2 kat maliyet, son 11 ay, DSR, risk kartı, rejim bazında net, spot ücreti %0.075 duyarlılığı, marjin ihlali sayısı (pozisyon açıkken perp girişten ≥ %33 yükselmiş; kaldıraç 3 ile ek marjin gerektirir).

Sonuç küçük sermayede para etmeyebilir; yıllık getiri ayrıca yazılır.
