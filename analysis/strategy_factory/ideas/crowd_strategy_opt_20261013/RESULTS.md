# Strateji içi iyileştirme — sonuçlar (2026-10-13, keşif, kanıt değil)

Plan: PLAN.md (commit a6531ce0). Araç `tools/crowd_strategy_opt.py`; ham crowd_strategy_opt.json. Toplam / Sharpe / maks DD.

| varyant | seçim | test (son 11 ay) | son 3 ay | yorum (plan kuralı) |
|---|---|---|---|---|
| A taban (CROWD_MA200) | +364 / 1.42 / −25.3 | +51.4 / 1.41 / −17.8 | +2.7 | |
| A X1 kazananı koştur (e 0 / 0.25) | +285 / 1.21 / −33.1 · +358 / 1.37 / −26.6 | +46.6 / 1.25 · +46.5 / 1.29 | +4.5 · +5.4 | kötüleştirir |
| A X2 piramit (1.5 / 2.0) | +453 / 1.28 / −32.3 · +593 / 1.21 / −39.7 | +60.1 / 1.31 / −24.4 · +69.5 / 1.23 / −30.7 | −1.3 · −3.0 | kötüleştirir (yalnız maruziyet artıyor) |
| **A X3 inanç boyutu (üst sınır 1.5 / 2.0)** | **+450 / 1.51 / −26.8** · +464 / 1.51 / −29.3 | **+62.1 / 1.52 / −19.6** · +64.8 / 1.54 / −20.1 | +2.1 · +1.2 | karışık (Sharpe iki dönemde de ↑, DD biraz ↑) |
| B taban (TOP_FOLLOW) | +20.5 / 0.41 / −21.2 | +23.5 / 0.94 / −23.6 | +16.6 | |
| B X1 / X2 | daha kötü | | | kötüleştirir |
| B X3 inanç boyutu (1.5 / 2.0) | +26.8 / 0.49 / −18.3 · +29.5 / 0.51 / −19.2 | +21.5 / 0.87 / −24.7 · +19.1 / 0.78 / −26.3 | +16.0 · +16.4 | iyileştirir (seçimde), testte hafif kötü |
| A+B ayrı toplam | +163 / 1.17 / −25.5 | +81.7 / 1.47 / −26.7 | +18.8 | |
| X4 sinyal uyumu (çelişkide düz) | +184 / 1.22 / −27.6 | +64.7 / 1.31 / −27.7 | +13.3 | karışık |

Okuma: "kazananı koştur" ve piramit kaybettiriyor (bu sinyalin kenarı 1–2 günlük; uzatınca geri veriyor). Gerçek iyileştirme yalnız inanç
boyutu (kalabalık ne kadar aşırıysa o kadar büyük): A'da Sharpe seçimde 1.42 → 1.51, testte 1.41 → 1.52; getiri +364 → +450 ve +51 → +62;
düşüş biraz büyüyor (−25.3 → −26.8, −17.8 → −19.6). Sinyal uyumu filtresi bir şey katmıyor.
