# Kaydırma testi / gecikme profili — CROWD-F1 ve K2C4 (2026-10-30)

Yöntem: `lookahead-detector` skill'inin 2. adımı (botjockie-lab, MIT; yerel `.claude/skills/lookahead-detector`). Araç `tools/shift_test.py`, ham
`shift_test.json`. Her giriş kararı L saat geç uygulanıyor; maliyet gerçek taker (taraf başı 5 bps; K2C4 gidiş-dönüş 10 bps). Kontrol: L = 0 K2C4
serisi `research_core.k2c4` ile birebir aynı (True). Dönem 2022-03 → 2026-10-14.

| gecikme | CROWD-F1 Sharpe (seçim / test) | toplam | DD | K2C4 Sharpe (seçim / test) | işlem başı net |
|---|---|---|---|---|---|
| 0 s | 1.76 (1.80 / 1.63) | +%902 | −22.7 | 1.50 (1.46 / 1.84) | +300 bps |
| 1 s | 1.79 (1.79 / 1.77) | +%941 | −20.1 | 1.36 (1.31 / 1.74) | +272 bps |
| 2 s | 1.76 (1.76 / 1.73) | +%901 | −24.0 | 1.35 (1.29 / 1.77) | +270 bps |
| 4 s | 1.62 (1.59 / 1.73) | +%734 | −20.3 | 1.33 (1.29 / 1.65) | +275 bps |
| 8 s | 1.50 (1.45 / 1.67) | +%619 | −20.0 | 1.10 (0.98 / 1.81) | +215 bps |
| 12 s | 1.55 (1.56 / 1.54) | +%683 | −20.6 | 1.17 (0.95 / 2.34) | +236 bps |
| 24 s | 0.78 (0.80 / 0.67) | +%153 | −29.3 | 0.85 (0.73 / 1.49) | +146 bps |

Hüküm (skill'in ölçütü: tek bar gecikmede çöküş = geleceği görme şüphesi):
- **CROWD-F1: TEMİZ.** 1–2 saat gecikme hiçbir şey kaybettirmiyor; 4–12 saatte yumuşak düşüş, 24 saatte yarıya iniyor. Edge en taze kararda, bir
  gün içinde sönüyor (önceki "3 günlük dilimleme kötü" bulgusuyla tutarlı). Canlıda dakikalarca geç kalmanın maliyeti yok.
- **K2C4: TEMİZ ama ilk saat önemli.** 1 saat gecikme Sharpe'ı 1.50 → 1.36, işlem başı 28 bps düşürüyor; sonrası düz. Çöküş değil, ama motor girişi
  karar barının kapanışından yapıyor ve gerçekte ulaşılabilecek en iyi giriş bu; gerçekçi K2C4 beklentisi ~1.35–1.4. Canlıda K2C4 girişi
  gecikmeden (piyasa emriyle) yapılmalı.
Kontrol edilmeyen: canlı dolumlarla mutabakat (4. adım; canlı işlem yok).
