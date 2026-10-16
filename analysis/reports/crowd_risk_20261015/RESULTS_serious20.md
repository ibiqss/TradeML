# "Ciddi 20 altcoin" evreninde CROWD ve temiz yaygınlık — sonuç (2026-10-16)

Plan: `PLAN_serious20.md` (commit bd2c64e2; yükleme sırası düzeltmesi mantığı değiştirmedi). JSON: `serious20/crowd_serious20.json`.
M (P3 limit emir): seçim Sharpe 1.56 / Calmar 2.59 / DD −22.8; son 11 ay 1.55 / +%59; son 3 ay +%5.7. 2024-08 → 2025-04 en büyük düşüş M −22.8.

## 1A — altcoinlerde CROWD (taker)
- Kendi sinyali (OWN): 20'den 4'ü kabul (SUI, ZEC, BCH, NEAR). Sepet seçimde Sharpe 1.98 ama son 11 ayda −%7 (Sharpe −0.05) — kabul
  edilenlerin 3'ü son 11 ayda negatif ya da çöktü (SUI −0.91, NEAR −1.07).
- BTC kararı aynen (BTCSIG_BTCREG): 20'den 11'i kabul; sepet seçim Sharpe 1.18 / DD −47.7, son 11 ay 0.41.
- BTC yönü + alt'ın SMA200'ü (BTCSIG): 7 kabul; sepet son 11 ay 0.24.

| birleşim | seçim Sharpe / Calmar | son 11 ay Sharpe | 2024-08 → 2025-04 DD | kabul |
|---|---|---|---|---|
| OWN 70/30 | 1.98 / 3.41 | 1.52 | −24.3 | hayır (11 ay < 1.55, DD daha derin) |
| OWN 50/50 | 2.16 / 3.38 | 1.20 | −27.7 | hayır |
| BTCSIG_BTCREG 70/30 | 1.59 / 2.22 | 1.25 | −27.2 | hayır |
| BTCSIG 70/30 | 1.60 / 2.34 | 1.20 | −26.1 | hayır |

Hüküm 1A: REJECTED. Altcoin sepeti hiçbir sinyalle çekirdeğe son 11 ayda katkı yapmıyor ve ortak düşüşü derinleştiriyor (önceki 13 coin
sonucuyla aynı). Seçim dönemindeki iyi görünüm (OWN) dışı-örnekte tutmuyor.

## 1B — temiz yaygınlık boyutu (P3 üstüne)
| varyant | seçim Sharpe / DD | son 11 ay Sharpe / toplam | son 3 ay | yıllık Sharpe 2022 / 23 / 24 / 25 / 26 | kabul |
|---|---|---|---|---|---|
| M | 1.56 / −22.8 | 1.55 / +%59 | +%5.7 | 1.63 / 2.85 / 1.24 / 0.60 / 1.47 | — |
| 1B (22 eş) | 1.46 / −32.2 | **2.26 / +%126** | +%7.1 | 1.22 / 2.81 / 1.20 / 0.85 / 2.15 | hayır |
| 1B-ALT (20 alt) | 1.47 / −32.8 | 2.16 / +%101 | +%8.4 | 1.24 / 2.82 / 1.12 / 0.74 / 2.15 | hayır |

Hüküm 1B: REJECTED (ön kayıtlı kural: seçimde M'nin altında). Not: eski 13 coinlik evrenle aynı desen — 2022'de zararlı, 2023–24 nötr,
2025 ve 2026'da belirgin iyi. İki bağımsız evrende aynı yönde çıkması rastlantı olasılığını azaltıyor ama "yeni rejim" ile "görülmüş
dönem şansı" ayırt edilemiyor; DD de daha derin (−32 vs −23). Ancak forward/paper kaydı ile değerlendirilebilir.
