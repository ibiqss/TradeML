# Paper ↔ backtest replay, 2026-10-14 → 11-10 (2026-11-11)

Veri: `data/snapshots/refresh_20261111` (Binance Vision; 1h/5m mum 2026-11-11 13:00'e kadar). Paper: sunucu yedeği 2026-11-11 02:30. Araç `tools/paper_replay.py`, ham `raw/paper_replay.json`, gün tablosu `raw/paper_replay_days.csv`.

## 1. Kararlar: araştırma motoru paper'ı tekrar üretiyor mu?
29 gün × 3 coin = 87 karar. Ağırlık (yön + boyut) **87 / 87 aynı**, SMA rejimi 87 / 87 aynı, z24 farkı en fazla 0.0009.

## 2. Günlük kâr-zarar
Coin-gün bazında, aynı maliyet sabitleriyle (paper: maker 2, yedek 6 bps), geç kurulan 14 Ekim hariç 81 coin-gün:

| bacak | 0.01 puan içinde | en büyük fark | paper toplam | araştırma (aynı maliyet) | araştırma (REAL_USDT_BNB) |
|---|---|---|---|---|---|
| A | %87.7 | 0.065 puan | +%7.77 | +%8.41 | +%8.42 |
| F1 | %90.1 | 0.065 puan | +%5.96 | +%5.72 | +%5.73 |

Fark yön ve büyüklükte küçük: günde tipik −0.005 puan, en büyüğü 2026-11-05 ETH −0.065 puan. 14 Ekim'de paper geç kurulduğu için gününü düz saydı, araştırma −0.075 puan. Kalan farkın kaynağı muhtemelen limit dolum pencereleri (paper canlı API 5m, araştırma Vision 5m); **ayrı incelenmedi**.

## 3. Canlıda görülen olaylar geçmişte var mıydı?
F1, 28 canlı gün: +%6.15 (araştırma motoru). Geçmişteki 28 günlük pencerelerin %63.5'inden iyi (medyan +%2.65, %10 −%5.26, %90 +%17.98). En iyi canlı gün 2026-11-10 +%3.28: geçmiş günlerin %3.85'i bu kadar iyi. En kötü 2026-11-04 −%1.03: geçmiş günlerin %13.45'i bu kadar kötü. **Getiriler olağan aralıkta.**

**Kalabalık seviyesi olağan değil.** z24 eşik üstündeki coin sayısı:

| koşul | geçmiş (2022-03 → 10-13, 1688 gün) | canlı (29 gün) | geçmişte F1 o gün ort. / isabet |
|---|---|---|---|
| z24 > 1.5, üç coin | 29 gün (%1.7) | 11 | +%0.35 / %52 |
| z24 > 2.0, en az iki coin | 36 gün (%2.1) | 14 | −%0.06 / %47 |
| **z24 > 2.0, üç coin** | **1 gün (%0.1)** | **7** | −%0.38 / 0 / 1 |
| z24 > 2.5, üç coin | 0 gün | 2 | — |

Canlı dönemin en yüksek |z24|'ü 3.42; geçmişte |z24|'ün %99'luk değeri 2.69. Ham oran ise rekor değil (BTC 2.96, geçmiş en yüksek 3.99; ETH 3.52 / 6.13; SOL 3.51 / 6.69): aşırılık 90 günlük ortalamaya göre ve **üç coinde aynı anda**.

**Okuma:** motor ve paper birebir aynı çalışıyor (mekanik doğru). Ama Kasım'daki "üç coinde birden aşırı long" durumu backtest'te neredeyse hiç yok (1 gün). F1'in bu rejimdeki davranışı geçmiş veriyle doğrulanmış değil; 10 Kasım kazancı bu rejimde geldi, ama geçmiş buna dair kanıt sunmuyor.
