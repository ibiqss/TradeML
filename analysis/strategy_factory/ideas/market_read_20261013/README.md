# Piyasa okuması — 2026-10-11 00:00 UTC itibarıyla (betimleyici, tahmin değil)

Araç `tools/market_read.py`; ham market_read.json. Review düzeltmeli özellikler (eskime sınırı, USDT/USD'li Coinbase primi).

| | BTC | ETH | SOL |
|---|---:|---:|---:|
| fiyat | 82 941 | 2 505 | 110.0 |
| 7g / 30g / 90g / 365g % | −2.1 / +8.4 / +30.1 / −26.4 | −6.7 / +2.8 / +38.7 / −34.4 | −8.0 / +11.6 / +43.2 / −41.4 |
| TSMOM işaretleri 7/14/28/56g | − − + + | − − − + | − − + + |
| rejim | FLAT / normal vol | DOWN / normal vol | FLAT / normal vol |
| 14g vol (yıllık) / 180g medyana oran | %24 / 0.73 | %33 / 0.76 | %38 / 0.75 |
| funding 7g (yıllık) / z | %1.4 / −1.4 | %2.3 / −0.4 | %2.4 / +0.4 |
| OI 72h / z | −3.4% / −0.9 | −2.4% / −1.1 | −1.1% / −0.2 |
| perp CVD 72h z / spot CVD 72h z | −0.6 / +0.9 | −0.8 / +0.8 | −0.6 / −0.3 |
| Coinbase primi z / perp premium z | +0.4 / −1.0 | −1.4 / −1.7 | −0.9 / −0.4 |
| top-trader L/S z / kalabalık L/S z | −1.0 / +0.4 | +0.7 / +1.6 | −0.2 / +0.8 |
| DVOL 90g yüzdelik | 0.58 | 0.48 | (BTC) 0.58 |
Stablecoin likidite rejimi: NÖTR. Son 72 saatte K2/C4 kararı yok.

Bu rejimlerde geçmiş (2022-03 → 2026-10, coin-gün başı ortalama bps): FLAT/normal — TREND −1.3, TREND_LONG −0.4, MEAN_REV −2.0,
BREAKOUT −4.4, CARRY +0.9, al-tut −6.9; DOWN/normal — TREND +0.2, TREND_LONG −0.1, MEAN_REV −2.5, BREAKOUT −0.6, CARRY +0.2, al-tut −2.3.

Son dönemde kazanan aileler (eşit ağırlık, toplam %, 30g / 90g / 180g): 1d momentum long +2.4 / +16.0 / +13.3; trend long +1.0 / +7.0 / +5.3;
breakout L/S −1.4 / +7.1 / +4.9; mean-reversion short −4.2 / −21.3 / −21.9; momentum short 1d −3.1 / −9.3 / +0.4; K2 0 / 0 / +3.3; C4 0 / +0.8 / +4.4.
