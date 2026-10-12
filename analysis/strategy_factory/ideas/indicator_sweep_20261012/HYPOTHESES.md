# Klasik indikatör taraması — önceden sabitlenen kurallar (2026-10-12, sonuç hesaplanmadan)

Keşif seviyesi. Araç: `tools/indicator_sweep.py`. Veri: refresh_20261011 perp 1h (2022-01-01'den yüklenir, öncesi kullanılmaz),
gerçek funding. 4h ve 1d mumlar 1h'den (UTC, sol etiket) türetilir. Değerlendirme 2022-03-01 → 2026-10-11;
H1 = 2022-03-01 → 2024-07-01, H2 = 2024-07-01 → 2026-10-11. Isınmamış gösterge = pozisyon 0.

## Yürütme
Sinyal mum kapanışında bilinir; pozisyon bir sonraki saatlik mumdan itibaren uygulanır (yüksek zaman dilimleri saatliğe ileri doldurulur).
Coin başına sabit 1x notional, pozisyon ∈ {−1, 0, +1}; 10 bps/taraf |pozisyon değişimi| başına; funding anındaki pozisyon funding öder/alır.
3 coin eşit ağırlık, saatlik PnL günlüğe toplanır. Her kural LONG bacağı (pozisyon > 0 kısmı) ve SHORT bacağı (< 0 kısmı) ayrı test edilir.

## Kurallar (standart parametreler, ayar yok), zaman dilimleri 1h / 4h / 1d
| kod | kural | tip |
|---|---|---|
| RSI_MR | RSI(14) < 30 → +1, > 70 → −1, 50'yi geçince 0 | mean reversion |
| RSI_MOM | RSI(14) > 50 → +1, < 50 → −1 | momentum |
| MACD | MACD(12,26,9) histogramı > 0 → +1, < 0 → −1 | momentum |
| BB_MR | kapanış < alt Bollinger(20,2) → +1, > üst → −1, orta banda dönünce 0 | mean reversion |
| BB_BRK | kapanış > üst → +1, < alt → −1, orta banda dönünce 0 | breakout |
| EMA_20_50 | EMA20 > EMA50 → +1, değilse −1 | trend |
| EMA_50_200 | EMA50 > EMA200 → +1, değilse −1 (1d'de ısınma 2022 ortasına kadar) | trend |
| STOCH_MR | Stochastic %K(14,3) < 20 → +1, > 80 → −1, 50'yi geçince 0 | mean reversion |
| ADX_DI | ADX(14) > 25 ve +DI > −DI → +1, ADX > 25 ve −DI > +DI → −1, değilse 0 | trend |
| DONCHIAN_20 | önceki 20 mum zirvesi üstü → +1, dibi altı → −1, karşı 10 mum ucunda 0 | breakout |
| SUPERTREND | Supertrend(10,3) yönü | trend |
| ICHIMOKU | kapanış bulut (span A/B, 26 öne kaydırılmış) üstünde → +1, altında → −1, içinde 0 | trend |
| CCI | CCI(20) > 100 → +1, < −100 → −1, 0'ı geçince 0 | momentum |
| KELTNER_BRK | kapanış > EMA20 + 2·ATR(10) → +1, < EMA20 − 2·ATR → −1, EMA20'ye dönünce 0 | breakout |
| OBV | OBV > EMA20(OBV) → +1, değilse −1 | hacim |
| VWAP_MR | kapanış, 24 mumluk hacim ağırlıklı ortalamanın 2 std altında → +1, üstünde → −1, ortalamaya dönünce 0 | mean reversion |
| PSAR | Parabolic SAR(0.02, 0.2) yönü | trend |
| WILLR_MR | Williams %R(14) < −80 → +1, > −20 → −1, −50'yi geçince 0 | mean reversion |

18 kural × 3 zaman dilimi × 2 bacak = 108 test.

## Geçme şartları (hepsi)
1. Piyasaya karşı alpha: bacağın günlük net getirisi = α + β·(3 coin eşit ağırlık günlük getiri); α'nın Newey-West (5 gecikme) t'si ≥ 2.
2. 108 testin α p-değerleri üzerinde BH q ≤ 0.10.
3. α ve net Sharpe H1'de de H2'de de > 0.
Geçen kural motor adımına (run_economic_engine) aday olur; geçmeyen raporlanır, ayarlanıp tekrar denenmez.
