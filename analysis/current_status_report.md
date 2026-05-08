# SOL Trade Bot Durum Analizi - 2026-04-27

## Kisa Sonuc

Proje kotu durumda degil, ama henuz live'a guvenilecek strateji edge'i yok.
Veri ve backtest guven katmani buyuk olcude toparlanmis; sorun sinyal/hipotez
tarafinda. Ham fikirler cok fazla islem uretiyor ve maliyet + rejim degisiminde
hesabi eritiyor.

## Saglam Gidenler

- SOL 15m kanonik veri katmani kurulmus.
- Raw OHLCV uzerine feature layer ayri hesaplanıyor; ham parquet kaynak olarak
  korunuyor.
- VWAP, CVD/delta, rvol, ATR rejimi, mum govdesi/fitil ve bucket diagnostikleri
  mevcut.
- Backtest trust raporunun onceki ciktisi PASS: eksik bar yok, taker/delta
  kolonlari bounded, next-open entry ve conservative dual-hit kontrolleri var.
- Hypothesis lab artik optimizasyon yapmadan sabit risk/cikis modeliyle fikir
  test ediyor. Bu dogru yon.

## Zayif Noktalar

- `volatility_breakout`, yalın `mean_reversion` ve `liquidity_sweep_reversal`
  cok fazla islem uretiyor ve full testte portfoyu neredeyse sifirliyor.
- En iyi damar olan EMA200 yonlu mean reversion bile henuz negatif expectancy
  bolgesinde.
- Düşuk ATR filtresi zarari ciddi azaltiyor, ama tek basina live'a yeterli
  edge uretmiyor.
- Son iki validation penceresinde bozulma var; bu rejim hassasiyetini gosteriyor.
- Local/bundled runtime'da `pytest`, `pyarrow`, `ccxt`, `yaml` eksik oldugu icin
  tam test ve audit bu ortamda kosamadi.

## Bugun Yapilan Ilerleme

- `data/historical_schema.py` eklendi.
- Offline historical loader, `ccxt` import'una bagimli olmaktan cikarildi.
- Parquet engine yoksa loader ayni stem'deki CSV fallback'i okuyabiliyor.
- Hypothesis lab'a yeni varyant eklendi:
  `mean_reversion_trend_filtered_low_atr_quiet_tape`.
- Bu varyant, dusuk ATR trend-filter mean reversion sinyalini rvol surge
  ortaminda pas geciriyor.
- Quiet-tape varyanti icin unit test eklendi.

## Son Hypothesis Lab Ozeti

CSV fallback ile kosulan kapsam: `2024-04-21 16:15:00 -> 2026-04-24 12:30:00`.

| Hipotez | Trades | PnL | PF | DD | WR |
|---|---:|---:|---:|---:|---:|
| mean_reversion_trend_filtered | 352 | -13.29% | 0.9295 | 19.67% | 42.61% |
| mean_reversion_trend_filtered_low_atr | 232 | -5.33% | 0.9959 | 14.42% | 43.97% |
| mean_reversion_trend_filtered_low_atr_quiet_tape | 108 | -2.95% | 0.9822 | 10.94% | 45.37% |
| volatility_breakout | 1393 | -99.79% | 0.7754 | 99.79% | 37.26% |
| mean_reversion | 1697 | -98.89% | 0.8290 | 99.13% | 43.96% |
| liquidity_sweep_reversal | 1684 | -100.00% | 0.7388 | 100.00% | 45.55% |

Interpretasyon: quiet-tape filtre zarari ve drawdown'u azaltiyor, ancak edge'i
pozitife tasimiyor. Bu bir live adayi degil; sadece daha iyi hipotez arama
yonunu isaret ediyor.

## Tavsiye Edilen Sonraki Is

1. Proje Python ortamini netlestir: `pytest`, `pyarrow`, `pyyaml`, `ccxt`
   kurulu tek runtime uzerinden test kos.
2. Parquet kapsamiyla tekrar hypothesis lab calistir; CSV fallback daha kisa
   veri kullaniyor.
3. Quiet-tape sonucunu overfit kabul et; live'a tasima.
4. Bir sonraki hipotez dalgasi su filtreleri sabit ve az parametreyle denesin:
   rvol surge avoid, EMA trend persistence, session/hour blacklist, BTC
   correlation regime.
5. Ancak PF > 1.15, drawdown makul, ve tum walk-forward pencerelerinde tutarli
   sonuc gelirse strategy candidate uret.
