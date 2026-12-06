# Ön-Kayıtlı Araştırma Planı: `NL_D10_H28` Derin Kâr Alma & Küçük Sermaye Hedge (`nl_quant_exits_20261206`)

- **Tarih:** 2026-12-06
- **Protokol:** `docs/RESEARCH_PROTOCOL.md` (kod yazılmadan ve sonuç üretilmeden önce kilitlenip commit edilir).
- **Baz Strateji:** `NL_D10_H28` (`tools/new_listing_study.py`, `461` olay, `D=10`, `H=28`, `STOP=1.50` / `%50` short stop, `MIN_QV=$10M`, `SLOT=0.10`, `COIN_SIDE=15 bps`, `BTC_SIDE=5 bps`, `DELIST_PEN=1%`, baz `Sh 1.03`, `DD -54.3%`, `Ulcer 22.77`).
- **Veri:** `data/snapshots/listings_20261122` (`672` coin + `BTCUSDT`) ve küçük sermaye hedge bacağı için `data/snapshots/binance_um_1d_20261122` (`ETHUSDT` ve `SOLUSDT` 1d + funding; hiçbir yeni coin eklenmez, tam aynı `461` olay listesi korunur).
- **Mekanizma Gerekçesi (4 Bölümlük Röntgen):**
  1. `NL_D10_H28`'de haftalar arası zaman çürümesi yok (`TEST`'te 3.–4. hafta en güçlü) ve günlük `3σ` düşüşler tepki vermek yerine kanamaya devam ediyor → **28 gün tutma süresi kısaltılmaz ve günlük `3σ` spike TP konmaz**.
  2. Buna karşılık ortalama MFE `+33.7%` iken net ortalama `+6.24%` (`%80.7` geri verme), `+20%` kârdaki işlemlerin `%24.8`'i eksi kapatıyor ve coin zaten **`+45%+` düştüğünde** kalan sürenin beklenen getirisi `+449 bp`'den **`+14.6 bp`'ye** çöküyor (`q05 = -14.9%` squeeze riski sürerken).
  3. Küçük sermayede (`$100–$300`) `BTCUSDT` hedge bacağı Binance `$50` minimum notional sınırına takılıyor (`0.10` slot için `$500+` gerekir). `ETHUSDT` (`$20` min → `$200+`) ve `SOLUSDT` (`$5` min → `$50+`) hedge bacaklarının hem bağımsız hem `CROWD-H` korelasyonu açısından geçerliliği test edilir.

---

## Kilitli Adaylar (`2` Aile, Toplam `6` Sabit Kural — Optimizasyon Yok)

### Aile 1 (`nl_deep_tp_v1`, `m=4`): Derin Kümülatif Doygunluk Kâr Alma (BTC Hedge Sabit)
Tüm kurallarda mevcut `+50%` stop (`entry * 1.50`) aynen korunur. Aynı gün hem stop hem TP dokunursa **muhafazakâr stop-önce** kuralı uygulanır. TP dolumu coin bacağında dinlenen `LIMIT reduceOnly` (`2 bps` maker), hedge bacağında `5 bps` taker; ayrıca tümü **`15 bps` coin taker stresinde** de ölçülür.

1. **`NL_TP40`**: Coin fiyatı `entry * 0.60`'a (`+40%` düşüş) değdiğinde pozisyonun `%100`'ünü kapat (BTC hedge aynı gün kapanışında kapatılır).
2. **`NL_TP45`**: Coin fiyatı `entry * 0.55`'e (`+45%` düşüş) değdiğinde `%100` kapat (röntgendeki doygunluk eşiği).
3. **`NL_TP50`**: Coin fiyatı `entry * 0.50`'ye (`+50%` düşüş) değdiğinde `%100` kapat.
4. **`NL_PARTIAL50_35`**: Coin fiyatı `entry * 0.65`'e (`+35%` düşüş) ilk değdiğinde pozisyonun (coin short + BTC long) **`%50`'sini** kapat, kalan `%50`'yi normal `28g / STOP50` kuralıyla taşı.

### Aile 2 (`nl_small_hedge_v1`, `m=2`): Küçük Sermaye Hedge Değişimi (Çıkış Baz `NL_D10_H28` ile Aynı)
5. **`NL_HEDGE_ETH`**: Aynı `461` olayda `BTCUSDT` long yerine `ETHUSDT` long (`5 bps/taraf`, gerçek ETH funding).
6. **`NL_HEDGE_SOL`**: Aynı `461` olayda `BTCUSDT` long yerine `SOLUSDT` long (`5 bps/taraf`, gerçek SOL funding).

*(Betimleyici/diagnostic — geçme kapısı dışında): En iyi Aile 1 TP + `SOL/ETH` hedge ve `H_SPIKE30_VOLCAP10 + 0.5x XSM_BOTH_SPIKE_30S + 0.3x NL` üçlü motor sinerjisi.*

---

## Ön-Kayıtlı Geçme Kapıları (`PAPER-IZLEME` için Tümü `True`)

### Zorunlu Eşlik (Parity) Kontrolü
- Yeni motor `rule=None, hedge="BTCUSDT"` ile çalıştırıldığında `tools/new_listing_study.py` baz `NL_D10_H28` günlük net serisini **`< 1e-12`** hatayla yeniden üretmelidir.

### Aile 1 (`nl_deep_tp_v1`) Kapıları (`NL_D10_H28` üstüne eşleştirilmiş artış)
1. **`paired_p`**: Aylık blok eşleştirilmiş bootstrap (`N=2000`, `seed=20261206`) `P(ΔSharpe <= 0) <= 0.10`
2. **`family_q`**: Aile içi BH FDR `q <= 0.20` (`m=4`)
3. **`periods_ok`**: `h1 (2022–23)`, `h2 (2024)`, `test (2025–26)` dönemlerinden en az `2/3`'ünde `ΔSharpe >= 0` ve `test` Sharpe `> 0`
4. **`risk_ok`**: MaxDD veya Ulcer Index baz `NL_D10_H28`'den daha iyi
5. **`taker_ok`**: Coin TP çıkışı `2 bps` maker yerine `15 bps` taker sayıldığında hâlâ `ΔSharpe > 0`
6. **`ex5_ok`**: En iyi 5 gün çıkarıldığında hâlâ `ΔSharpe > 0`

### Aile 2 (`nl_small_hedge_v1`) Kapıları (Küçük sermaye hedge geçerliliği)
1. **`standalone_p`**: Aylık blok bootstrap `P(Sharpe <= 0) <= 0.05`
2. **`family_q`**: Aile içi BH FDR `q <= 0.20` (`m=2`)
3. **`ctrl_p`**: Olgun likit altcoin kontrol farkı (aynı ETH/SOL hedge ile) `p_diff_le_0 <= 0.10`
4. **`test_pos`**: `test (2025–26)` Sharpe `> 0`
5. **`dd_ok`**: MaxDD baz `NL_D10_H28`'den en fazla `10pp` kötü (`>= -64.3%`)
6. **`corr_ok`**: `CROWD-H` (`H_SPIKE30_VOLCAP10`) ile günlük korelasyon `<= 0.25`

---

## Kayıt ve Raporlama
- Tüm 6 kural (başarılı veya başarısız) `analysis/reports/trial_ledger.jsonl` dosyasına yazılır.
- Çıktılar: `analysis/reports/nl_quant_exits_20261206/RESULTS_nl_quant_exits.md` ve `raw/nl_quant_exits.json`.
- Birim testleri: `tests/test_nl_quant_exits.py` (parity, stop-first tie-break, partial weight, hedge parity).
