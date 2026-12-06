# CROWD-F1 / G / H Giriş-Çıkış Ayrımı: Limit TP, Volatilite-Ayarlı Kâr Alma ve Gün İçi Şok Çıkışı — Ön Kayıt (2026-12-06)

## Amaç
Önceki çalışmada `|z24| >= 0.75` sinyalini hem giriş hem çıkış olarak kullanmanın kâr realizasyonunu engellediği, TP vurunca 40 gün kenarda beklemenin ise trendi kaçırdığı görüldü. Bu çalışmada **giriş (`|z24| >= 0.75`) ile çıkış tamamen ayrılır**: borsada bekleyen `LIMIT reduceOnly` emirleriyle kâr realize edilir, o UTC gününün kalanındaki tepkiden korunulur ve ertesi `00:00 UTC`'de `|z24| >= 0.75` devam ediyorsa **yeni giriş fiyatından** pozisyon yeniden açılır.

3 temiz mekanizma ailesi (8 sabit varyant) gerçek saatlik MTM + gerçek funding ile `F1`, `G`, `H`, tek-coin `SOL`, **13 görülmemiş altcoin** ve **53 günlük canlı sunucu forward'ı (`2026-10-14 → 2026-12-05`)** üzerinde sınanır.

**Veri & Dürüstlük Notu (`DATA_SEEN / posthoc: true`):** Aile A ön-taramada görüldü; Aile B ve C (`sigma_60` tabanlı volatilite-ayarlı TP, kademeli merdiven TP ve gün içi tek-gün şok TP) bu planda ilk kez test edilmektedir. Yine de tüm 2022–2026-10-14 dönemi `DATA_SEEN` olduğu için geçen adaylar yalnızca paralel `PAPER-İZLEME` adayı olur; ana aşırı-uyum süzgeçleri `13` altcoin ve `53` günlük sunucu forward'ıdır.

## Yürütme Sözleşmesi (Gerçek Saatlik MTM + Gerçek Funding)
- **Maliyet:** `maker = 1.8 bps` (`REAL_USDT_BNB`) + tam `taker = 5.0 bps` stres kontrolü.
- **Limit TP dolumu:** Tutucu dolum — bar `high >= tp_px` (LONG) veya `low <= tp_px` (SHORT) olduğunda tam `tp_px` fiyatından dolar (gap iyileştirme bonusu eklenmez).
- **Nedensel `sigma_60`:** Her `00:00 UTC` kararında yalnızca o ana kadar kapanmış son 60 günlük (`min_periods=30`, eksikse `0.04`) günlük kapanış-kapanış getiri standart sapması kullanılır (`crowd_live.py` felaket stopuyla aynı).
- **Parite:** Çıkış kapalıyken (`NONE`) `f1_profit_taking.simulate_coin_pt(..., None)` ile `0.0` farkla eşleşir.

## Ön-Kayıtlı 8 Sabit Varyant (3 Aile)

### Aile A — Epizot Sabit Limit TP + `00 UTC` Yeniden Giriş (`tp_reenter_v1`)
1. **`EP_TP_12`:** Pozisyon giriş fiyatından `+%12` limit TP → günün kalanında düz → ertesi `00:00 UTC`'de sinyal aktifse yeni fiyattan tekrar gir.
2. **`EP_TP_15`:** Aynı kural, `+%15` limit TP.

### Aile B — Volatilite-Ayarlı Epizot Limit TP & Merdiven (`vol_tp_reenter_v1`)
Her coin kendi 60g oynaklığına göre hedef alır (`BTC` dar, `SOL` geniş — elle coin ayarı yok):
3. **`EP_VOL_3S`:** Pozisyon açılış anındaki `3.0 × sigma_60` (`clip 6%..30%`) mesafesinde `%100` limit TP → günün kalanında düz → ertesi `00 UTC` tekrar gir.
4. **`EP_VOL_4S`:** Pozisyon açılış anındaki `4.0 × sigma_60` (`clip 8%..40%`) mesafesinde `%100` limit TP → ertesi `00 UTC` tekrar gir.
5. **`EP_LADDER_VOL`:** Kademeli iki basamaklı limit TP: `%50`'si `2.5 × sigma_60` (`clip 5%..25%`), kalan `%50`'si `4.0 × sigma_60` (`clip 8%..40%`) seviyesinde; ertesi `00:00 UTC`'de sinyal aktifse tam hedef ağırlıkla (kalan kısım varsa mevcut giriş korunur, ikisi de dolduysa yeni girişten) devam eder.

### Aile C — Gün İçi Tek-Gün Şok/Klima Limit TP (`day_spike_tp_v1`)
Sadece tek bir UTC gününde olağanüstü kırılım/sıçrama olduğunda gün içi fitilden kâr alıp tepkiden kaçar; ertesi `00:00 UTC`'de yeniden girer:
6. **`DAY_SPIKE_20S`:** Bugünkü `00:00 UTC` kapanışından `2.0 × sigma_60` (`clip 4%..25%`) yönde hareket olursa `%100` limit TP → günün kalanında düz → ertesi `00 UTC` tekrar gir.
7. **`DAY_SPIKE_25S`:** Aynı kural, `2.5 × sigma_60` (`clip 5%..30%`).
8. **`DAY_SPIKE_30S`:** Aynı kural, `3.0 × sigma_60` (`clip 6%..35%`).

## Kabul Kapıları (`PAPER-İZLEME`, aksi halde `RED`)
1. **Birim testleri & Parite:** `0.0` parite + tam nedensellik kesme testi + merdiven/gün-içi dolum doğrulaması.
2. **Eşleştirilmiş Sharpe kazancı:** Taban `F1`'e karşı blok-bootstrap `P(gain <= 0) <= 0.10` ve aile içi BH `q <= 0.20`.
3. **Dönem tutarlılığı:** `half1`, `half2` ve `test` dönemlerinin üçünde de `ΔSharpe >= 0`.
4. **Risk & Maliyet & Yoğunlaşma:** Eşit-vol DD tabandan en fazla `3.0` puan derin; `taker` stresinde `ΔSharpe_taker > 0`; en iyi 5 fark günü hariç `ΔSharpe > 0`.
5. **13 Altcoin Transfer & 53g Sunucu Forward:** `13` altcoinde iyileşme oranı (`?/13`, medyan `ΔSharpe`) ve `2026-10-14 → 2026-12-05` 53 günlük görülmemiş sunucu forward sonucu ayrıca doğrulanır.
