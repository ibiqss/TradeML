# CROWD-F1 `MA200`, Asimetrik SHORT Yaşı ve `Gün × Band` Bağlam Çalışması — Ön Kayıt (2026-12-06)

## Amaç
Canlı `SOL` izleminde ve yalnızca seçim dönemi (`2022-03-01 → 2025-10-31`) röntgeninde ortaya çıkan üç yapısal soruyu, `CROWD-F1` (`|z24| >= 0.75`) motoru üzerinde parametre araması yapmadan ve her coine aynı evrensel kuralla ön-kayıtlı olarak sınamak:

1. **Trend penceresi ve ters-trend ağırlığı (`MA200` vs `MA50 / MA100` ve `AGAINST` budaması):** `SMA200` çok mu geniş, yoksa kısa ortalamalar (`50 / 100`) dönüşleri mi bozuyor? `SMA200` tersindeki (`AGAINST`) zayıf günleri kesmek (özellikle boğa trendine ters `SHORT` veya her iki yönde `AGAINST`) net kaliteyi artırıyor mu?
2. **Asimetrik `SHORT` epizot yaşı (`LONG`'a dokunmadan):** Seçim röntgeninde `LONG` sıkışmaları 8. günden sonra da pozitif kalırken (`+41.5 bps`), `SHORT` kırılımları ilk 3 günde yoğunlaşıp 8. günden sonra tepki yiyor (`-12.4 bps`). Önceki `f1_consensus_age` çalışması iki yönü birden kesmişti; burada yalnızca `SHORT` tarafında 8. günden sonra boyut azaltma/düzleşme sınanır.
3. **`Gün × Band` bağlam koruması:** Seçim döneminin iki yarısında da (`h1` ve `h2`) negatif kalan iki uç tuzak hücresini — ani şok sıçraması (`streak 1–3g & |z24| >= 2.0`) ve bayat kalabalık yığılması (`streak >= 8g & 1.5 <= |z24| < 2.0`) — süzmek veya yarıya indirmek `test` (`2025-11 → 2026-10`, ayı piyasası) ve 13 altcoinde de çalışıyor mu?

**Veri & Dürüstlük Notu (`DATA_SEEN / posthoc: true`):** `2022-03-01 → 2026-10-14` `BTC / ETH / SOL` dönemi geçmiş çalışmalarda görülmüştür ve Aile B/C seçimi `2022-03 → 2025-10` röntgeninden doğmuştur. Bu nedenle bu çalışmadan hiçbir varyant doğrudan canlıya alınmaz; tüm kapıları geçen adaylar yalnızca sunucuda paralel `PAPER-İZLEME` adayı olur. Gerçek aşırı-uyum (overfit) süzgeci `2025-11 → 2026-10-14` ayı testi ve 13 görülmemiş altcoin transfer kontrolüdür.

## Taban & Parite
- **Taban (`F1`):** `research_core.crowd(0.75)` (`REAL_USDT_BNB` maker modeli; `00:00 UTC` kararı, `|z24| >= 0.75`, `SMA200` tersinde `0.5×`, coin başı `1/3`). Yeniden üretim `atol = 1e-12` ile birebir eşleşmek zorundadır.
- **Üst katmanlar (ek rapor):** Her varyant aynı zamanda `G` (`× DVT60`, taban `F1` strateji oynaklığı değil kendi/F1 `DVT60` ile açıkça tanımlı — `G` paritesini korumak için her varyantın kendi `DVT60` ölçekli `G_var` ve `H_var = G_var × BTC_FEE` sonuçları, ayrıca tek-coin `BTC / ETH / SOL` sonuçları raporlanır).
- **Dönemler (`research_core`):** `half1 (2022-03 → 2024-01)`, `half2 (2024-01 → 2025-11)`, `test (2025-11 → 2026-10-14)`, `last3m`.
- **Portföy katkısı:** `research_core.contribution` (mevcut `CROWD_F1`, `K2C4`, `TREND_LONG` üçlüsüne eşit-risk katkısı) her varyant için raporlanır.

## Ön-Kayıtlı 9 Sabit Varyant (3 Aile, Parametre Taraması Yok)

### Aile A — Trend Ortalaması Hızı & Ters-Trend Budaması (kıyas tabanı: `F1`)
1. **`MA_50`:** `SMA200` yerine `SMA50` (`min_periods=50`, trend yönü `1.0`, trend tersi `0.5`).
2. **`MA_100`:** `SMA200` yerine `SMA100` (`min_periods=60`, trend yönü `1.0`, trend tersi `0.5`).
3. **`MA_200_NO_SHORT_AG`:** `SMA200` korunur; `side == -1` (SHORT) ve `close >= SMA200` (trend tersi) iken ağırlık `0.0`. `LONG` tarafı (`1.0 / 0.5`) değişmez.
4. **`MA_200_NO_ANY_AG`:** `SMA200` korunur; her iki yönde de trend tersi (`side * sign(close - SMA200) <= 0`) ağırlık `0.0`.

### Aile B — Asimetrik `SHORT` Epizot Yaşı (kıyas tabanı: `F1`)
`streak`: Coin bazında `|z24| >= 0.75` ve aynı işaret (`sign(z24)`) kesintisiz gün sayısı (1'den başlar, tamamen nedensel).
5. **`SH_AGE_HALF_D8`:** `LONG` değişmez; `SHORT` (`side == -1`) ve `streak >= 8` günlerinde ağırlık `0.5×` ile çarpılır.
6. **`SH_AGE_FLAT_D8`:** `LONG` değişmez; `SHORT` (`side == -1`) ve `streak >= 8` günlerinde ağırlık `0.0` yapılır.

### Aile C — `Gün × Band` Bağlam Koruması & Sade Bileşim (kıyas tabanı: `F1`)
7. **`DB_GUARD_FLAT`:** İki uç tuzak hücresinde — `(streak <= 3 ve |z24| >= 2.0)` veya `(streak >= 8 ve 1.5 <= |z24| < 2.0)` — ağırlık `0.0`.
8. **`DB_GUARD_HALF`:** Aynı iki uç tuzak hücresinde ağırlık `0.5×`.
9. **`ASYM_COMBO`:** `MA_200_NO_SHORT_AG` + `SH_AGE_HALF_D8` (boğaya ters SHORT `0.0`, trend yönlü `SHORT 8g+` `0.5×`).

## Kabul Kapıları (`PAPER-İZLEME`, aksi halde `RED`)
1. **Nedensellik & Parite:** Birim testleri geçer (`F1` farkı `0.0`, kesme/truncation nedensellik testi birebir).
2. **Eşleştirilmiş Sharpe kazancı (tüm dönem):** Taban `F1`'e karşı blok-bootstrap `P(gain <= 0) <= 0.10` ve aile içi BH `q <= 0.20`.
3. **Dönem tutarlılığı:** `half1`, `half2` ve `test` dönemlerinin üçünde de `ΔSharpe >= 0`.
4. **Risk & Maliyet:** Eşit volatilitede MaxDD tabandan en fazla `3.0` puan derin olabilir; taker-only Sharpe da tabanı geçmelidir (`ΔSharpe_taker > 0`).
5. **Yoğunlaşma:** En iyi 5 fark günü çıkarıldığında `ΔSharpe > 0` kalmalıdır.
6. **13 Altcoin Transfer Kontrolü (ikincil teşhis):** Medyan `ΔSharpe` ve iyileşen coin oranı (`?/13`) raporlanır; `BTC/ETH/SOL`'de geçip 13 altcoinde çöken varyant `OVERFIT_RISK` uyarısı alır.
7. **Canlı değişikliği yok:** Geçen adaylar yalnızca paralel `PAPER-İZLEME` adayıdır.
